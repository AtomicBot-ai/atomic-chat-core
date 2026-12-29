import { parseMayaSettings } from './maya-settings.js'
import { parseSplashSettings } from './splash-settings.js'
/**
 * `<data>/atomic-core/settings.json` — the core's replacement for the app's `localStorage[<extension>]`
 * descriptor arrays (core/src/browser/extension.ts:150-240) and its loose service keys
 * (`llama_cpp_pending_backend`, `llama_cpp_better_backend_recommendation`, … — PLAN.md §8.1).
 *
 * Shape (PLAN.md §3.4):
 *   { version, revision, updated_at,
 *     providers: { <provider>: { <canonical key>: <typed value> } },
 *     server: ServerSettings, cloud: { providers: [] },
 *     state: { providers: { <provider>: { backend_type, pending_backend, better_backend_recommendation,
 *                                          last_recheck_outcome } },
 *              migrations: { <scope>: { baseline, legacy_hash, acknowledged_revision } } } }
 *
 * Rules:
 *  - `revision` is monotonic and only moves when a value actually changed; callers pass
 *    `expectedRevision` to get a conflict (`INVALID_ARGUMENT`) instead of a lost update.
 *  - Every write is atomic: `<file>.tmp` then rename, mode 0600 (protected like credentials).
 *  - Unknown keys — at the top level, inside a provider, inside `state` — survive read → write, so an
 *    older core never destroys what a newer one stored (PLAN.md §5.1).
 *  - Values are canonicalized on read and on write (`canonicalizeSettingValues`), so `get()` returns
 *    the types Rust `LlamacppConfig` expects even when the file was hand-edited with strings.
 *  - I/O is injected (`fs`, `now`) so tests run on an in-memory fake.
 */

import { randomUUID } from 'node:crypto'
import { mkdir, readFile, rename, stat, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { AtomicCoreError, DEFAULT_SERVER_SETTINGS } from '../contracts/index.js'
import type {
  DecisionSettings,
  EmbeddingSettings,
  LocalProviderId,
  ServerSettings,
} from '../contracts/index.js'
import { parseStrataSettings } from './strata-settings.js'
import { decisionSettingsOf, parseDecisionSettingsPatch } from './decision.js'
import { embeddingSettingsOf, parseEmbeddingSettingsPatch } from './embedding.js'
import { LOCAL_PROVIDER_IDS, canonicalizeSettingValues, defaultSettingValues } from './schema.js'
import { classifyImport, legacyHash, planImport } from './import.js'
import { applyDefaultMigrations } from './default-migrations.js'
import type { ImportOutcome, Resolutions } from './import.js'

export const SETTINGS_FILE_VERSION = 1

export type ProviderValues = Record<string, unknown>

function canonicalProviderWrite(provider: LocalProviderId, values: ProviderValues) {
  const canonical = canonicalizeSettingValues(provider, values)
  if (provider === 'strata') parseStrataSettings(canonical)
  if (provider === 'atomic-engine') {
    if (canonical.download_dflash2 !== undefined && typeof canonical.download_dflash2 !== 'boolean')
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Expected a boolean for download_dflash2.')
    parseMayaSettings(canonical)
  }
  if (provider === 'splash') parseSplashSettings(canonical)
  return canonical
}

/** Per-provider runtime facts the app kept as loose `localStorage` keys; all `string | null` there too. */
export interface ProviderRuntimeState {
  backend_type: string | null
  pending_backend: string | null
  better_backend_recommendation: string | null
  last_recheck_outcome: string | null
  [extra: string]: unknown
}

/** One migration scope (a provider, `server` or `cloud`), see PLAN.md §3.4 "Settings migration". */
export interface MigrationRecord {
  baseline: Record<string, unknown> | null
  legacy_hash: string | null
  acknowledged_revision: number | null
  [extra: string]: unknown
}

export interface CoreState {
  providers: Record<LocalProviderId, ProviderRuntimeState> & Record<string, unknown>
  migrations: Record<string, MigrationRecord>
  [extra: string]: unknown
}

export interface CloudSettings {
  providers: Record<string, unknown>[]
  [extra: string]: unknown
}

export interface SettingsDocument {
  version: number
  owner_scope?: 'app' | 'cli'
  revision: number
  /** ISO-8601 of the last write, from the injected clock. */
  updated_at: string
  providers: Record<LocalProviderId, ProviderValues> & Record<string, unknown>
  server: ServerSettings & Record<string, unknown>
  cloud: CloudSettings
  state: CoreState
  [extra: string]: unknown
}

export type SettingsScope = LocalProviderId | 'server' | 'cloud' | 'decision' | 'embedding' | 'state'

/** What `onChange` listeners receive; the events module maps it onto `settings:changed`. */
export interface SettingsChange {
  scope: SettingsScope
  /** The setting key; for `state` changes it is `<provider>.<key>`. */
  key: string
  value: unknown
  revision: number
}

export interface UpdateOptions {
  /** Refuse the write when the on-disk revision moved past this (`INVALID_ARGUMENT`). */
  expectedRevision?: number
}

export interface UpdateResult {
  revision: number
  /** Keys whose value actually changed (empty ⇒ nothing was written). */
  changed: string[]
}

export interface ImportOptions extends UpdateOptions {
  /** How to settle keys both sides changed; without one, the import reports the conflict instead. */
  resolutions?: Resolutions
}

export interface ImportResult extends ImportOutcome {
  revision: number
}

/** The subset of `node:fs/promises` the store needs; tests pass an in-memory fake. */
export interface SettingsFs {
  readFile(path: string): Promise<Buffer>
  writeFile(path: string, data: string | Buffer, options?: { mode?: number; flag?: 'wx' }): Promise<void>
  rename(from: string, to: string): Promise<void>
  mkdir(path: string, options?: { recursive?: boolean }): Promise<string | undefined>
  stat(path: string): Promise<unknown>
}

export interface SettingsStoreOptions {
  ownerScope?: 'app' | 'cli'
  fs?: SettingsFs
  /** Milliseconds since epoch; defaults to `Date.now`. */
  now?: () => number
}

const NODE_FS: SettingsFs = { readFile, writeFile, rename, mkdir, stat }

export const EMPTY_PROVIDER_STATE: ProviderRuntimeState = {
  backend_type: null,
  pending_backend: null,
  better_backend_recommendation: null,
  last_recheck_outcome: null,
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function asRecord(v: unknown): Record<string, unknown> {
  return isRecord(v) ? v : {}
}

function isEnoent(e: unknown): boolean {
  return isRecord(e) && e['code'] === 'ENOENT'
}

function sameValue(a: unknown, b: unknown): boolean {
  return a === b || JSON.stringify(a) === JSON.stringify(b)
}

/** Schema defaults with the wire types applied — what a fresh provider section holds. */
export function canonicalProviderDefaults(provider: LocalProviderId): ProviderValues {
  return canonicalizeSettingValues(provider, defaultSettingValues(provider))
}

/**
 * Fill every known section with defaults, keep everything else. `raw` may be `{}` (fresh file) or
 * anything a previous core wrote. Throws `IO_ERROR` when the file claims a newer format version.
 */
export function normalizeSettingsDocument(raw: Record<string, unknown>, nowMs: number): SettingsDocument {
  const version = raw['version']
  if (typeof version === 'number' && version > SETTINGS_FILE_VERSION) {
    throw new AtomicCoreError(
      'IO_ERROR',
      `settings.json version ${version} is newer than this core supports (${SETTINGS_FILE_VERSION})`
    )
  }
  const revisionRaw = raw['revision']
  const revision =
    typeof revisionRaw === 'number' && Number.isInteger(revisionRaw) && revisionRaw >= 0 ? revisionRaw : 0

  const rawProviders = asRecord(raw['providers'])
  const providers = { ...rawProviders } as SettingsDocument['providers']
  for (const p of LOCAL_PROVIDER_IDS) {
    providers[p] = canonicalizeSettingValues(p, {
      ...canonicalProviderDefaults(p),
      ...asRecord(rawProviders[p]),
    })
  }

  const rawState = asRecord(raw['state'])
  const rawStateProviders = asRecord(rawState['providers'])
  const stateProviders = { ...rawStateProviders } as CoreState['providers']
  for (const p of LOCAL_PROVIDER_IDS) {
    stateProviders[p] = { ...EMPTY_PROVIDER_STATE, ...asRecord(rawStateProviders[p]) }
  }
  const rawMigrations = asRecord(rawState['migrations'])
  const migrations: Record<string, MigrationRecord> = {}
  for (const [scope, rec] of Object.entries(rawMigrations)) {
    const r = asRecord(rec)
    migrations[scope] = {
      ...r,
      baseline: isRecord(r['baseline']) ? r['baseline'] : null,
      legacy_hash: typeof r['legacy_hash'] === 'string' ? r['legacy_hash'] : null,
      acknowledged_revision:
        typeof r['acknowledged_revision'] === 'number' ? r['acknowledged_revision'] : null,
    }
  }

  const rawCloud = asRecord(raw['cloud'])
  const cloudProviders = Array.isArray(rawCloud['providers'])
    ? (rawCloud['providers'].filter(isRecord) as Record<string, unknown>[])
    : []

  return {
    ...raw,
    version: SETTINGS_FILE_VERSION,
    revision,
    updated_at: typeof raw['updated_at'] === 'string' ? raw['updated_at'] : new Date(nowMs).toISOString(),
    providers,
    server: { ...DEFAULT_SERVER_SETTINGS, ...asRecord(raw['server']) } as SettingsDocument['server'],
    cloud: { ...rawCloud, providers: cloudProviders },
    state: { ...rawState, providers: stateProviders, migrations },
  }
}

function parseSettingsFile(path: string, contents: Buffer): Record<string, unknown> {
  let raw: unknown
  try {
    raw = JSON.parse(contents.toString('utf8').replace(/^\uFEFF/, ''))
  } catch {
    throw new AtomicCoreError('IO_ERROR', `${path} is not valid JSON. Repair it or restore a valid copy.`)
  }
  if (!isRecord(raw)) throw new AtomicCoreError('IO_ERROR', `${path} is not a JSON object`)
  return raw
}

async function recoverableSettings(
  fs: SettingsFs,
  path: string,
  ownerScope: SettingsStoreOptions['ownerScope']
): Promise<Record<string, unknown> | undefined> {
  try {
    const backup = `${path}.bak`
    const raw = parseSettingsFile(backup, await fs.readFile(backup))
    const revision = raw['revision']
    if (
      raw['version'] === SETTINGS_FILE_VERSION &&
      typeof revision === 'number' &&
      Number.isSafeInteger(revision) &&
      revision >= 0 &&
      (!ownerScope || raw['owner_scope'] === ownerScope) &&
      ['providers', 'server', 'cloud', 'state'].every((key) => isRecord(raw[key]))
    )
      return raw
  } catch {
    // An unreadable or damaged backup does not authorize replacing the primary.
  }
  return undefined
}

export class SettingsStore {
  readonly path: string
  private doc: SettingsDocument
  private readonly fs: SettingsFs
  private readonly now: () => number
  private readonly listeners = new Set<(change: SettingsChange) => void>()
  /** Serialises mutations so two concurrent `update`s never race on `.tmp`. */
  private chain: Promise<unknown> = Promise.resolve()

  private constructor(path: string, doc: SettingsDocument, fs: SettingsFs, now: () => number) {
    this.path = path
    this.doc = doc
    this.fs = fs
    this.now = now
  }

  /** Read settings, restore a compatible backup when damaged, or create defaults for a missing file. */
  static async open(path: string, options: SettingsStoreOptions = {}): Promise<SettingsStore> {
    const fs = options.fs ?? NODE_FS
    const now = options.now ?? Date.now

    let exists = true
    try {
      await fs.stat(path)
    } catch (e) {
      if (!isEnoent(e)) throw new AtomicCoreError('IO_ERROR', `cannot stat ${path}: ${(e as Error).message}`)
      exists = false
    }

    if (!exists) {
      const store = new SettingsStore(
        path,
        normalizeSettingsDocument(options.ownerScope ? { owner_scope: options.ownerScope } : {}, now()),
        fs,
        now
      )
      // A fresh file already holds the new defaults: this only records the migrations as done.
      store.migrateDefaults()
      await store.persist()
      return store
    }

    let contents: Buffer
    try {
      contents = await fs.readFile(path)
    } catch (e) {
      throw new AtomicCoreError('IO_ERROR', `cannot read ${path}: ${(e as Error).message}`)
    }
    let raw: Record<string, unknown>
    let recovered = false
    try {
      raw = parseSettingsFile(path, contents)
    } catch (error) {
      const backup = await recoverableSettings(fs, path, options.ownerScope)
      if (!backup) throw error
      raw = backup
      recovered = true
    }
    if (options.ownerScope && raw['owner_scope'] && raw['owner_scope'] !== options.ownerScope)
      throw new AtomicCoreError('CORE_ALREADY_RUNNING', 'This data folder belongs to another core scope.')
    const store = new SettingsStore(
      path,
      normalizeSettingsDocument(
        options.ownerScope ? { ...raw, owner_scope: options.ownerScope } : raw,
        now()
      ),
      fs,
      now
    )
    const migrated = store.migrateDefaults()
    if (recovered) {
      const archive = `${path}.corrupt-${randomUUID()}`
      try {
        await fs.writeFile(archive, contents, { flag: 'wx', mode: 0o600 })
      } catch (cause) {
        throw new AtomicCoreError(
          'IO_ERROR',
          `Could not preserve damaged settings at ${archive}`,
          undefined,
          { cause }
        )
      }
      await store.persist()
    } else if ((options.ownerScope && !raw['owner_scope']) || migrated) {
      await store.persist()
    } else {
      await store.seedBackup()
    }
    return store
  }

  /**
   * Move stored values still at a default core no longer ships (`default-migrations.ts`). A moved
   * value is a change like any other — the revision moves with it, so the app mirrors it. Returns
   * whether the document changed and must be written.
   */
  private migrateDefaults(): boolean {
    const outcome = applyDefaultMigrations(this.doc.providers, this.doc.state)
    if (outcome.moved.length > 0) {
      this.doc.revision += 1
      this.doc.updated_at = new Date(this.now()).toISOString()
    }
    return outcome.recorded.length > 0
  }

  get revision(): number {
    return this.doc.revision
  }

  /** Full deep copy of the document (control API snapshot). */
  snapshot(): SettingsDocument {
    return structuredClone(this.doc)
  }

  get(provider: LocalProviderId): ProviderValues {
    assertProvider(provider)
    return structuredClone(this.doc.providers[provider])
  }

  get server(): ServerSettings & Record<string, unknown> {
    return structuredClone(this.doc.server)
  }

  get state(): CoreState {
    return structuredClone(this.doc.state)
  }

  /**
   * The decision model's section, defaults filled in. Absent from a file until the first write: a
   * fresh `settings.json` keeps the shape older cores and the app already know.
   */
  get decision(): DecisionSettings {
    return decisionSettingsOf(this.doc['decision'])
  }

  /** Apply a checked patch to `decision` (`INVALID_ARGUMENT` for an unknown key or a bad value). */
  async updateDecision(patch: Record<string, unknown>, options: UpdateOptions = {}): Promise<UpdateResult> {
    const checked = parseDecisionSettingsPatch(patch)
    return this.mutate(options, (doc) => {
      const raw = doc['decision']
      const section =
        typeof raw === 'object' && raw !== null && !Array.isArray(raw) ? (raw as Record<string, unknown>) : {}
      // Stored in full, so a hand edit sees every key; unknown keys already there survive.
      const target: Record<string, unknown> = { ...section, ...decisionSettingsOf(section) }
      doc['decision'] = target
      return applyPatch(target, checked as Record<string, unknown>, (key, value) => ({
        scope: 'decision',
        key,
        value,
      }))
    })
  }

  /** The embedding model's section, defaults filled in. Absent from a file until the first write, like `decision`. */
  get embedding(): EmbeddingSettings {
    return embeddingSettingsOf(this.doc['embedding'])
  }

  /** Apply a checked patch to `embedding` (`INVALID_ARGUMENT` for an unknown key or a bad value). */
  async updateEmbedding(patch: Record<string, unknown>, options: UpdateOptions = {}): Promise<UpdateResult> {
    const checked = parseEmbeddingSettingsPatch(patch)
    return this.mutate(options, (doc) => {
      const raw = doc['embedding']
      const section =
        typeof raw === 'object' && raw !== null && !Array.isArray(raw) ? (raw as Record<string, unknown>) : {}
      const target: Record<string, unknown> = { ...section, ...embeddingSettingsOf(section) }
      doc['embedding'] = target
      return applyPatch(target, checked as Record<string, unknown>, (key, value) => ({
        scope: 'embedding',
        key,
        value,
      }))
    })
  }

  /** Apply `patch` (canonicalized) to a provider; keys whose value is unchanged are ignored. */
  async update(
    provider: LocalProviderId,
    patch: ProviderValues,
    options: UpdateOptions = {}
  ): Promise<UpdateResult> {
    assertProvider(provider)
    const canonical = canonicalProviderWrite(provider, patch)
    return this.mutate(options, (doc) =>
      applyPatch(doc.providers[provider], canonical, (key, value) => ({ scope: provider, key, value }))
    )
  }

  async updateServer(
    patch: Partial<ServerSettings> & Record<string, unknown>,
    options: UpdateOptions = {}
  ): Promise<UpdateResult> {
    return this.mutate(options, (doc) =>
      applyPatch(doc.server, patch, (key, value) => ({ scope: 'server', key, value }))
    )
  }

  /**
   * Replace the cloud provider list (non-secret parts only; keys live in credentials.json). One
   * change is reported for the whole list when anything in it differs.
   */
  async setCloudProviders(
    providers: Record<string, unknown>[],
    options: UpdateOptions = {}
  ): Promise<UpdateResult> {
    return this.mutate(options, (doc) => {
      if (JSON.stringify(doc.cloud.providers) === JSON.stringify(providers)) return []
      doc.cloud.providers = structuredClone(providers)
      return [{ scope: 'cloud', key: 'providers', value: providers.map((p) => p['provider']) }]
    })
  }

  async updateState(
    provider: LocalProviderId,
    patch: Partial<ProviderRuntimeState>,
    options: UpdateOptions = {}
  ): Promise<UpdateResult> {
    assertProvider(provider)
    return this.mutate(options, (doc) =>
      applyPatch(doc.state.providers[provider], patch, (key, value) => ({
        scope: 'state',
        key: `${provider}.${key}`,
        value,
      }))
    )
  }

  /**
   * Take the desktop app's settings for a provider (PLAN.md §3.4).
   *
   * Three-way, not a copy: see `import.ts`. Nothing is written when any key conflicts, so a scope
   * is either fully migrated or not migrated at all — a half-applied import would leave the app and
   * the core disagreeing about settings neither side accepted.
   *
   * The migration record is written even when the merge applies no values, because the record is
   * what stops the next start from merging the same change all over again.
   */
  async importProvider(
    provider: LocalProviderId,
    legacyValues: ProviderValues,
    options: ImportOptions = {}
  ): Promise<ImportResult> {
    assertProvider(provider)
    const canonicalLegacy = canonicalProviderWrite(provider, legacyValues)
    const hash = legacyHash(canonicalLegacy)
    let outcome: ImportOutcome = { status: 'unchanged', applied: [], conflicts: [] }

    const result = await this.mutate(options, (doc) => {
      const record = doc.state.migrations[provider] ?? null
      // A first import has no base of its own: the provider's defaults stand in, so a value the CLI
      // already changed reads as a change rather than as where both sides started.
      const prior = record?.baseline
      // Older desktop snapshots predate draft downloads. Both sides started
      // with the new default, so a first explicit opt-out is a one-sided edit.
      const base = !prior
        ? canonicalProviderDefaults(provider)
        : provider === 'atomic-engine' && !('download_dflash2' in prior)
          ? { ...prior, download_dflash2: canonicalProviderDefaults(provider).download_dflash2 }
          : prior
      const core = doc.providers[provider]
      const plan = planImport(base, core, canonicalLegacy, options.resolutions ?? {})
      const status = classifyImport(record?.legacy_hash ?? null, record?.baseline != null, hash, plan)
      outcome = { status, applied: Object.keys(plan.apply), conflicts: plan.conflicts }
      if (status === 'conflict' || status === 'unchanged') return []

      const changes = applyPatch(core, plan.apply, (key, value) => ({
        scope: provider,
        key,
        value,
      }))
      doc.state.migrations[provider] = {
        ...(record ?? { acknowledged_revision: null }),
        baseline: structuredClone(canonicalLegacy),
        legacy_hash: hash,
      }
      changes.push({ scope: 'state', key: `migrations.${provider}`, value: hash })
      return changes
    })

    return { ...outcome, revision: result.revision }
  }

  /**
   * Record that the app has mirrored the core's settings up to `revision`.
   *
   * Only meaningful after an import: it is how a planned rollback knows whether the app's copy is
   * current enough to hand ownership back (PLAN.md §3.4). The acknowledgement itself is a
   * metadata-only write, but it advances the file's revision like every other write. Store that
   * resulting revision as the equivalent mirrored state so status is in sync immediately after it.
   */
  async acknowledge(scope: SettingsScope, revision: number): Promise<UpdateResult> {
    return this.mutate({}, (doc) => {
      const record = doc.state.migrations[scope]
      if (!record) return []
      // The app can retry after losing the response. Both its original snapshot revision and
      // the post-ack revision identify the same provider values, so neither retry is a new write.
      if (
        record.acknowledged_revision === doc.revision &&
        (revision === doc.revision || revision === doc.revision - 1)
      )
        return []
      // A value changed while the app was copying the snapshot. Acknowledging that stale copy
      // would authorize rollback with settings that the core has already replaced.
      if (revision !== doc.revision) {
        throw new AtomicCoreError(
          'INVALID_ARGUMENT',
          `settings revision conflict: expected ${revision}, current ${doc.revision}`,
          this.path
        )
      }
      // The desktop PATCHes this checkbox directly, then mirrors and acknowledges it.
      // The next import must not mistake that mirror for a new edit over a later CLI change.
      if (scope === 'atomic-engine' && record.baseline && 'download_dflash2' in record.baseline) {
        record.baseline.download_dflash2 = doc.providers[scope].download_dflash2
        record.legacy_hash = legacyHash(record.baseline)
      }
      const acknowledged = doc.revision + 1
      record.acknowledged_revision = acknowledged
      return [{ scope: 'state', key: `migrations.${scope}.acknowledged_revision`, value: acknowledged }]
    })
  }

  /** What the core knows about a scope's migration, or `null` when it has never been imported. */
  migration(scope: SettingsScope): MigrationRecord | null {
    const record = this.doc.state.migrations[scope]
    return record ? structuredClone(record) : null
  }

  /** Called once per changed key after the write landed; returns the unsubscribe function. */
  onChange(listener: (change: SettingsChange) => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private mutate(
    options: UpdateOptions,
    apply: (doc: SettingsDocument) => Omit<SettingsChange, 'revision'>[]
  ): Promise<UpdateResult> {
    const run = this.chain.then(async (): Promise<UpdateResult> => {
      const expected = options.expectedRevision
      if (expected !== undefined && expected !== this.doc.revision) {
        throw new AtomicCoreError(
          'INVALID_ARGUMENT',
          `settings revision conflict: expected ${expected}, current ${this.doc.revision}`,
          this.path
        )
      }
      const next = structuredClone(this.doc)
      const changes = apply(next)
      if (changes.length === 0) return { revision: this.doc.revision, changed: [] }

      next.revision = this.doc.revision + 1
      next.updated_at = new Date(this.now()).toISOString()
      const previous = this.doc
      this.doc = next
      try {
        await this.persist()
      } catch (e) {
        this.doc = previous
        throw e
      }
      for (const change of changes) {
        for (const listener of this.listeners) {
          try {
            listener({ ...change, revision: next.revision })
          } catch {
            // a broken listener must not undo a write that already landed
          }
        }
      }
      return { revision: next.revision, changed: changes.map((c) => c.key) }
    })
    this.chain = run.then(
      () => undefined,
      () => undefined
    )
    return run
  }

  private async seedBackup(): Promise<void> {
    try {
      await this.fs.stat(`${this.path}.bak`)
    } catch (error) {
      if (isEnoent(error)) await this.backup(JSON.stringify(this.doc, null, 2) + '\n')
    }
  }

  private async backup(text: string): Promise<void> {
    // A backup failure must not roll back an already committed primary in memory.
    await this.writeAtomically(`${this.path}.bak`, text).catch(() => {})
  }

  private async writeAtomically(path: string, text: string): Promise<void> {
    const tmp = `${path}.tmp`
    await this.fs.writeFile(tmp, text, { mode: 0o600 })
    await this.fs.rename(tmp, path)
  }

  private async persist(): Promise<void> {
    const text = JSON.stringify(this.doc, null, 2) + '\n'
    try {
      await this.fs.mkdir(dirname(this.path), { recursive: true })
      await this.writeAtomically(this.path, text)
    } catch (e) {
      // Keep the OS errno (`EPERM`, `EACCES`, `ENOSPC`, …) reachable for failure diagnostics; the
      // wire body still carries only code and message.
      throw new AtomicCoreError('IO_ERROR', `cannot write ${this.path}: ${(e as Error).message}`, undefined, {
        cause: e,
      })
    }
    await this.backup(text)
  }
}

function assertProvider(provider: string): asserts provider is LocalProviderId {
  if (!(LOCAL_PROVIDER_IDS as readonly string[]).includes(provider))
    throw new AtomicCoreError('PROVIDER_NOT_FOUND', `unknown provider '${provider}'`)
}

/** Write the differing keys of `patch` into `target`; `undefined` means "leave as is". */
function applyPatch(
  target: Record<string, unknown>,
  patch: Record<string, unknown>,
  describe: (key: string, value: unknown) => Omit<SettingsChange, 'revision'>
): Omit<SettingsChange, 'revision'>[] {
  const changes: Omit<SettingsChange, 'revision'>[] = []
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined || sameValue(target[key], value)) continue
    target[key] = value
    changes.push(describe(key, value))
  }
  return changes
}
