import { describe, expect, it } from 'vitest'
import {
  AtomicCoreError,
  DEFAULT_DECISION_SETTINGS,
  DEFAULT_EMBEDDING_SETTINGS,
  DEFAULT_SERVER_SETTINGS,
} from '../contracts/index.js'
import {
  EMPTY_PROVIDER_STATE,
  SETTINGS_FILE_VERSION,
  SettingsStore,
  canonicalProviderDefaults,
  normalizeSettingsDocument,
  type SettingsChange,
  type SettingsFs,
} from './store.js'

import { DEFAULT_MIGRATIONS } from './default-migrations.js'

const PATH = '/data/atomic-core/settings.json'

/** In-memory `node:fs/promises` subset with an operation log for ordering assertions. */
class FakeFs implements SettingsFs {
  readonly files = new Map<string, string>()
  readonly dirs = new Set<string>()
  readonly ops: string[] = []
  failRename = false

  private enoent(path: string) {
    return Object.assign(new Error(`ENOENT: ${path}`), { code: 'ENOENT' })
  }
  async readFile(path: string): Promise<Buffer> {
    this.ops.push(`read ${path}`)
    const text = this.files.get(path)
    if (text === undefined) throw this.enoent(path)
    return Buffer.from(text)
  }
  async writeFile(path: string, data: string | Buffer, options?: { mode?: number }): Promise<void> {
    this.ops.push(`write ${path} mode=${options?.mode?.toString(8) ?? '-'}`)
    this.files.set(path, data.toString())
  }
  async rename(from: string, to: string): Promise<void> {
    this.ops.push(`rename ${from} -> ${to}`)
    if (this.failRename) throw new Error('EACCES: rename denied')
    const text = this.files.get(from)
    if (text === undefined) throw this.enoent(from)
    this.files.delete(from)
    this.files.set(to, text)
  }
  async mkdir(path: string): Promise<string | undefined> {
    this.ops.push(`mkdir ${path}`)
    this.dirs.add(path)
    return undefined
  }
  async stat(path: string): Promise<unknown> {
    this.ops.push(`stat ${path}`)
    if (!this.files.has(path)) throw this.enoent(path)
    return {}
  }
}

const NOW = Date.UTC(2026, 8, 15, 12, 0, 0)

it('enables atomic-engine DFlash2 downloads by default and preserves an explicit opt-out', async () => {
  const { store } = await openFresh()
  expect(store.get('atomic-engine').download_dflash2).toBe(true)
  await store.update('atomic-engine', { download_dflash2: false })
  expect(store.get('atomic-engine').download_dflash2).toBe(false)
})

it.each(['update', 'importProvider'] as const)(
  'validates DFlash2 after canonicalization on %s',
  async (write) => {
    const { store, fs } = await openFresh()
    const revision = store.revision
    for (const value of ['off', null, 2]) {
      await expect(store[write]('atomic-engine', { download_dflash2: value })).rejects.toMatchObject({
        code: 'INVALID_ARGUMENT',
      })
    }
    expect(store.revision).toBe(revision)
    expect(store.get('atomic-engine').download_dflash2).toBe(true)
    await store[write]('atomic-engine', { download_dflash2: 'false' })
    const { store: reopened } = await openFresh(fs)
    expect(reopened.get('atomic-engine').download_dflash2).toBe(false)
  }
)

it('merges a DFlash2 opt-out before the first model load after upgrading the desktop', async () => {
  const { store, fs } = await openFresh()
  const old = { context_length: 4096, mtp: true }
  await store.importProvider('atomic-engine', old)
  const updated = await store.importProvider('atomic-engine', { ...old, download_dflash2: false })
  expect(updated.status).toBe('merged')
  expect(updated.applied).toEqual(['download_dflash2'])
  const { store: reopened } = await openFresh(fs)
  expect(reopened.get('atomic-engine').download_dflash2).toBe(false)
})

it('keeps a newer DFlash2 opt-out when the desktop reimports its acknowledged mirror', async () => {
  const { store, fs } = await openFresh()
  const provider = 'atomic-engine'
  const original = { download_dflash2: false, context_length: 4096 }
  const imported = await store.importProvider(provider, original)
  const enabled = await store.update(provider, { download_dflash2: true })
  await expect(store.acknowledge(provider, imported.revision)).rejects.toMatchObject({
    code: 'INVALID_ARGUMENT',
  })
  expect(store.migration(provider)?.baseline).toEqual(original)
  await store.acknowledge(provider, enabled.revision)
  const mirror = { ...original, download_dflash2: true }
  expect(store.migration(provider)?.baseline).toEqual(mirror)
  await store.update(provider, { download_dflash2: false })

  const { store: reopened } = await openFresh(fs)
  expect(await reopened.importProvider(provider, mirror)).toMatchObject({ status: 'unchanged', applied: [] })
  expect(reopened.get(provider).download_dflash2).toBe(false)
})

it('validates Maya tuning on import and update and allows clearing it', async () => {
  const { store } = await openFresh()
  await expect(store.update('atomic-engine', { ssd_policy: 'invalid' })).rejects.toMatchObject({
    code: 'INVALID_ARGUMENT',
  })
  await expect(store.importProvider('atomic-engine', { experts: 0 })).rejects.toMatchObject({
    code: 'INVALID_ARGUMENT',
  })
  await store.update('atomic-engine', { ssd_cache: 'auto', dspark_conf: 0.45 })
  expect(store.get('atomic-engine')).toMatchObject({ ssd_cache: 'auto', dspark_conf: '0.45' })
  await store.update('atomic-engine', { ssd_cache: '' })
  expect(store.get('atomic-engine').ssd_cache).toBe('')
})

it('validates Splash settings before importing or writing them', async () => {
  const { store } = await openFresh()
  await expect(store.importProvider('splash', { parallel_requests: 9 })).rejects.toMatchObject({
    code: 'INVALID_ARGUMENT',
  })
  await expect(store.update('splash', { parallel_requests: 9 })).rejects.toMatchObject({
    code: 'INVALID_ARGUMENT',
  })
  await store.importProvider('splash', { parallel_requests: 2 })
  await store.update('splash', { parallel_requests: 3 })
  expect(store.get('splash').parallel_requests).toBe(3)
})

async function openFresh(fs = new FakeFs()) {
  const store = await SettingsStore.open(PATH, { fs, now: () => NOW })
  return { fs, store }
}

function onDisk(fs: FakeFs) {
  return JSON.parse(fs.files.get(PATH)!) as Record<string, unknown>
}

/** Integrations audit 2026-11-03: defaults core changed, moved once in files that still hold the old ones. */
describe('SettingsStore.open — default migrations', () => {
  const OLD_DEFAULTS = {
    'llamacpp-upstream': { parallel: 1, cont_batching: false, n_predict: -1, fit: true },
    'atomic-prism': { parallel: 3, cont_batching: false, n_predict: 512 },
    'vllm': { context_length: 8192, max_num_seqs: 1 },
    'sglang': { context_length: 16384, max_running_requests: 1 },
  }

  it('moves values still at an old default to the new one, leaves the user’s own, and records it once', async () => {
    const fs = new FakeFs()
    fs.files.set(PATH, JSON.stringify({ version: 1, revision: 7, providers: OLD_DEFAULTS }))
    const { store } = await openFresh(fs)
    expect(store.get('llamacpp-upstream')).toMatchObject({
      parallel: 2,
      cont_batching: true,
      n_predict: 0,
      fit: true,
    })
    // Values the user had moved off the old default stay as they were.
    expect(store.get('atomic-prism')).toMatchObject({ parallel: 3, cont_batching: true, n_predict: 512 })
    expect(store.get('vllm')).toMatchObject({ context_length: 0, max_num_seqs: 0 })
    expect(store.get('sglang')).toMatchObject({ context_length: 16384, max_running_requests: 0 })
    // A moved value is a change: the revision moves and the file is written, with the record.
    expect(store.revision).toBe(8)
    const disk = onDisk(fs)
    expect(disk['revision']).toBe(8)
    expect((disk['state'] as Record<string, unknown>)['default_migrations']).toEqual(
      DEFAULT_MIGRATIONS.map((m) => m.id)
    )
  })

  it('never moves a value again once recorded: the old default set afterwards is the user’s', async () => {
    const fs = new FakeFs()
    fs.files.set(PATH, JSON.stringify({ version: 1, revision: 1, providers: OLD_DEFAULTS }))
    const { store } = await openFresh(fs)
    await store.update('llamacpp-upstream', { parallel: 1 })
    const writes = fs.ops.filter((op) => op.startsWith('write')).length
    const { store: reopened } = await openFresh(fs)
    expect(reopened.get('llamacpp-upstream')['parallel']).toBe(1)
    expect(fs.ops.filter((op) => op.startsWith('write')).length).toBe(writes)
  })

  it('gives a fresh file the new defaults and records every migration as done', async () => {
    const { fs, store } = await openFresh()
    expect(store.get('llamacpp-upstream')).toMatchObject({ parallel: 2, cont_batching: true, n_predict: 0 })
    expect(store.revision).toBe(0)
    expect((onDisk(fs)['state'] as Record<string, unknown>)['default_migrations']).toEqual(
      DEFAULT_MIGRATIONS.map((m) => m.id)
    )
  })
})

describe('SettingsStore.open', () => {
  it('stamps an owner scope on legacy settings and rejects reuse by the other owner', async () => {
    const fs = new FakeFs()
    const first = await SettingsStore.open(PATH, { fs })
    expect(first.snapshot().owner_scope).toBeUndefined()
    const app = await SettingsStore.open(PATH, { fs, ownerScope: 'app' })
    expect(app.snapshot().owner_scope).toBe('app')
    await expect(SettingsStore.open(PATH, { fs, ownerScope: 'cli' })).rejects.toMatchObject({
      code: 'CORE_ALREADY_RUNNING',
    })
  })
  it('creates the file with schema defaults when absent', async () => {
    const { fs, store } = await openFresh()
    expect(fs.dirs.has('/data/atomic-core')).toBe(true)
    const doc = onDisk(fs)
    expect(doc).toMatchObject({
      version: SETTINGS_FILE_VERSION,
      revision: 0,
      updated_at: '2026-09-15T12:00:00.000Z',
      server: DEFAULT_SERVER_SETTINGS,
      cloud: { providers: [] },
      state: {
        providers: {
          'llamacpp-upstream': EMPTY_PROVIDER_STATE,
          'llamacpp': EMPTY_PROVIDER_STATE,
          'atomic-prism': EMPTY_PROVIDER_STATE,
          'mlx': EMPTY_PROVIDER_STATE,
          'foundation-models': EMPTY_PROVIDER_STATE,
          'tensorrt-llm': EMPTY_PROVIDER_STATE,
          'vllm': EMPTY_PROVIDER_STATE,
          'sglang': EMPTY_PROVIDER_STATE,
          'foundry-local': EMPTY_PROVIDER_STATE,
          'litert-lm': EMPTY_PROVIDER_STATE,
          'geniex': EMPTY_PROVIDER_STATE,
          'fastflowlm': EMPTY_PROVIDER_STATE,
        },
        migrations: {},
      },
    })
    expect(doc['providers']).toEqual({
      'llamacpp-upstream': canonicalProviderDefaults('llamacpp-upstream'),
      'llamacpp': canonicalProviderDefaults('llamacpp'),
      'atomic-prism': canonicalProviderDefaults('atomic-prism'),
      'mlx': canonicalProviderDefaults('mlx'),
      'foundation-models': {},
      'tensorrt-llm': canonicalProviderDefaults('tensorrt-llm'),
      'vllm': canonicalProviderDefaults('vllm'),
      'sglang': canonicalProviderDefaults('sglang'),
      'foundry-local': canonicalProviderDefaults('foundry-local'),
      'litert-lm': canonicalProviderDefaults('litert-lm'),
      'geniex': canonicalProviderDefaults('geniex'),
      'fastflowlm': canonicalProviderDefaults('fastflowlm'),
      'atomic-engine': canonicalProviderDefaults('atomic-engine'),
      'strata': canonicalProviderDefaults('strata'),
      'splash': canonicalProviderDefaults('splash'),
    })
    // canonical, not raw: the schema ships timeout "1800" and fit_ctx 4096
    expect(store.get('atomic-engine')).toMatchObject({ context_length: 0, mtp: true })
    expect(store.get('llamacpp-upstream')).toMatchObject({
      timeout: 1800,
      fit_ctx: '4096',
      fit: true,
      mtp: false,
    })
    expect(store.revision).toBe(0)
    expect(fs.files.has(`${PATH}.tmp`)).toBe(false)
  })

  it.each([
    ['plain UTF-8', ''],
    ['UTF-8 with a leading BOM', '\uFEFF'],
  ])('reads existing %s settings without rewriting them', async (_encoding, prefix) => {
    const fs = new FakeFs()
    const state = { default_migrations: DEFAULT_MIGRATIONS.map((m) => m.id) }
    const json = JSON.stringify({ version: 1, revision: 3, providers: { mlx: { timeout: 42 } }, state })
    fs.files.set(PATH, prefix + json)
    const { store } = await openFresh(fs)
    expect(store.revision).toBe(3)
    expect(store.get('mlx')['timeout']).toBe(42)
    expect(fs.files.get(PATH)).toBe(prefix + json)
    expect(fs.ops).not.toContain(`write ${PATH}.tmp mode=600`)
  })

  it('canonicalizes hand-edited string values on read', async () => {
    const fs = new FakeFs()
    fs.files.set(
      PATH,
      JSON.stringify({ providers: { 'llamacpp-upstream': { timeout: '900', fit: 'false' } } })
    )
    const { store } = await openFresh(fs)
    expect(store.get('llamacpp-upstream')).toMatchObject({ timeout: 900, fit: false })
  })

  it('rejects corrupt JSON, non-objects and newer versions instead of overwriting them', async () => {
    const fs = new FakeFs()
    fs.files.set(PATH, '{ not json')
    await expect(openFresh(fs)).rejects.toMatchObject({ code: 'IO_ERROR' })
    fs.files.set(PATH, '[1]')
    await expect(openFresh(fs)).rejects.toMatchObject({ code: 'IO_ERROR' })
    fs.files.set(PATH, JSON.stringify({ version: 99 }))
    await expect(openFresh(fs)).rejects.toThrow(/newer than this core supports/)
    expect(fs.files.get(PATH)).toBe(JSON.stringify({ version: 99 }))
  })

  it('restores the latest committed settings and preserves a damaged primary', async () => {
    const fs = new FakeFs()
    const options = { fs, ownerScope: 'app' as const }
    const store = await SettingsStore.open(PATH, options)
    await store.update('llamacpp-upstream', { parallel: 8 })
    const committed = fs.files.get(PATH)
    expect(fs.files.get(`${PATH}.bak`)).toBe(committed)
    fs.files.set(PATH, '{"truncated":')

    const restored = await SettingsStore.open(PATH, options)

    expect(restored.revision).toBe(1)
    expect(restored.get('llamacpp-upstream')['parallel']).toBe(8)
    expect(fs.files.get(PATH)).toBe(committed)
    const archive = [...fs.files.keys()].find((key) => key.startsWith(`${PATH}.corrupt-`))!
    expect(fs.files.get(archive)).toBe('{"truncated":')
    expect(fs.ops).toContain(`write ${archive} mode=600`)
  })

  it('seeds a backup when opening valid settings created before backup support', async () => {
    const { fs } = await openFresh()
    fs.files.delete(`${PATH}.bak`)
    await openFresh(fs)
    expect(fs.files.get(`${PATH}.bak`)).toBe(fs.files.get(PATH))
  })

  it.each([{ owner_scope: 'cli' }, { version: 99 }, { revision: -1 }])(
    'leaves damaged settings and an incompatible backup intact (%o)',
    async (overrides) => {
      const fs = new FakeFs()
      const options = { fs, ownerScope: 'app' as const }
      const store = await SettingsStore.open(PATH, options)
      const backup = JSON.stringify({ ...store.snapshot(), ...overrides })
      fs.files.set(`${PATH}.bak`, backup)
      fs.files.set(PATH, '{"truncated":')
      fs.ops.length = 0

      await expect(SettingsStore.open(PATH, options)).rejects.toMatchObject({ code: 'IO_ERROR' })
      expect(fs.files.get(PATH)).toBe('{"truncated":')
      expect(fs.files.get(`${PATH}.bak`)).toBe(backup)
      expect(fs.ops.some((op) => op.startsWith('write') || op.startsWith('rename'))).toBe(false)
    }
  )

  it('keeps damaged settings in place if they cannot be archived', async () => {
    const { fs } = await openFresh()
    const backup = fs.files.get(`${PATH}.bak`)
    fs.files.set(PATH, '{"truncated":')
    fs.writeFile = async () => {
      throw Object.assign(new Error('archive denied'), { code: 'EACCES' })
    }

    await expect(openFresh(fs)).rejects.toMatchObject({
      code: 'IO_ERROR',
      message: expect.stringContaining('Could not preserve damaged settings'),
    })
    expect(fs.files.get(PATH)).toBe('{"truncated":')
    expect(fs.files.get(`${PATH}.bak`)).toBe(backup)
  })

  it('surfaces stat/read failures other than ENOENT as IO_ERROR', async () => {
    const fs = new FakeFs()
    fs.stat = async () => {
      throw Object.assign(new Error('EACCES'), { code: 'EACCES' })
    }
    await expect(openFresh(fs)).rejects.toMatchObject({ code: 'IO_ERROR' })
  })
})

describe('SettingsStore.update', () => {
  it('canonicalizes the patch, bumps the revision once per write and notifies per changed key', async () => {
    const { fs, store } = await openFresh()
    const seen: SettingsChange[] = []
    const off = store.onChange((c) => seen.push(c))

    const first = await store.update('llamacpp-upstream', { timeout: '900', fit: 'false', mtp: false })
    expect(first).toEqual({ revision: 1, changed: ['timeout', 'fit'] })
    expect(store.get('llamacpp-upstream')).toMatchObject({ timeout: 900, fit: false, mtp: false })
    expect(seen).toEqual([
      { scope: 'llamacpp-upstream', key: 'timeout', value: 900, revision: 1 },
      { scope: 'llamacpp-upstream', key: 'fit', value: false, revision: 1 },
    ])
    expect(onDisk(fs)).toMatchObject({
      revision: 1,
      providers: { 'llamacpp-upstream': { timeout: 900, fit: false } },
    })

    const second = await store.update('mlx', { kv_bits: '4' })
    expect(second.revision).toBe(2)
    expect(store.get('mlx')['kv_bits']).toBe(4)

    off()
    await store.update('mlx', { kv_bits: 5 })
    expect(seen).toHaveLength(3)
    expect(store.revision).toBe(3)
  })

  it('does not write or bump the revision for a no-op patch', async () => {
    const { fs, store } = await openFresh()
    const writes = () => fs.ops.filter((op) => op.startsWith('write')).length
    const before = writes()
    const result = await store.update('llamacpp', { timeout: '1800', unknown_undefined: undefined })
    expect(result).toEqual({ revision: 0, changed: [] })
    expect(writes()).toBe(before)
  })

  it('accepts a matching expectedRevision and rejects a stale one without touching the file', async () => {
    const { fs, store } = await openFresh()
    await store.update('llamacpp', { threads: 4 })
    const disk = fs.files.get(PATH)

    await expect(store.update('llamacpp', { threads: 8 }, { expectedRevision: 0 })).rejects.toSatisfy(
      (e: unknown) =>
        e instanceof AtomicCoreError &&
        e.code === 'INVALID_ARGUMENT' &&
        /expected 0, current 1/.test(e.message) &&
        e.details === PATH
    )
    expect(store.get('llamacpp')['threads']).toBe(4)
    expect(fs.files.get(PATH)).toBe(disk)

    await expect(store.update('llamacpp', { threads: 8 }, { expectedRevision: 1 })).resolves.toMatchObject({
      revision: 2,
    })
  })

  it('rejects an unknown provider', async () => {
    const { store } = await openFresh()
    await expect(store.update('nope' as never, { a: 1 })).rejects.toMatchObject({
      code: 'PROVIDER_NOT_FOUND',
    })
    expect(() => store.get('nope' as never)).toThrow(AtomicCoreError)
  })

  it('writes atomically: tmp file (0600) then rename, never the target directly', async () => {
    const { fs, store } = await openFresh()
    fs.ops.length = 0
    await store.update('llamacpp', { mlock: true })
    expect(fs.ops).toEqual([
      'mkdir /data/atomic-core',
      `write ${PATH}.tmp mode=600`,
      `rename ${PATH}.tmp -> ${PATH}`,
      `write ${PATH}.bak.tmp mode=600`,
      `rename ${PATH}.bak.tmp -> ${PATH}.bak`,
    ])
    expect(fs.files.has(`${PATH}.tmp`)).toBe(false)
  })

  it('rolls the in-memory document back when the rename fails', async () => {
    const { fs, store } = await openFresh()
    const disk = fs.files.get(PATH)
    fs.failRename = true
    await expect(store.update('llamacpp', { mlock: true })).rejects.toMatchObject({ code: 'IO_ERROR' })
    expect(store.revision).toBe(0)
    expect(store.get('llamacpp')['mlock']).toBe(false)
    expect(fs.files.get(PATH)).toBe(disk)
    expect(fs.files.get(`${PATH}.bak`)).toBe(disk)
    fs.failRename = false
    await expect(store.update('llamacpp', { mlock: true })).resolves.toMatchObject({ revision: 1 })
  })

  it('keeps a successful primary write when replacing the backup fails', async () => {
    const { fs, store } = await openFresh()
    const backup = fs.files.get(`${PATH}.bak`)
    const rename = fs.rename.bind(fs)
    fs.rename = async (from, to) => {
      if (to === `${PATH}.bak`) throw new Error('Cannot replace backup')
      await rename(from, to)
    }

    await expect(store.update('llamacpp', { mlock: true })).resolves.toMatchObject({ revision: 1 })
    expect(store.get('llamacpp')['mlock']).toBe(true)
    expect(onDisk(fs)['revision']).toBe(1)
    expect(fs.files.get(`${PATH}.bak`)).toBe(backup)
  })

  it('serialises concurrent updates so both land with distinct revisions', async () => {
    const { store } = await openFresh()
    const [a, b] = await Promise.all([
      store.update('llamacpp', { threads: 2 }),
      store.update('llamacpp', { threads_batch: 3 }),
    ])
    expect([a.revision, b.revision].sort()).toEqual([1, 2])
    expect(store.get('llamacpp')).toMatchObject({ threads: 2, threads_batch: 3 })
  })

  it('keeps a throwing listener from breaking the write', async () => {
    const { store } = await openFresh()
    store.onChange(() => {
      throw new Error('boom')
    })
    await expect(store.update('mlx', { timeout: 1 })).resolves.toMatchObject({ revision: 1 })
  })
})

describe('server and state', () => {
  it('updateServer patches server settings under the same revision rules', async () => {
    const { fs, store } = await openFresh()
    const seen: SettingsChange[] = []
    store.onChange((c) => seen.push(c))
    await store.updateServer({ port: 1338, api_key: 'k' }, { expectedRevision: 0 })
    expect(store.server).toMatchObject({ ...DEFAULT_SERVER_SETTINGS, port: 1338, api_key: 'k' })
    expect(seen.map((c) => [c.scope, c.key, c.value])).toEqual([
      ['server', 'port', 1338],
      ['server', 'api_key', 'k'],
    ])
    expect(onDisk(fs)).toMatchObject({ revision: 1, server: { port: 1338 } })
    await expect(store.updateServer({ port: 1 }, { expectedRevision: 0 })).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })
  })

  it('updateState patches one provider state and reports keys as <provider>.<key>', async () => {
    const { fs, store } = await openFresh()
    const seen: SettingsChange[] = []
    store.onChange((c) => seen.push(c))
    await store.updateState('llamacpp-upstream', { pending_backend: 'b10405/win-cuda-12-x64' })
    expect(store.state.providers['llamacpp-upstream']).toEqual({
      ...EMPTY_PROVIDER_STATE,
      pending_backend: 'b10405/win-cuda-12-x64',
    })
    expect(store.state.providers['llamacpp']).toEqual(EMPTY_PROVIDER_STATE)
    expect(seen).toEqual([
      {
        scope: 'state',
        key: 'llamacpp-upstream.pending_backend',
        value: 'b10405/win-cuda-12-x64',
        revision: 1,
      },
    ])
    expect(onDisk(fs)).toMatchObject({
      state: { providers: { 'llamacpp-upstream': { pending_backend: 'b10405/win-cuda-12-x64' } } },
    })
  })

  it('getters return copies', async () => {
    const { store } = await openFresh()
    store.server.port = 1
    store.state.providers['mlx']!.backend_type = 'x'
    store.get('mlx')['timeout'] = 1
    store.snapshot().revision = 99
    expect(store.server.port).toBe(DEFAULT_SERVER_SETTINGS.port)
    expect(store.state.providers['mlx']!.backend_type).toBeNull()
    expect(store.get('mlx')['timeout']).toBe(600)
    expect(store.revision).toBe(0)
  })
})

describe('unknown-key preservation', () => {
  const foreign = {
    version: 1,
    revision: 5,
    updated_at: '2020-01-01T00:00:00.000Z',
    experimental: { a: 1 },
    providers: { 'llamacpp': { my_custom: 'x', timeout: 7 }, 'future-provider': { z: true } },
    server: { port: 2000, tls: { cert: 'c' } },
    cloud: { providers: [{ id: 'openai' }], routing: 'auto' },
    state: {
      providers: { 'mlx': { extra: true, backend_type: 'metal' }, 'future-provider': { q: 1 } },
      migrations: {
        llamacpp: { baseline: { timeout: 1 }, legacy_hash: 'h', acknowledged_revision: 2, note: 'n' },
      },
      flags: ['f'],
    },
  }

  it('keeps foreign keys at every level through read → update → write', async () => {
    const fs = new FakeFs()
    fs.files.set(PATH, JSON.stringify(foreign))
    const { store } = await openFresh(fs)

    expect(store.revision).toBe(5)
    expect(store.get('llamacpp')).toMatchObject({
      ...canonicalProviderDefaults('llamacpp'),
      my_custom: 'x',
      timeout: 7,
    })
    expect(store.snapshot()).toMatchObject({
      experimental: { a: 1 },
      providers: { 'future-provider': { z: true } },
      server: { port: 2000, tls: { cert: 'c' } },
      cloud: { providers: [{ id: 'openai' }], routing: 'auto' },
      state: {
        providers: {
          'mlx': { ...EMPTY_PROVIDER_STATE, extra: true, backend_type: 'metal' },
          'future-provider': { q: 1 },
        },
        migrations: {
          llamacpp: { baseline: { timeout: 1 }, legacy_hash: 'h', acknowledged_revision: 2, note: 'n' },
        },
        flags: ['f'],
      },
    })

    await store.update('mlx', { timeout: 1 })
    const written = onDisk(fs)
    expect(written).toMatchObject({
      revision: 6,
      updated_at: '2026-09-15T12:00:00.000Z',
      experimental: { a: 1 },
      providers: {
        'llamacpp': { my_custom: 'x', timeout: 7 },
        'future-provider': { z: true },
        'mlx': { timeout: 1 },
      },
      server: { port: 2000, tls: { cert: 'c' }, host: DEFAULT_SERVER_SETTINGS.host },
      cloud: { providers: [{ id: 'openai' }], routing: 'auto' },
      state: {
        providers: { 'mlx': { extra: true, backend_type: 'metal' }, 'future-provider': { q: 1 } },
        migrations: { llamacpp: { note: 'n' } },
        flags: ['f'],
      },
    })
  })

  it('unknown keys inside a provider patch are stored as given', async () => {
    const { fs, store } = await openFresh()
    await store.update('llamacpp', { my_custom: '1' })
    expect(store.get('llamacpp')['my_custom']).toBe('1')
    expect(onDisk(fs)).toMatchObject({ providers: { llamacpp: { my_custom: '1' } } })
  })
})

describe('normalizeSettingsDocument', () => {
  it('repairs malformed sections instead of trusting them', () => {
    const doc = normalizeSettingsDocument(
      {
        revision: -3,
        providers: 'nope',
        server: null,
        cloud: { providers: 'x' },
        state: {
          providers: [],
          migrations: { s: { baseline: 'bad', legacy_hash: 1, acknowledged_revision: 'x' } },
        },
      },
      NOW
    )
    expect(doc.revision).toBe(0)
    expect(doc.version).toBe(SETTINGS_FILE_VERSION)
    expect(doc.updated_at).toBe('2026-09-15T12:00:00.000Z')
    expect(doc.providers['mlx']).toEqual(canonicalProviderDefaults('mlx'))
    expect(doc.server).toEqual(DEFAULT_SERVER_SETTINGS)
    expect(doc.cloud).toEqual({ providers: [] })
    expect(doc.state.providers['llamacpp']).toEqual(EMPTY_PROVIDER_STATE)
    expect(doc.state.migrations).toEqual({
      s: { baseline: null, legacy_hash: null, acknowledged_revision: null },
    })
  })
})

describe('decision section', () => {
  it('reads defaults and keeps a fresh file without the section', async () => {
    const { fs, store } = await openFresh()
    expect(store.decision).toEqual(DEFAULT_DECISION_SETTINGS)
    expect(onDisk(fs)['decision']).toBeUndefined()
  })

  it('writes a checked patch in full, bumps the revision and reports it under the decision scope', async () => {
    const { fs, store } = await openFresh()
    const changes: SettingsChange[] = []
    store.onChange((c) => changes.push(c))
    const result = await store.updateDecision({ enabled: true, model_path: ' /m/laya.gguf ' })
    expect(result).toEqual({ revision: 1, changed: ['enabled', 'model_path'] })
    expect(store.decision).toMatchObject({
      enabled: true,
      model_path: '/m/laya.gguf',
      timeout_ms: DEFAULT_DECISION_SETTINGS.timeout_ms,
    })
    expect(onDisk(fs)['decision']).toEqual({
      ...DEFAULT_DECISION_SETTINGS,
      enabled: true,
      model_path: '/m/laya.gguf',
    })
    expect(changes.map((c) => [c.scope, c.key, c.value])).toEqual([
      ['decision', 'enabled', true],
      ['decision', 'model_path', '/m/laya.gguf'],
    ])
    expect(await store.updateDecision({ enabled: true })).toEqual({ revision: 1, changed: [] })
  })

  it('refuses unknown keys and bad values, and writes nothing', async () => {
    const { fs, store } = await openFresh()
    const writes = fs.ops.length
    await expect(store.updateDecision({ timeout_ms: 0 })).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' })
    await expect(store.updateDecision({ model: 'x' })).rejects.toBeInstanceOf(AtomicCoreError)
    expect(fs.ops.length).toBe(writes)
    expect(store.revision).toBe(0)
  })

  it("keeps a newer core's keys and survives a hand-edited value", async () => {
    const fs = new FakeFs()
    fs.files.set(
      PATH,
      JSON.stringify({
        version: 1,
        revision: 3,
        decision: { enabled: 'true', threads: 'many', from_the_future: 1 },
      })
    )
    const store = await SettingsStore.open(PATH, { fs, now: () => NOW })
    expect(store.decision).toMatchObject({ enabled: true, threads: 0 })
    await store.updateDecision({ threads: 2 })
    expect(onDisk(fs)['decision']).toMatchObject({ enabled: true, threads: 2, from_the_future: 1 })
  })
})

describe('embedding section', () => {
  it('reads defaults and keeps a fresh file without the section', async () => {
    const { fs, store } = await openFresh()
    expect(store.embedding).toEqual(DEFAULT_EMBEDDING_SETTINGS)
    expect(onDisk(fs)['embedding']).toBeUndefined()
  })

  it('writes a checked patch in full and reports it under the embedding scope', async () => {
    const { fs, store } = await openFresh()
    const changes: SettingsChange[] = []
    store.onChange((c) => changes.push(c))
    const result = await store.updateEmbedding({ enabled: true, pooling: 'CLS' })
    expect(result).toEqual({ revision: 1, changed: ['enabled', 'pooling'] })
    expect(onDisk(fs)['embedding']).toEqual({ ...DEFAULT_EMBEDDING_SETTINGS, enabled: true, pooling: 'cls' })
    expect(changes.map((c) => [c.scope, c.key, c.value])).toEqual([
      ['embedding', 'enabled', true],
      ['embedding', 'pooling', 'cls'],
    ])
    await expect(store.updateEmbedding({ pooling: 'rank' })).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })
  })

  it("keeps a newer core's keys, and replaces a section that is not an object", async () => {
    const fs = new FakeFs()
    fs.files.set(
      PATH,
      JSON.stringify({ version: 1, revision: 3, embedding: { ctx_size: 'lots', from_the_future: 1 } })
    )
    const store = await SettingsStore.open(PATH, { fs, now: () => NOW })
    await store.updateEmbedding({ ctx_size: 4096 })
    expect(onDisk(fs)['embedding']).toMatchObject({ ctx_size: 4096, from_the_future: 1 })

    const broken = new FakeFs()
    broken.files.set(PATH, JSON.stringify({ version: 1, revision: 1, embedding: ['not', 'an', 'object'] }))
    const fixed = await SettingsStore.open(PATH, { fs: broken, now: () => NOW })
    expect(fixed.embedding).toEqual(DEFAULT_EMBEDDING_SETTINGS)
    await fixed.updateEmbedding({ enabled: true })
    expect(onDisk(broken)['embedding']).toEqual({ ...DEFAULT_EMBEDDING_SETTINGS, enabled: true })
  })
})

it('persists FastFlowLM launch settings and canonicalizes their numeric input', async () => {
  const { fs, store } = await openFresh()
  expect(store.get('fastflowlm')).toMatchObject({
    pmode: 'performance',
    prefill_chunk_len: 0,
    prefix_cache_mb: 4096,
    prefix_slots: 8,
    prefix_min_gain: 128,
  })
  await store.update('fastflowlm', {
    pmode: 'turbo',
    ctx_len: '8192',
    prefill_chunk_len: '2048',
    prefix_cache_mb: '1024',
    prefix_slots: '0',
    prefix_min_gain: '0',
  })
  const reopened = await SettingsStore.open(PATH, { fs })
  expect(reopened.get('fastflowlm')).toMatchObject({
    pmode: 'turbo',
    ctx_len: 8192,
    prefill_chunk_len: 2048,
    prefix_cache_mb: 1024,
    prefix_slots: 0,
    prefix_min_gain: 0,
  })
})

it('persists canonical Strata settings and retains the old revision on invalid update or import', async () => {
  const { store, fs } = await openFresh()
  await store.update('strata', { context_length: '8192' })
  const before = fs.files.get(PATH)
  const revision = store.snapshot().revision
  for (const patch of [{ args: ['--experts', '2'] }, { parallel_requests: 0 }, { memory_mode: 'fast' }]) {
    await expect(store.update('strata', patch)).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' })
    await expect(store.importProvider('strata', patch)).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' })
    expect(fs.files.get(PATH)).toBe(before)
    expect(store.snapshot().revision).toBe(revision)
  }
  expect(store.get('strata').context_length).toBe(8192)
})
