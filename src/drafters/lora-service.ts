import { FifoLock } from '../runtime/shared/fifo-lock.js'
import { copyFile, mkdir, realpath, rename, rm, stat } from 'node:fs/promises'
import { basename, extname, isAbsolute, join } from 'node:path'
import { AtomicCoreError } from '../contracts/index.js'
import { diskWriteErrToString, sha256File, type Downloader } from '../downloads/index.js'
import { hfResolveUrl } from '../models/index.js'
import { randomUUID, createHash } from 'node:crypto'
import { inspectAdapter, type LoraImportModel } from './lora-import.js'
import { fileId } from './catalog.js'
import { optionalJson, save } from './storage.js'
import {
  discoverLoras,
  bundledLoras,
  type LoraArtifact,
  type LoraMode,
  type catalogLoras,
} from './lora-catalog.js'

type Catalog = ReturnType<typeof catalogLoras>
type InstalledLora =
  | LoraArtifact
  | (Omit<LoraArtifact, 'repo' | 'revision'> & {
      source: 'local'
      repo?: never
      installation?: string
    })
interface Inventory {
  files: InstalledLora[]
  selections: Record<string, { id: string; target: string; signature: string }>
}
interface Identity {
  source?: string | undefined
  target?: string | undefined
  signature: string
}
export interface LoraLease {
  file: string
  release: () => void
}
function installationKey(model: string, identity: Identity) {
  return createHash('sha256')
    .update(JSON.stringify([model, identity.signature]))
    .digest('hex')
}
function matches(row: InstalledLora, mode: LoraMode, model: string, identity: Identity) {
  if (row.mode !== mode) return false
  if ('installation' in row && row.installation) return row.installation === installationKey(model, identity)
  return row.target.toLowerCase() === identity.target?.toLowerCase()
}

export class LoraService {
  private entries = new Map<string, LoraArtifact>()
  private bundled = new Map<
    string,
    { published: Awaited<ReturnType<typeof bundledLoras>>; expires: number }
  >()
  private transfers = new Map<string, Promise<void>>()
  private verified = new Map<string, string>()
  private refreshAt = 0
  constructor(
    private root: string,
    private downloader: Downloader,
    private request: typeof fetch,
    private catalog: Catalog,
    private chatIdentity: (
      model: string,
      previous?: { target: string; signature: string }
    ) => Promise<Identity>,
    private restart: (model: string, rollback: () => Promise<void>) => Promise<unknown>,
    private refresh: () => Promise<Catalog>,
    private mediaIdentity: (mode: LoraMode, model: string) => Promise<string | undefined>,
    readonly importModels: (format: 'gguf' | 'safetensors') => Promise<LoraImportModel[]>,
    private mutations = new FifoLock()
  ) {
    this.remember(catalog.files)
  }
  private remember(files: LoraArtifact[]) {
    for (const row of files) if (!this.entries.has(row.sha256)) this.entries.set(row.sha256, row)
  }
  private get index() {
    return join(this.root, 'loras', 'index.json')
  }
  private async state(): Promise<Inventory> {
    return (await optionalJson<Inventory>(this.index)) ?? { files: [], selections: {} }
  }
  private path(row: InstalledLora) {
    if (!fileId(row.sha256)) throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid LoRA file ID.')
    return row.mode === 'chat'
      ? join('loras', 'chat', row.sha256 + '.gguf')
      : join('diffusion', 'loras', row.sha256 + '.safetensors')
  }
  async list() {
    return {
      files: (await this.state()).files,
      downloads: this.downloader.snapshot().filter((d) => d.taskId.startsWith('lora:')),
    }
  }
  async search(q: string, target?: string, live = false, source?: string, repoOnly = false) {
    let partial = false
    const repo = source ?? target
    const repoKey = repo?.toLowerCase()
    let snapshot = repoKey ? this.bundled.get(repoKey) : undefined
    if (live && repo && repoKey && (!snapshot || snapshot.expires <= Date.now())) {
      try {
        const published = await bundledLoras(this.request, repo)
        snapshot = { published, expires: Date.now() + (published.partial ? 0 : 300_000) }
        if (this.bundled.size >= 256) this.bundled.delete(this.bundled.keys().next().value!)
        this.bundled.set(repoKey, snapshot)
        this.remember(published.results)
        if (published.origin) this.catalog.sources.set(repoKey, published.origin)
      } catch {
        partial = true
      }
    }
    partial ||= snapshot?.published.partial ?? false
    if (live && !repoOnly && Date.now() >= this.refreshAt) {
      this.refreshAt = Date.now() + 3600000
      try {
        const update = await this.refresh()
        this.remember(update.files)
        for (const [k, v] of update.sources) this.catalog.sources.set(k, v)
        for (const [k, v] of update.familyRepos) this.catalog.familyRepos.set(k, v)
        for (const [k, v] of update.families) this.catalog.families.set(k, v)
      } catch {
        this.refreshAt = Date.now() + 60000
        partial = true
      }
    }
    if (!target && source) target = this.catalog.sources.get(source.toLowerCase()) ?? source
    if (live && !repoOnly) {
      try {
        const found = await discoverLoras(
          this.request,
          q,
          target,
          snapshot?.published.results.length && !snapshot.published.partial ? repo : undefined
        )
        this.remember(found.results)
        partial ||= found.partial
      } catch {
        partial = true
      }
    }
    const installed = (await this.state()).files
    this.remember(installed.filter((row): row is LoraArtifact => !('source' in row)))
    const words = q.toLowerCase().trim().split(/\s+/)
    const bundled = snapshot?.published.results ?? []
    const matchesQuery = (row: InstalledLora) =>
      words.every((w) => [row.repo, row.file, row.target, row.mode].join(' ').toLowerCase().includes(w))
    const rows = [
      ...installed.filter(
        (row) => 'source' in row && (!target || target.toLowerCase() === row.target.toLowerCase())
      ),
      ...bundled.filter(
        (r) => !target || target.toLowerCase() === repoKey || r.target.toLowerCase() === target.toLowerCase()
      ),
      ...[...this.entries.values()]
        .filter((row) => !target || target.toLowerCase() === row.target.toLowerCase())
        .sort((a, b) => Number(b.repo.toLowerCase() === repoKey) - Number(a.repo.toLowerCase() === repoKey)),
    ]
    const unique = new Map<string, InstalledLora>()
    for (const row of rows) if (matchesQuery(row) && !unique.has(row.sha256)) unique.set(row.sha256, row)
    return { partial, target, results: [...unique.values()] }
  }
  install(id: string) {
    const existing = this.transfers.get(id)
    if (existing) return existing
    const row = this.entries.get(id)
    if (!row) throw new AtomicCoreError('INVALID_ARGUMENT', 'Refresh the adapter list before installing.')
    const task = this.download(row).finally(() => this.transfers.delete(id))
    this.transfers.set(id, task)
    return task
  }
  private async download(row: LoraArtifact) {
    const existing = (await this.state()).files.find((file) => file.sha256 === row.sha256)
    if (existing && 'source' in existing) {
      if (existing.mode !== row.mode || existing.target.toLowerCase() !== row.target.toLowerCase())
        throw new AtomicCoreError(
          'MODEL_INCOMPATIBLE',
          'These weights are installed for a different base model.'
        )
      await this.verify(existing)
      return
    }
    const relative = this.path(row)
    await this.downloader.download(
      'lora:' + row.sha256,
      [
        {
          url: hfResolveUrl(row.repo, row.file, row.revision),
          save_path: relative,
          size: row.size,
          sha256: row.sha256,
          model_id: 'lora:' + row.sha256,
        },
      ],
      { resume: true }
    )
    const path = join(this.root, relative)
    await this.verify(row)
    await inspectAdapter(path, row.mode)
    await this.mutations.run(async () => {
      const state = await this.state()
      const existing = state.files.find((r) => r.sha256 === row.sha256)
      if (existing) {
        if (existing.mode !== row.mode || existing.target.toLowerCase() !== row.target.toLowerCase())
          throw new AtomicCoreError(
            'MODEL_INCOMPATIBLE',
            'These weights are installed for a different base model.'
          )
        return
      }
      state.files.push(row)
      await save(this.index, state)
    })
  }
  async importFile(path: string, mode: LoraMode, model: string) {
    const format = mode === 'chat' ? 'gguf' : 'safetensors'
    if (!isAbsolute(path) || extname(path).toLowerCase() !== '.' + format || !(await stat(path)).isFile())
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Choose a local .' + format + ' file.')
    const models = await this.importModels(format)
    if (!models.some((m) => m.mode === mode && m.model === model))
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Choose an installed base model.')
    const dir = join(this.root, mode === 'chat' ? 'loras/chat' : 'diffusion/loras')
    await mkdir(dir, { recursive: true })
    const staged = join(dir, '.' + randomUUID() + '.tmp')
    try {
      await copyFile(path, staged).catch((error: unknown) => {
        throw new AtomicCoreError('IO_ERROR', diskWriteErrToString(error, 0, 0))
      })
      const base = await inspectAdapter(staged, mode)
      const sha256 = await sha256File(staged)
      const size = (await stat(staged)).size
      return await this.mutations.run(async () => {
        const ctx = await this.identity(mode, model)
        if (ctx.target && base && ctx.target.toLowerCase() !== base.toLowerCase())
          throw new AtomicCoreError(
            'MODEL_INCOMPATIBLE',
            'This adapter declares a different base model: ' + base
          )
        const state = await this.state()
        const previous = state.files.find((row) => row.sha256 === sha256)
        if (previous) {
          if (!matches(previous, mode, model, ctx))
            throw new AtomicCoreError(
              'MODEL_INCOMPATIBLE',
              'These weights are installed for a different base model.'
            )
          await this.verify(previous)
          return previous
        }
        if (this.transfers.has(sha256))
          throw new AtomicCoreError('JOB_BUSY', 'These weights are being downloaded.')
        const row: InstalledLora = {
          source: 'local',
          sha256,
          file: basename(path),
          target: ctx.target ?? base ?? model,
          mode,
          size,
          ...(!ctx.target ? { installation: installationKey(model, ctx) } : {}),
        }
        const dest = join(this.root, this.path(row))
        if ((await realpath(path)) === (await realpath(dest).catch(() => undefined)))
          throw new AtomicCoreError(
            'INVALID_ARGUMENT',
            'Choose a source file outside the managed adapter store.'
          )
        await rename(staged, dest)
        try {
          state.files.push(row)
          await save(this.index, state)
        } catch (e) {
          await rm(dest, { force: true })
          throw e
        }
        return row
      })
    } finally {
      await rm(staged, { force: true })
    }
  }
  cancel(id: string) {
    return this.downloader.cancel('lora:' + id)
  }
  private async identity(
    mode: LoraMode,
    model: string,
    previous?: Inventory['selections'][string]
  ): Promise<Identity> {
    if (
      !model ||
      model.split('/').some((p) => !p || p === '.' || p === '..' || /[\\\0]/.test(p)) ||
      (mode === 'chat' && model.includes(':'))
    )
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid model ID.')
    if (mode === 'chat') return this.chatIdentity(model, previous)
    if (previous?.signature === model) return previous
    const family = model.split(':')[0]
    const target = this.catalog.families.get(mode + ':' + family) ?? (await this.mediaIdentity(mode, model))
    return { target, source: this.catalog.familyRepos.get(mode + ':' + family), signature: model }
  }
  async choices(mode: LoraMode, model: string) {
    const state = await this.state()
    const binding = state.selections[mode + ':' + model]
    const ctx = await this.identity(mode, model)
    const { target, source, signature } = ctx
    const files = state.files.filter((row) => matches(row, mode, model, ctx))
    return {
      target,
      ...(source ? { source } : {}),
      adapterId:
        binding?.signature === signature && files.some((r) => r.sha256 === binding.id) ? binding.id : null,
      files,
    }
  }
  private async verify(row: InstalledLora) {
    const path = join(this.root, this.path(row))
    const info = await stat(path)
    const signature = [info.size, info.mtimeMs, info.ctimeMs].join(':')
    if (this.verified.get(row.sha256) !== signature) {
      if (info.size !== row.size || (await sha256File(path)) !== row.sha256)
        throw new AtomicCoreError('MODEL_FILE_CORRUPT', 'Selected LoRA is incomplete or corrupt.')
      this.verified.set(row.sha256, signature)
    }
    return path
  }
  async resolve(mode: LoraMode, model: string) {
    const state = await this.state()
    const binding = state.selections[mode + ':' + model]
    if (!binding) return
    const ctx = await this.identity(mode, model, binding)
    if (ctx.signature !== binding.signature) return
    const row = state.files.find((r) => r.sha256 === binding.id && matches(r, mode, model, ctx))
    if (!row)
      throw new AtomicCoreError('MODEL_INCOMPATIBLE', 'The selected adapter no longer matches this model.')
    return this.verify(row)
  }
  async acquire(mode: 'image' | 'video', model: string): Promise<LoraLease | undefined> {
    return this.mutations.run(async () => {
      const path = await this.resolve(mode, model)
      if (!path) return
      const lease = Symbol()
      const file = basename(path)
      this.leases.set(lease, file)
      return {
        file,
        release: () => {
          this.leases.delete(lease)
        },
      }
    })
  }
  private leases = new Map<symbol, string>()
  select(mode: LoraMode, model: string, id: string | null) {
    return this.mutations.run(async () => {
      const state = await this.state()
      const key = mode + ':' + model
      const ctx = await this.identity(mode, model, state.selections[key])
      if (id !== null) {
        const row = state.files.find((r) => r.sha256 === id && matches(r, mode, model, ctx))
        if (!row)
          throw new AtomicCoreError('INVALID_ARGUMENT', 'Choose an installed adapter for this checkpoint.')
        await this.verify(row)
      }
      await this.change(
        state,
        key,
        id ? { id, signature: ctx.signature, target: ctx.target ?? model } : undefined
      )
    })
  }
  private async change(state: Inventory, key: string, next: Inventory['selections'][string] | undefined) {
    const old = state.selections[key]
    if (old?.id === next?.id && old?.signature === next?.signature) return
    const set = async (value: typeof next) => {
      if (value) state.selections[key] = value
      else delete state.selections[key]
      await save(this.index, state)
    }
    await set(next)
    if (key.startsWith('chat:')) {
      try {
        await this.restart(key.slice(5), () => set(old))
      } catch (error) {
        await set(old)
        throw error
      }
    }
  }
  remove(id: string) {
    return this.mutations.run(async () => {
      const state = await this.state()
      const row = state.files.find((r) => r.sha256 === id)
      if (!row) return
      if (this.transfers.has(id) || [...this.leases.values()].includes(basename(this.path(row))))
        throw new AtomicCoreError('JOB_BUSY', 'This LoRA is in use.')
      for (const [key, binding] of Object.entries(state.selections))
        if (binding.id === id) await this.change(state, key, undefined)
      state.files = state.files.filter((r) => r.sha256 !== id)
      await save(this.index, state)
      await rm(join(this.root, this.path(row)), { force: true })
    })
  }
}
