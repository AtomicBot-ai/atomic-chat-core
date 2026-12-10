import { createHash, randomUUID } from 'node:crypto'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { setTimeout as sleep } from 'node:timers/promises'
import { AtomicCoreError } from '../../contracts/index.js'
import type { SessionInfo, SplashBinding, SplashOwnerKey, UnloadResult } from '../../contracts/index.js'
import type { Build, EngineHost } from '../../engine-builds/index.js'
import { generateGatewayKey } from '../managed-text/index.js'
import { parseSplashSettings, splashSettingArgs } from '../../settings/index.js'
import { FifoLock, loadCancelledError, randomFreePort, spawnManaged } from '../shared/index.js'
import type {
  EmitFn,
  GpuClaimHook,
  GpuOccupancy,
  LocalLoadOptions,
  LocalRuntime,
  ManagedProcess,
} from '../shared/index.js'
import { isSplashLaunchId, splashLaunchId } from './launch.js'
import { parseSplashOwner, splashLoopAdapterDirectory } from './descriptor.js'
import { splashGateway, splashReady, splashRoutePolicy, splashServeProgress } from './http.js'
import type { SplashReady, SplashServeProgress } from './http.js'
import type { SplashLocalBinding } from './operations.js'
import { splashEnvironment } from './preparation.js'
import type { SplashProcessJournal } from './process.js'

interface Options {
  build(): Promise<Build | undefined>
  binding(modelId: string, variantId?: string, owner?: SplashOwnerKey): SplashLocalBinding | undefined
  validate(
    binding: SplashLocalBinding,
    build: Build,
    signal: AbortSignal
  ): Promise<{ cache: string; prepared: string }>
  prepBuilds?(): string[]
  stopPreparations(): Promise<void>
  settings(): Record<string, unknown>
  allowedHosts: string[]
  processJournal: SplashProcessJournal
  claimGpu?: GpuClaimHook
  emit: EmitFn
  lock?: FifoLock
  spawn?: typeof spawnManaged
  fetch?: typeof fetch
  port?: typeof randomFreePort
  gateway?: typeof splashGateway
}

interface Slot {
  modelId: string
  build: string
  generation: string
  binding: SplashLocalBinding
  state?: GpuOccupancy['state']
  session?: SessionInfo
  facts?: SplashReady
  latestProgress?: string
  attempt?: { id: string; work: string }
  gateway?: Awaited<ReturnType<typeof splashGateway>>
  abortMonitor?: AbortController
  stopping?: Promise<boolean>
}

const busy = () =>
  new AtomicCoreError('GPU_BUSY', 'Splash process exit is unconfirmed. Metal is still reserved.')
const loadFailure = () =>
  new AtomicCoreError('MODEL_LOAD_FAILED', 'Splash stopped before its session was ready.')
const portInUse = Symbol('Splash port in use')

async function progress(path: string, pid: number): Promise<SplashServeProgress | null> {
  try {
    return splashServeProgress(JSON.parse(await readFile(path, 'utf8')) as unknown, pid)
  } catch {
    return null
  }
}

function internalModel(binding: SplashLocalBinding) {
  const identity = [
    binding.model_id,
    binding.variant_id,
    binding.owner.provider,
    binding.owner.model_id,
    binding.owner.variant_id,
  ]
  return 'atomic/' + createHash('sha256').update(JSON.stringify(identity)).digest('hex').slice(0, 40)
}

export class SplashRuntime implements LocalRuntime {
  private readonly closing = new AbortController()
  private readonly lock: FifoLock
  private readonly pending = new Map<
    string,
    {
      abort: AbortController
      load: Promise<SessionInfo>
      variant: unknown
      owner: SplashOwnerKey | undefined
    }
  >()
  private readonly held = new Map<string, Slot>()

  constructor(private readonly options: Options) {
    this.lock = options.lock ?? new FifoLock()
  }

  engineHost(): EngineHost {
    return {
      exclusive: (fn) => this.lock.run(fn),
      inUse: async () => {
        await this.options.processJournal.pruneExited()
        return [
          ...new Set([
            ...this.options.processJournal.holds().map(({ build }) => build),
            ...[...this.held.values()].map(({ build }) => build),
            ...(this.options.prepBuilds?.() ?? []),
          ]),
        ]
      },
      activate: async () => {},
    }
  }

  list(): SessionInfo[] {
    return [...this.held.values()].flatMap(({ session, facts }) => (session && facts ? [{ ...session }] : []))
  }

  private slot(id: string): Slot | undefined {
    return (
      this.held.get(id) ??
      (!isSplashLaunchId(id) ? [...this.held.values()].find((row) => row.binding.model_id === id) : undefined)
    )
  }

  sessionIdForBinding(binding: SplashBinding): string {
    const id = splashLaunchId(binding)
    return [...this.held.values()].find((row) => splashLaunchId(row.binding) === id)?.modelId ?? id
  }

  findSession(id: string): SessionInfo | undefined {
    const row = this.slot(id)
    return row?.session && row.facts ? { ...row.session } : undefined
  }

  getLoadedModels(): string[] {
    return this.list().map(({ model_id }) => model_id)
  }
  isLoading(id: string): boolean {
    return this.pending.has(id)
  }

  routePolicy(id: string) {
    const row = this.slot(id)
    return row?.facts && splashRoutePolicy(row.facts)
  }

  holdsBinding(binding: SplashLocalBinding): boolean {
    return (
      [...this.held.values()].some((row) => row.binding.fingerprint === binding.fingerprint) ||
      this.options.processJournal
        .holds()
        .some(({ modelId, kind }) => modelId === binding.model_id && kind !== 'preparation')
    )
  }

  capabilities(id: string, variant?: string, owner?: SplashOwnerKey) {
    const row = this.slot(id)
    if (
      !row?.facts ||
      (variant !== undefined && variant !== row.binding.variant_id) ||
      (owner && !isDeepStrictEqual(owner, row.binding.owner))
    )
      return undefined
    return { ...row.facts, variant: row.binding.variant_id, owner: structuredClone(row.binding.owner) }
  }

  gpuOccupancy(): GpuOccupancy[] {
    const managed = new Set([...this.held.values()].map(({ attempt }) => attempt?.id))
    const holds = this.options.processJournal.holds().filter(({ id }) => !managed.has(id))
    return [
      ...[...this.held.entries()].flatMap(([model_id, row]): GpuOccupancy[] =>
        row.state ? [{ model_id, cards: 'all', auxiliary: false, state: row.state }] : []
      ),
      ...holds
        .filter(({ kind }) => kind !== 'preparation')
        .map(({ modelId }): GpuOccupancy => ({
          model_id: modelId,
          cards: 'all',
          auxiliary: false,
          state: 'stop-unconfirmed',
        })),
    ]
  }

  async load(id: string, options: LocalLoadOptions = {}): Promise<SessionInfo> {
    if (this.closing.signal.aborted) throw new AtomicCoreError('CORE_NOT_RUNNING', 'Splash is shutting down.')
    if (options.signal?.aborted) throw loadCancelledError()
    const active = this.findSession(id)
    const selection = this.slot(id)?.binding
    const variant = options.overrides?.variant_id
    const rawOwner = options.overrides?.owner
    const owner = rawOwner === undefined ? undefined : parseSplashOwner(rawOwner)
    if (
      active &&
      (variant === undefined || variant === selection?.variant_id) &&
      (owner === undefined || isDeepStrictEqual(owner, selection?.owner))
    )
      return active
    if (!this.pending.has(id) && this.slot(id) && !(await this.unload(id)).success) throw busy()
    // Recheck after await because an unload may have served multiple competing loads.
    const queued = this.pending.get(id)
    if (queued) {
      const current = this.held.get(id)?.binding
      if (
        (variant !== undefined && variant !== (current?.variant_id ?? queued.variant)) ||
        (owner !== undefined && !isDeepStrictEqual(owner, current?.owner ?? queued.owner))
      )
        throw new AtomicCoreError('SPLASH_OPERATION_CONFLICT', 'Another Splash variant is already loading.')
      return queued.load
    }
    const abort = new AbortController()
    const signal = AbortSignal.any([
      abort.signal,
      this.closing.signal,
      ...(options.signal ? [options.signal] : []),
    ])
    const load = this.start(id, options, signal).finally(() => {
      this.pending.delete(id)
    })
    this.pending.set(id, { abort, load, variant, owner })
    return load
  }

  private async start(id: string, options: LocalLoadOptions, signal: AbortSignal) {
    if (options.isEmbedding || options.exePath || options.port !== undefined)
      throw new AtomicCoreError(
        'INVALID_ARGUMENT',
        'Splash requires its packaged chat server and private port.'
      )
    const { variant_id, owner, ...overrides } = options.overrides ?? {}
    if (variant_id !== undefined && typeof variant_id !== 'string')
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Splash needs a variant identifier.')
    const settings = parseSplashSettings({
      ...this.options.settings(),
      ...overrides,
      ...(options.timeoutSecs !== undefined && { timeout: options.timeoutSecs }),
    })
    let row: Slot | undefined
    try {
      const current = await this.lock.run(async () => {
        signal.throwIfAborted()
        const build = await this.options.build()
        if (!build?.splashRelease)
          throw new AtomicCoreError('UNSUPPORTED_BACKEND', 'Install a compatible Splash build first.')
        const binding = this.options.binding(
          id,
          variant_id,
          owner === undefined ? undefined : parseSplashOwner(owner)
        )
        if (!binding)
          throw new AtomicCoreError('MODEL_NOT_FOUND', 'Prepare this Splash variant before loading it.')
        const activeAttempts = new Set([...this.held.values()].map(({ attempt }) => attempt?.id))
        for (const hold of this.options.processJournal.holds()) {
          if (
            hold.modelId === binding.model_id &&
            hold.kind !== 'preparation' &&
            !activeAttempts.has(hold.id) &&
            !(await this.options.processJournal.stop(hold.id))
          )
            throw busy()
        }
        if (settings.vision === 'off' && !binding.descriptor.language_only)
          throw new AtomicCoreError(
            'MODEL_ENGINE_INCOMPATIBLE',
            'Select a prepared text-only Splash variant.'
          )
        const slot = { modelId: id, build: build.dir, generation: randomUUID(), binding }
        this.held.set(id, slot)
        row = slot
        return { build, slot }
      })
      const { slot, build } = current
      const { cache, prepared } = await this.options.validate(slot.binding, build, signal)
      const args = splashSettingArgs(settings, slot.binding.descriptor.family)
      const adapter = splashLoopAdapterDirectory(slot.binding.descriptor)
      if (adapter !== undefined) args.push('--loop-adapter', join(cache, 'adapter', adapter))
      const grant = () => {
        ;(slot as Slot).state = 'loading'
      }
      if (this.options.claimGpu)
        await this.options.claimGpu(
          { model_id: id, cards: 'all', auxiliary: false, soleSessionOfProvider: true },
          signal,
          grant
        )
      else grant()
      const deadline = AbortSignal.timeout(settings.timeout * 1000)
      const startup = AbortSignal.any([signal, deadline])
      const ports = new Set(this.options.processJournal.holds().map(({ port }) => port))
      for (let attempt = 0; attempt < 3; attempt++) {
        const port = await (this.options.port ?? randomFreePort)(ports)
        ports.add(port)
        try {
          return await this.launch(
            slot,
            build,
            cache,
            prepared,
            args,
            settings.persistent_cache,
            port,
            startup
          )
        } catch (error) {
          if (error === portInUse && (await this.stopAttempt(slot))) continue
          if (deadline.aborted && !signal.aborted)
            throw new AtomicCoreError(
              'MODEL_LOAD_TIMED_OUT',
              'Splash did not finish loading before the timeout.'
            )
          throw error
        }
      }
      throw new AtomicCoreError('MODEL_LOAD_FAILED', 'Could not bind a private Splash port.')
    } catch (error) {
      if (row && !(await this.stop(id, row))) throw busy()
      if (signal.aborted) throw loadCancelledError()
      throw error === portInUse ? loadFailure() : error
    }
  }

  private async launch(
    row: Slot,
    build: Build,
    cache: string,
    prepared: string,
    settings: string[],
    persistent: boolean,
    port: number,
    signal: AbortSignal
  ) {
    signal.throwIfAborted()
    const release = build.splashRelease!
    const bundle = join(build.dir, release.bundle.root)
    const work = await mkdtemp(join(cache, 'session-'))
    const model = internalModel(row.binding)
    const apiKey = generateGatewayKey()
    const record = join(work, 'serve.json')
    let child: ManagedProcess
    const intent = await this.options.processJournal.begin(row.binding.model_id, build.dir, port)
    row.attempt = { id: intent.id, work }
    try {
      const env = await splashEnvironment(bundle, work)
      const args = [
        '-u',
        '-B',
        '-s',
        '-P',
        '-m',
        release.entrypoints.server_module,
        prepared,
        '--model',
        model,
        '--served-model-name',
        row.binding.model_id,
        '--announce-served-name',
        '--binary',
        join(bundle, release.entrypoints.engine),
        '--host',
        '127.0.0.1',
        '--port',
        String(port),
        '--no-webui',
        '--serve-record',
        record,
        ...settings,
      ]
      if (persistent) args.push('--cache-dir', join(cache, 'prefix-cache'))
      env.SPLASH_API_KEY = apiKey
      env.SPLASH_APP_PID = String(process.pid)
      signal.throwIfAborted()
      this.emitProgress(row, { phase: 'starting' })
      child = (this.options.spawn ?? spawnManaged)(
        {
          exe: join(bundle, release.entrypoints.python),
          args,
          env,
          cwd: work,
          detached: true,
        },
        undefined,
        { captureOutput: false }
      )
    } catch (error) {
      await this.options.processJournal.failedToSpawn(intent.id)
      throw error
    }
    if (!child.pid) {
      await this.options.processJournal.failedToSpawn(intent.id)
      throw loadFailure()
    }
    await this.options.processJournal.started(intent.id, child.pid)
    const identity = { model, apiKey, port, pid: child.pid }
    let exited = false
    void child.exited.then(() => {
      exited = true
    })
    while (!signal.aborted) {
      const stage = await progress(record, child.pid)
      if (stage?.phase === 'failed') {
        this.emitProgress(row, stage)
        if (stage.failure === 'port') throw portInUse
        throw loadFailure()
      }
      if (exited || child.spawnFailure()) throw loadFailure()
      if (stage && stage.phase !== 'ready') this.emitProgress(row, stage)
      const facts = await splashReady(identity, signal, this.options.fetch)
      if (facts) {
        signal.throwIfAborted()
        const gateway = await (this.options.gateway ?? splashGateway)(
          { ...identity, launchModel: row.modelId, servedModel: row.binding.model_id },
          this.options.allowedHosts,
          () => row.facts
        )
        row.gateway = gateway
        signal.throwIfAborted()
        const session: SessionInfo = {
          model_id: row.modelId,
          model_path: prepared,
          pid: child.pid,
          port: gateway.port,
          api_key: gateway.apiKey,
          is_embedding: false,
          generation: row.generation,
        }
        row.state = 'ready'
        row.session = session
        row.facts = facts
        this.emitProgress(row, { phase: 'ready' })
        this.options.emit('session:started', { ...session, provider: 'splash' })
        const monitor = new AbortController()
        row.abortMonitor = monitor
        void this.monitor(row, identity, record, facts.instanceId, child.exited, monitor.signal)
        return session
      }
      await sleep(250, undefined, { signal })
    }
    signal.throwIfAborted()
    throw loadFailure()
  }

  private async monitor(
    row: Slot,
    identity: { model: string; apiKey: string; port: number; pid: number },
    record: string,
    instanceId: string,
    exited: ManagedProcess['exited'],
    signal: AbortSignal
  ) {
    const id = row.modelId
    try {
      while (!signal.aborted) {
        const done = await Promise.race([exited.then(() => true), sleep(1000, false, { signal, ref: false })])
        if (signal.aborted) return
        const stage = await progress(record, identity.pid)
        if (done || stage?.phase === 'failed') break
        const facts =
          stage?.phase === 'recovering'
            ? null
            : await splashReady({ ...identity, instanceId }, signal, this.options.fetch)
        if (signal.aborted) return
        if (!facts) {
          delete row.facts
          row.state = 'loading'
          this.emitProgress(row, { phase: 'recovering' })
        } else {
          row.facts = facts
          row.state = 'ready'
          this.emitProgress(row, { phase: 'ready' })
        }
      }
    } catch {
      if (signal.aborted) return
    }
    if (!signal.aborted) {
      this.options.emit('session:died', {
        provider: 'splash',
        model_id: id,
        pid: identity.pid,
        exit_code: null,
        signal: null,
        message: 'Splash stopped serving this session.',
      })
      await this.stop(id, row).catch(() => {})
    }
  }

  private emitProgress(row: Slot, stage: SplashServeProgress) {
    const latest = JSON.stringify(stage)
    if (row.latestProgress === latest) return
    row.latestProgress = latest
    this.options.emit('splash:session', {
      ...stage,
      generation: row.generation,
      model_id: row.modelId,
      variant_id: row.binding.variant_id,
    })
  }

  private async stopAttempt(row: Slot) {
    const attempt = row.attempt
    if (!attempt) return true
    if (!(await this.options.processJournal.stop(attempt.id))) return false
    delete row.attempt
    await rm(attempt.work, { recursive: true, force: true }).catch(() => {})
    return true
  }

  async unload(id: string): Promise<UnloadResult> {
    const key = this.slot(id)?.modelId ?? id
    const pending = this.pending.get(key)
    if (pending) {
      pending.abort.abort()
      await pending.load.catch(() => {})
    }
    const row = this.held.get(key)
    const active = !row || (await this.stop(key, row))
    let previous = true
    if (!isSplashLaunchId(id) && active) {
      for (const hold of this.options.processJournal
        .holds()
        .filter(({ modelId, kind }) => modelId === id && kind !== 'preparation'))
        if (!(await this.options.processJournal.stop(hold.id).catch(() => false))) previous = false
    }
    return active && previous ? { success: true } : { success: false, error: busy().message }
  }

  private stop(id: string, row: Slot): Promise<boolean> {
    if (row.stopping) return row.stopping
    row.abortMonitor?.abort()
    const session = row.session
    delete row.facts
    delete row.session
    if (row.state) row.state = 'stopping'
    row.stopping = (async () => {
      await row.gateway?.close().catch(() => {})
      delete row.gateway
      if (session)
        this.options.emit('session:unloaded', { provider: 'splash', model_id: id, pid: session.pid })
      if (!(await this.stopAttempt(row).catch(() => false))) {
        row.state = 'stop-unconfirmed'
        return false
      }
      this.held.delete(id)
      return true
    })().finally(() => {
      delete row.stopping
    })
    return row.stopping
  }

  async autoIncreaseCtx(id: string) {
    return {
      ok: false as const,
      reason: this.findSession(id) ? ('unsupported' as const) : ('not-loaded' as const),
    }
  }

  async recreateSession(id: string) {
    const row = this.slot(id)
    const binding = row?.binding
    if (!row?.facts) return { ok: false as const, reason: 'not-loaded' as const }
    if (!(await this.unload(id)).success) throw busy()
    return {
      ok: true as const,
      session: await this.load(
        row.modelId,
        binding ? { overrides: { variant_id: binding.variant_id, owner: binding.owner } } : {}
      ),
    }
  }

  async shutdown() {
    this.closing.abort()
    await this.options.stopPreparations()
    await Promise.allSettled([...this.pending.values()].map(({ load }) => load))
    await Promise.allSettled([...this.held].map(([id, row]) => this.stop(id, row)))
  }
}
