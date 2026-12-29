/**
 * The live half of the llama.cpp runtime: it turns a load plan into a running `llama-server` and
 * keeps the session table the app's `model-factory.ts`, the Rust agent and `/v1` all read
 * (PLAN.md §3.2, §3.3). Policy lives in `load-plan.ts` and `args.ts`; this file owns processes.
 *
 * What it guarantees:
 *  - a session exists only while its process does — the exit watcher removes it and emits
 *    `session:died`, so nothing dials a dead port;
 *  - every spawned process is journalled *before* it can be forgotten, so a crashed owner leaves a
 *    trail the next owner can clean up (PLAN.md §3.4);
 *  - the two post-failure retries of `performLoad` (drop mmproj, drop MTP) happen here, once each,
 *    and so does the one retry on another installed build when this one cannot run on the machine;
 *  - every failed spawn says, on the last line of its details, how and where the process stopped
 *    (`atomic-core-diag`, `src/contracts/load-diag.ts`);
 *  - stderr is fed to the device accumulator while loading, which is the only place llama.cpp says
 *    which device it actually used;
 *  - a load the user cancels stops wherever it is — queued, planning, spawning or just ready — kills
 *    what it started at once, and never falls into a retry.
 */

import type { WriteStream } from 'node:fs'
import { dirname, win32 } from 'node:path'
import { finished } from 'node:stream/promises'
import { AtomicCoreError } from '../../contracts/index.js'
import type {
  ContextPlan,
  CoreEvents,
  DeviceInfo,
  LocalProviderId,
  RuntimeDeviceInfo,
  SessionInfo,
  UnloadResult,
} from '../../contracts/index.js'
import { DEFAULT_CTX_LEN, computeNextCtxLen } from './ctx-ladder.js'
import type { DataLayout } from '../../config/index.js'
import type { ChildProcessRecord, ProcessJournal } from '../../lock/index.js'
import { processStartId } from '../../lock/index.js'
import type { ModelRegistry } from '../../models/index.js'
import {
  isDecisionCheckpointDir,
  isDecisionGguf,
  readGgufMetadataFromFile,
  standaloneGgufRefusal,
} from '../../models/index.js'
import { resolveLlama3TemplateOverride, STRICT_SYSTEM_GUARD_SIGNATURE } from '../../speculative/index.js'
import { checkDflashSupport } from '../../speculative/dflash-registry.js'
import { checkGemmaMtpSupport } from '../../speculative/gemma-mtp-registry.js'
import {
  buildProcessEnv,
  discoverCudaPaths,
  nodeCudaProbeEnv,
  textMentionsCudaRuntime,
  randomFreePort,
  exitedOnTakenPort,
  PORT_TAKEN_ATTEMPTS,
  backendOutputReporter,
  spawnAndAwaitReady,
  spawnManaged,
  LLAMA_READY_MARKERS,
  closeLogStream,
  openLogStream,
  isLoadCancelled,
  raceLoadCancel,
  redactArgs,
  throwIfLoadCancelled,
  hostPid,
} from '../shared/index.js'
import type {
  BackendOutputSink,
  ManagedProcess,
  SpawnSpec,
  CtxIncreaseResult,
  GpuClaimHook,
  GpuOccupancy,
  LocalRuntime,
  RecreateResult,
} from '../shared/index.js'
import {
  matchesSpark,
  sparkRecipes,
  SPARK_BACKEND,
  type SparkOverrides,
  type SparkLoad,
} from './rtx-spark.js'
import { planLlamaArgs } from './args.js'
import type { LlamacppConfigInput } from './args.js'
import { parseDeviceOutput } from './devices.js'
import { classifyProcessOutput } from './errors.js'
import type { ExitInfo } from './errors.js'
import {
  attemptLoadDiag,
  backendFallbackTrigger,
  isWeightsLoadedLine,
  withFallbackDiag,
  withLoadFailureDiag,
} from './load-failure.js'
import type { BackendFallbackTrigger } from './load-failure.js'
import { autoUnloadTargets, llamaGpuFootprint, nextRetry, planLlamaLoad, withPort } from './load-plan.js'
import type { LlamacppEngineSettings, LoadPlan, LoadPlanDeps } from './load-plan.js'
import { classifyBackendMismatch, formatLoadError, isConcreteVersionBackend, packDirOfExe } from './policy.js'
import { verifyDownloadedFile } from '../../downloads/index.js'
import { checkSpecTypeSupport } from './probe.js'
import { RuntimeDeviceAccumulator } from './runtime-device.js'

export type EmitFn = <K extends keyof CoreEvents>(name: K, payload: CoreEvents[K]) => void

export interface RuntimeSettings {
  config: LlamacppConfigInput
  engine: LlamacppEngineSettings
}

export type { CtxIncreaseResult } from '../shared/index.js'

export interface LoadOptions {
  /** Per-model overrides, canonical keys (the `settings` argument of the extension's `load()`). */
  overrides?: Partial<LlamacppConfigInput> & SparkOverrides
  isEmbedding?: boolean
  /** Use this executable instead of resolving one (CLI `--bin`). */
  exePath?: string
  /** Feature-gating tag for an explicit executable; neutral when omitted. */
  versionBackend?: string
  /** Explicit model/projector paths bypass `model.yml` resolution (CLI flags). */
  modelPath?: string
  mmprojPath?: string
  /** Exact readiness timeout for CLI parity; provider loads keep the application floor. */
  timeoutSecs?: number
  /** Append backend stdout/stderr to this path for the lifetime of the session. */
  logPath?: string
  /** Relay backend stdout/stderr through authenticated `core:log` events. */
  verbose?: boolean
  /** Bind the server to this port instead of a random free one (CLI `--port`). */
  port?: number
  /** Skip the auto-unload of other text models. */
  bypassAutoUnload?: boolean
  /** Aborted when the user cancels this load; the load rejects with `MODEL_LOAD_CANCELLED`. */
  signal?: AbortSignal
}

export interface LlamacppRuntimeOptions {
  sparkHardware?: () => Promise<Parameters<typeof matchesSpark>[0]>
  installSparkBackend?: (backend: string) => Promise<string>
  selectedLoraPath?: (modelId: string) => Promise<string | undefined>
  selectedDsparkPath?: (modelId: string) => Promise<string | undefined>
  layout: DataLayout
  registry: ModelRegistry
  /** Owner instance that will be recorded as the parent of every spawned process. */
  instanceId: string
  provider?: LocalProviderId
  journal?: ProcessJournal | undefined
  emit?: EmitFn
  platform?: NodeJS.Platform
  baseEnv?: NodeJS.ProcessEnv
  fetch?: typeof fetch
  /**
   * Every stdout/stderr line the backend prints, for the life of the session. A throwing sink is
   * swallowed, with one `warn` through `log` per session.
   */
  backendOutput?: BackendOutputSink
  /** The core's own logger: the one warning about a throwing `backendOutput` sink goes here. */
  log?: (level: 'debug' | 'info' | 'warn' | 'error', message: string) => void
  /** Provider settings for a load; re-read per load so a settings change lands on the next one. */
  readSettings: () => Promise<RuntimeSettings>
  /** Resolve `<version>/<backend>` to an installed executable (the backend service in a full core). */
  ensureBackendReady?: LoadPlanDeps['ensureBackendReady'] | undefined
  /**
   * The one retry on another build (`llamaBackendFallback` in a full core): `failed` cannot run on
   * this machine (`reason`); remember that, and answer the next installed build to try, or nothing.
   * Asked at most once per load. Absent, such a load fails on the build it was given.
   */
  backendFallback?:
    | ((
        failed: { version: string; backend: string },
        reason: BackendFallbackTrigger
      ) => Promise<{ version: string; backend: string } | undefined>)
    | undefined
  resolveLatestBackend?: LoadPlanDeps['resolveLatestBackend'] | undefined
  cpuInfo?: LoadPlanDeps['cpuInfo'] | undefined
  unifiedMemory?: LoadPlanDeps['unifiedMemory'] | undefined
  systemMemory?: LoadPlanDeps['systemMemory'] | undefined
  ensureGemmaMtpDraft?: LoadPlanDeps['ensureGemmaMtpDraft'] | undefined
  ensureDflashDraft?: LoadPlanDeps['ensureDflashDraft'] | undefined
  /** Model that must never be auto-unloaded. */
  transcriptionModelId?: string
  /**
   * Core's GPU residency (spec `gpu-residency`): asked once a load knows its backend, before anything
   * is spawned, to free the cards it will take from every other engine. Absent, nothing is asked.
   */
  claimGpu?: GpuClaimHook | undefined
  /**
   * Refuses a file this engine cannot run (a PrismML-only Bonsai file on stock llama.cpp), by
   * throwing. Asked before the auto-unload, so a refused load never costs the user the chat model.
   */
  checkCompatibility?:
    ((target: { modelId: string; modelPath: string; sha256?: string }) => Promise<void>) | undefined
  /**
   * Read a model's GGUF metadata. A seam because the model's trained context comes from here, and
   * it is what decides when the context ladder has nowhere left to climb — untestable otherwise
   * without hand-building a GGUF file.
   */
  readGgufMetadata?: LoadPlanDeps['readGgufMetadata'] | undefined
  /** Test seam. */
  spawn?: typeof spawnAndAwaitReady | undefined
  probeDevicesWith?: ((spec: SpawnSpec) => ManagedProcess) | undefined
}

interface Session {
  info: SessionInfo
  process: ManagedProcess
  plan: LoadPlan
  /** The model's own settings it was loaded with, kept by the reloads core starts itself. */
  overrides?: Partial<LlamacppConfigInput> | undefined
  devices: RuntimeDeviceAccumulator
  journalled: boolean
  logStream?: WriteStream
}

export const DEVICE_PROBE_TIMEOUT_MS = 10_000

function deviceProbeSpawnFailure(cause: Error, details = cause.message): AtomicCoreError {
  return new AtomicCoreError('BINARY_NOT_FOUND', 'Cannot run the llama.cpp backend.', details, {
    cause,
    diagnostic: {
      component: 'runtime',
      operation: 'request',
      stage: 'spawn',
      operationDetail: 'device_probe_spawn_failed',
    },
  })
}

export class LlamacppRuntime implements LocalRuntime {
  private readonly sessions = new Map<string, Session>()
  private readonly loading = new Map<string, Promise<SessionInfo>>()
  private readonly deviceProbes = new Map<string, Promise<DeviceInfo[]>>()
  /** Loads past their GPU claim and not yet a session: they hold their cards as `loading`. */
  private readonly claimed = new Map<string, GpuOccupancy>()
  /**
   * Sessions being stopped: out of the session table, but their process has not exited yet, so they
   * still hold their cards (`stopping`) and a second unload waits for the same exit.
   */
  private readonly stopping = new Map<string, { session: Session; done: Promise<UnloadResult> }>()
  private loadTail: Promise<void> = Promise.resolve()
  private readonly shutdownController = new AbortController()
  private closing = false
  private shutdownPromise: Promise<void> | undefined
  private readonly provider: LocalProviderId
  private readonly platform: NodeJS.Platform
  private readonly emit: EmitFn
  private readonly fetchImpl: typeof fetch

  constructor(private readonly options: LlamacppRuntimeOptions) {
    this.provider = options.provider ?? 'llamacpp-upstream'
    this.platform = options.platform ?? process.platform
    this.emit = options.emit ?? (() => {})
    this.fetchImpl = options.fetch ?? fetch
  }

  list(): SessionInfo[] {
    return [...this.sessions.values()].map((s) => ({ ...s.info }))
  }

  findSession(modelId: string): SessionInfo | undefined {
    const session = this.sessions.get(modelId)
    return session ? { ...session.info } : undefined
  }

  getLoadedModels(): string[] {
    return [...this.sessions.keys()]
  }

  /** The GPUs every session holds, and every load past its claim, for core's residency rule. */
  gpuOccupancy(): GpuOccupancy[] {
    const ready = [...this.sessions.values()].map((session): GpuOccupancy => {
      return { model_id: session.plan.modelId, ...this.footprint(session.plan), state: 'ready' }
    })
    const stopping = [...this.stopping.values()].map(({ session }): GpuOccupancy => ({
      model_id: session.plan.modelId,
      ...this.footprint(session.plan),
      state: 'stopping',
    }))
    const loading = [...this.claimed.values()].filter((claim) => !this.sessions.has(claim.model_id))
    return [...ready, ...stopping, ...loading]
  }

  private footprint(plan: LoadPlan): Pick<GpuOccupancy, 'cards' | 'auxiliary'> {
    return llamaGpuFootprint(plan, this.options.transcriptionModelId)
  }

  getRuntimeDeviceInfo(modelId: string): RuntimeDeviceInfo | undefined {
    return this.sessions.get(modelId)?.devices.snapshot()
  }

  getMaxCtxTrain(modelId: string): number | undefined {
    return this.sessions.get(modelId)?.plan.maxCtxTrain
  }

  /** The context plan a session was loaded with (`context-plan.ts`): the largest window this device holds for it. */
  getContextPlan(modelId: string): ContextPlan | undefined {
    return this.sessions.get(modelId)?.plan.contextPlan
  }

  isLoading(modelId: string): boolean {
    return this.loading.has(modelId)
  }

  /**
   * The pack directories the sessions run from, the ones still stopping included: what an engine
   * removal must leave alone (change `unify-engine-lifecycle`, task 2.4). `<pack>/build/bin/<exe>`,
   * or the legacy flat `<pack>/<exe>`.
   */
  buildDirsInUse(): string[] {
    const sessions = [...this.sessions.values(), ...[...this.stopping.values()].map(({ session }) => session)]
    return [...new Set(sessions.map((session) => packDirOfExe(session.plan.exePath)))]
  }

  /**
   * Run `fn` in the load queue's turn: it starts once the load in flight is done, and every load asked
   * for meanwhile waits for it. An engine update or removal switches or deletes a build in here, so no
   * load ever starts from a build half-way through either.
   */
  exclusive<T>(fn: () => Promise<T>): Promise<T> {
    return this.enqueueLoad(fn)
  }

  /** Load a model, or join the load already in flight for it. */
  async load(modelId: string, opts: LoadOptions = {}): Promise<SessionInfo> {
    this.assertRunning()
    const existing = this.sessions.get(modelId)
    if (existing) return { ...existing.info }
    const inFlight = this.loading.get(modelId)
    if (inFlight) return raceLoadCancel(inFlight, opts.signal)
    const candidate =
      this.provider === 'llamacpp-upstream' &&
      !opts.exePath &&
      !opts.modelPath &&
      !opts.isEmbedding &&
      this.options.sparkHardware
        ? sparkRecipes.find((p) => p.id === modelId.replaceAll('\\', '/'))
        : undefined
    const start = (spark?: SparkLoad) => {
      if (opts.overrides?.rtx_spark_recipe && opts.overrides.rtx_spark_recipe !== spark?.profile.recipe)
        throw new AtomicCoreError(
          'INVALID_ARGUMENT',
          'RTX Spark profile unavailable for this model or device.'
        )
      return this.enqueueLoad(() => this.loadOnce(modelId, opts, spark), opts.signal)
    }
    // An installer takes the same exclusive queue during activation. Install before entering it.
    const pending = candidate
      ? raceLoadCancel(
          (async () => {
            const doc = await this.options.registry.read(modelId)
            if (
              !doc.rtx_spark_recipe ||
              !this.options.sparkHardware ||
              !matchesSpark(await this.options.sparkHardware(), candidate)
            )
              return undefined
            if (doc.rtx_spark_recipe !== candidate.recipe || !this.options.installSparkBackend)
              throw new AtomicCoreError(
                'INVALID_ARGUMENT',
                'Unsupported RTX Spark recipe. Update Atomic Chat.'
              )
            throwIfLoadCancelled(opts.signal)
            return { profile: candidate, version: await this.options.installSparkBackend(SPARK_BACKEND) }
          })(),
          opts.signal
        ).then(start)
      : start()
    const started = pending.finally(() => this.loading.delete(modelId))
    this.loading.set(modelId, started)
    return started
  }

  private async loadOnce(modelId: string, opts: LoadOptions, spark?: SparkLoad): Promise<SessionInfo> {
    this.assertRunning()
    throwIfLoadCancelled(opts.signal)
    const settings = await this.options.readSettings()
    throwIfLoadCancelled(opts.signal)
    await this.assertStandaloneModel(modelId, opts)
    throwIfLoadCancelled(opts.signal)
    await this.assertCompatible(modelId, opts)
    throwIfLoadCancelled(opts.signal)
    const config: LlamacppConfigInput = { ...settings.config }
    if (spark) config.version_backend = spark.version + '/' + SPARK_BACKEND
    else if (opts.exePath) config.version_backend = opts.versionBackend ?? 'cli/llama-server'
    else {
      const configured = String(config.version_backend ?? '').trim()
      if (configured === '' || configured === 'none') {
        throw new AtomicCoreError(
          'BINARY_NOT_FOUND',
          'No llama.cpp backend is installed in this data folder.',
          `install one in the app, or point at a binary with --bin (${this.options.layout.provider(this.provider).backendsDir})`
        )
      }
      if (!isConcreteVersionBackend(configured) && !configured.startsWith('latest/')) {
        // Preserve the load-plan's INVALID_ARGUMENT wording for malformed, non-empty settings.
        config.version_backend = configured
      }
    }
    const isEmbedding = opts.isEmbedding ?? false
    const targets = autoUnloadTargets(this.list(), {
      autoUnload: opts.overrides?.auto_unload ?? config.auto_unload ?? true,
      isEmbedding,
      bypassAutoUnload: opts.bypassAutoUnload ?? false,
      ...(this.options.transcriptionModelId !== undefined
        ? { transcriptionModelId: this.options.transcriptionModelId }
        : {}),
    })
    for (const target of targets) {
      throwIfLoadCancelled(opts.signal)
      const result = await this.unloadSession(target)
      if (!result.success) {
        throw new AtomicCoreError(
          'LLAMA_CPP_PROCESS_ERROR',
          `Could not auto-unload model "${target}" before loading "${modelId}".`,
          result.error
        )
      }
    }
    this.assertRunning()
    throwIfLoadCancelled(opts.signal)
    if (opts.timeoutSecs !== undefined && (!Number.isFinite(opts.timeoutSecs) || opts.timeoutSecs <= 0)) {
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Load timeout must be a positive number of seconds.')
    }
    // Planning can wait on a backend install or a draft download; a cancel does not wait for them.
    const planWith = async (overrides: Partial<LlamacppConfigInput> | undefined): Promise<LoadPlan> => {
      const planned = await raceLoadCancel(
        planLlamaLoad(
          {
            provider: this.provider,
            modelId,
            config,
            engine: settings.engine,
            ...(spark ? { spark } : {}),
            overrides,
            ...(opts.modelPath !== undefined ? { modelPath: opts.modelPath } : {}),
            ...(opts.mmprojPath !== undefined ? { mmprojPath: opts.mmprojPath } : {}),
            ...(opts.timeoutSecs !== undefined ? { timeoutSecs: opts.timeoutSecs } : {}),
            isEmbedding,
            dataFolder: this.options.layout.root,
            ...(this.options.transcriptionModelId !== undefined
              ? { transcriptionModelId: this.options.transcriptionModelId }
              : {}),
          },
          this.planDeps(opts)
        ),
        opts.signal
      )
      return opts.port !== undefined ? { ...planned, port: opts.port } : planned
    }
    let plan = await planWith(opts.overrides as Partial<LlamacppConfigInput> | undefined)

    // GPU residency: the backend is known now, and nothing is started yet. Every other engine on the
    // cards this build takes is stopped, with its exit confirmed, before the spawn below.
    // It holds its cards as `loading` from the moment core grants the claim, inside core's turn.
    const footprint = this.footprint(plan)
    let occupancy: GpuOccupancy = { model_id: modelId, ...footprint, state: 'loading' }
    const hold = () => {
      this.claimed.set(modelId, occupancy)
    }
    try {
      if (this.options.claimGpu) {
        await this.options.claimGpu({ model_id: modelId, ...footprint }, opts.signal, hold)
        hold()
        this.assertRunning()
        throwIfLoadCancelled(opts.signal)
      } else hold()
      try {
        return await this.spawnWithRetries(plan, opts)
      } catch (error) {
        if (plan.sparkArgs) throw error
        const fallback = await this.backendFallbackPlan(error, plan, opts, planWith)
        if (!fallback) throw error
        const from = plan.backend
        plan = fallback
        // The next build down holds no more cards than the one that failed: the claim stands.
        occupancy = { model_id: modelId, ...this.footprint(plan), state: 'loading' }
        hold()
        try {
          const info = await this.spawnWithRetries(plan, opts)
          this.options.log?.(
            'warn',
            `${plan.provider}/${modelId} loaded on ${plan.version}/${plan.backend} after ${from} could not run on this machine`
          )
          return info
        } catch (fallbackError) {
          throw withFallbackDiag(fallbackError, { from, to: plan.backend, ok: false })
        }
      }
    } finally {
      if (this.claimed.get(modelId) === occupancy) this.claimed.delete(modelId)
    }
  }

  /**
   * The plan of the one retry on another build, or nothing: only for a failure `backendFallbackTrigger`
   * accepts, never for an executable the caller named, a cancelled load or a stopping runtime, and only
   * when `backendFallback` names a build to try. A fallback that cannot be planned leaves the original
   * error, with the attempt in its diag.
   */
  private async backendFallbackPlan(
    error: unknown,
    plan: LoadPlan,
    opts: LoadOptions,
    planWith: (overrides: Partial<LlamacppConfigInput> | undefined) => Promise<LoadPlan>
  ): Promise<LoadPlan | undefined> {
    const hook = this.options.backendFallback
    if (!hook || opts.exePath || this.closing || isLoadCancelled(opts.signal)) return undefined
    const trigger = backendFallbackTrigger(error, plan.backend)
    if (!trigger) return undefined
    const next = await hook({ version: plan.version, backend: plan.backend }, trigger).catch(
      (hookError: unknown) => {
        this.options.log?.(
          'warn',
          `backend fallback for ${plan.provider}/${plan.modelId} failed: ${String(hookError)}`
        )
        return undefined
      }
    )
    if (!next) return undefined
    this.assertRunning()
    throwIfLoadCancelled(opts.signal)
    this.options.log?.(
      'warn',
      `${plan.version}/${plan.backend} cannot run ${plan.provider}/${plan.modelId} on this machine (${trigger}); retrying once on ${next.version}/${next.backend}`
    )
    const versionBackend = `${next.version}/${next.backend}`
    try {
      const fallback = await planWith({
        ...(opts.overrides as Partial<LlamacppConfigInput> | undefined),
        version_backend: versionBackend,
      })
      // What the settings asked for stays the configured backend in `backend:runtime-reported`.
      return {
        ...fallback,
        configuredVersionBackend: plan.configuredVersionBackend ?? plan.config.version_backend,
      }
    } catch (planError) {
      if (isLoadCancelled(opts.signal) || this.closing) throw planError
      this.options.log?.(
        'warn',
        `could not plan the fallback on ${versionBackend}: ${formatLoadError(planError)}`
      )
      throw withFallbackDiag(error, { from: plan.backend, to: next.backend, ok: false })
    }
  }

  /**
   * The spawn, and the two post-failure retries of `performLoad` (drop mmproj, drop MTP), once each.
   * A start that failed only because its port was taken before llama-server could bind it (the
   * probe in `randomFreePort` is racy by nature) goes again on a fresh port, as the embedding and
   * decision engines do; that does not use up a fallback. A port the caller chose is kept.
   */
  private async spawnWithRetries(initial: LoadPlan, opts: LoadOptions): Promise<SessionInfo> {
    let plan = initial
    const { modelId } = plan
    let portRetries = 0
    for (let attempt = 0; attempt < 3; attempt++) {
      this.assertRunning()
      throwIfLoadCancelled(opts.signal)
      try {
        return await this.spawnSession(plan, opts)
      } catch (error) {
        // A cancelled load is a user stop, never a reason to try again without the projector or MTP.
        if (this.closing || isLoadCancelled(opts.signal)) throw error
        if (
          opts.port === undefined &&
          portRetries < PORT_TAKEN_ATTEMPTS - 1 &&
          error instanceof AtomicCoreError &&
          exitedOnTakenPort(error.details)
        ) {
          portRetries++
          this.options.log?.(
            'warn',
            `the port of ${plan.provider}/${modelId} was taken while it started; retrying on another (${portRetries})`
          )
          plan = withPort(plan, await randomFreePort([...this.usedPorts(), plan.port]))
          attempt--
          continue
        }
        const retry = nextRetry(error, plan, this.options.transcriptionModelId)
        if (!retry) throw error
        if (retry.kind === 'text-only') {
          plan = retry.plan
          plan.warnings.push(
            `Vision support is unavailable for "${modelId}": the projector failed to load, retrying without it.`
          )
        } else {
          plan = retry.plan
          plan.warnings.push(`Retrying "${modelId}" without MTP: ${formatLoadError(error)}`)
        }
      }
    }
    throw new AtomicCoreError(
      'MODEL_LOAD_FAILED',
      `Could not load model "${modelId}" after fallback attempts.`
    )
  }

  /**
   * A decision model (a laya GGUF, a GGUF stamped with `decision.spec`, or a laya checkpoint folder)
   * runs only in the decision module: as a chat or embedding server it answers nothing useful, or
   * crashes. A speculative-decoding draft (a draft-only architecture, or a file with no tokenizer)
   * runs only beside its main model: started alone, the server listens and aborts on the first
   * request. Both are refused before the auto-unload, so asking for one never costs the user the
   * chat model. A model whose header cannot be read is left to the load plan, which says why.
   */
  private async assertStandaloneModel(modelId: string, opts: LoadOptions): Promise<void> {
    const { registry } = this.options
    const configured = opts.modelPath ?? (await registry.read(modelId).catch(() => undefined))?.model_path
    if (!configured) return
    const path = registry.resolvePaths({ model_path: configured } as never).modelPath
    const read =
      this.options.readGgufMetadata ?? (async (p: string) => (await readGgufMetadataFromFile(p)).metadata)
    const decision = () =>
      new AtomicCoreError(
        'DECISION_MODEL_NOT_CHAT',
        `"${modelId}" is a decision model and cannot be loaded for chat. Decision models run in the decision module (settings: decision.model_path).`,
        path
      )
    if (await isDecisionCheckpointDir(path)) throw decision()
    const metadata = await read(path).catch(() => undefined)
    if (isDecisionGguf(metadata)) throw decision()
    const refusal = standaloneGgufRefusal(metadata)
    if (refusal)
      throw new AtomicCoreError(
        'MODEL_INCOMPATIBLE',
        refusal.reason === 'draft-architecture'
          ? `"${modelId}" is a speculative-decoding draft (${refusal.architecture}), not a chat model: it runs only beside its main model and cannot be loaded on its own.`
          : `"${modelId}" has no tokenizer (tokenizer.ggml.model = ${refusal.tokenizer}), so it cannot be loaded on its own: a file like this is usually a speculative-decoding draft for a main model.`,
        path
      )
  }

  private async assertCompatible(modelId: string, opts: LoadOptions): Promise<void> {
    const { registry, checkCompatibility } = this.options
    if (!checkCompatibility) return
    const yml = opts.modelPath === undefined ? await registry.read(modelId).catch(() => undefined) : undefined
    const configured = opts.modelPath ?? yml?.model_path
    if (!configured) return
    const modelPath = registry.resolvePaths({ model_path: configured } as never).modelPath
    await checkCompatibility({
      modelId,
      modelPath,
      ...(yml?.model_sha256 ? { sha256: yml.model_sha256 } : {}),
    })
  }

  private enqueueLoad<T>(operation: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    const turn = this.loadTail
    const result = raceLoadCancel(turn, signal).then(operation)
    // The queue waits for the turn as well as the result: a load cancelled while queued settles
    // early, and the one behind it must still not start before the load ahead has finished.
    this.loadTail = Promise.all([
      turn,
      result.then(
        () => {},
        () => {}
      ),
    ]).then(() => {})
    return result
  }

  private planDeps(opts: LoadOptions): LoadPlanDeps {
    const { layout, registry } = this.options
    const joinData = (relative: string) => registry.resolvePaths({ model_path: relative } as never).modelPath
    return {
      joinData,
      readModelYml: (id) => registry.read(id),
      resolveLatestBackend: this.options.resolveLatestBackend ?? (async () => undefined),
      ensureBackendReady: async (backend, version) => {
        if (opts.exePath) return { backend, version, exePath: opts.exePath }
        if (this.options.ensureBackendReady) return this.options.ensureBackendReady(backend, version)
        throw new AtomicCoreError(
          'BINARY_NOT_FOUND',
          'No llama.cpp backend is available for this data folder.',
          `${version}/${backend} in ${layout.provider(this.provider).backendsDir}`
        )
      },
      cpuInfo: this.options.cpuInfo ?? (async () => undefined),
      ...(this.options.unifiedMemory ? { unifiedMemory: this.options.unifiedMemory } : {}),
      ...(this.options.systemMemory ? { systemMemory: this.options.systemMemory } : {}),
      listDevices: (exePath) => this.getDevices(exePath),
      exists: async (path) => {
        const { stat } = await import('node:fs/promises')
        return stat(path).then(
          () => true,
          () => false
        )
      },
      fileSize: async (path) => {
        const { stat } = await import('node:fs/promises')
        return stat(path).then(
          (s) => s.size,
          () => undefined
        )
      },
      readGgufMetadata:
        this.options.readGgufMetadata ?? (async (path) => (await readGgufMetadataFromFile(path)).metadata),
      randomPort: () => randomFreePort(this.usedPorts()),
      checkGemmaMtpSupport,
      ensureGemmaMtpDraft: this.options.ensureGemmaMtpDraft ?? draftDownloadUnavailable,
      checkDflashSupport,
      ensureDflashDraft: this.options.ensureDflashDraft ?? draftDownloadUnavailable,
      ...(this.options.selectedLoraPath ? { selectedLoraPath: this.options.selectedLoraPath } : {}),
      ...(this.options.selectedDsparkPath ? { selectedDsparkPath: this.options.selectedDsparkPath } : {}),
      backendSupportsDsparkSpec: (exePath, env) =>
        checkSpecTypeSupport(exePath, 'draft-dspark', env, dirname(exePath)),
      backendSupportsDflashSpec: (exePath, env, spec) =>
        checkSpecTypeSupport(exePath, spec, env, dirname(exePath)),
      signal: opts.signal,
      installedModelDir: async (id) => (await registry.get(id)).dir,
      verifyDflashDraft: (path, expected) => verifyDownloadedFile(expected, path, undefined, opts.signal),
      resolveLlama3TemplateOverride: (modelId, embedded) =>
        resolveLlama3TemplateOverride(modelId, embedded) ?? undefined,
      strictSystemGuardSignature: STRICT_SYSTEM_GUARD_SIGNATURE,
    }
  }

  /** Ports this runtime already handed out, so a second load never lands on the same one. */
  private usedPorts(): number[] {
    return [...this.sessions.values()].map((s) => s.info.port)
  }

  private async spawnSession(plan: LoadPlan, opts: LoadOptions): Promise<SessionInfo> {
    const args = plan.sparkArgs
      ? { argv: [...plan.sparkArgs, '--host', '127.0.0.1', '--port', String(plan.port)] }
      : planLlamaArgs(plan.config, {
          provider: plan.provider,
          isEmbedding: plan.isEmbedding,
          modelId: plan.modelId,
          modelPath: plan.modelPath,
          port: plan.port,
          mmprojPath: plan.mmprojPath ?? null,
          ...(plan.fitCtxCeiling !== undefined ? { fitCtxCeiling: plan.fitCtxCeiling } : {}),
          ...(plan.cacheRamMiB !== undefined ? { cacheRamMiB: plan.cacheRamMiB } : {}),
        })
    const exeDir = dirname(plan.exePath)
    const { env, cwd } = buildProcessEnv({
      platform: this.platform,
      baseEnv: this.options.baseEnv ?? process.env,
      exeDir,
      cuda: discoverCudaPaths(nodeCudaProbeEnv(this.platform, this.options.baseEnv ?? process.env)),
      userEnv: plan.env,
    })
    if (plan.sparkArgs) {
      for (const key of Object.keys(env)) if (/^(LLAMA_ARG_|GGML_CUDA_)/i.test(key)) delete env[key]
    }
    const devices = new RuntimeDeviceAccumulator()
    const spawn = this.options.spawn ?? spawnAndAwaitReady
    const apiKey = plan.apiKey
    throwIfLoadCancelled(opts.signal)
    const logStream = opts.logPath ? await openLogStream(opts.logPath) : undefined
    const reportOutput = backendOutputReporter(this.options.backendOutput, this.options.log)
    // What the process got to, for the diag line of a failure.
    const seen = { printed: false, stderrPrinted: false, weightsLoaded: false, ready: false }
    const failed = (error: unknown) =>
      error instanceof AtomicCoreError
        ? withLoadFailureDiag(
            error,
            attemptLoadDiag(error, {
              platform: this.platform,
              backend: plan.backend,
              version: plan.version,
              ...seen,
            }),
            `${plan.version}/${plan.backend}`
          )
        : error

    if (plan.sparkArgs) this.options.log?.('info', `RTX Spark backend ${plan.version}/${plan.backend}`)
    this.options.log?.(
      'info',
      `starting ${win32.basename(plan.exePath)} for ${plan.provider}/${plan.modelId}: ${redactArgs(args.argv).join(' ')}`
    )
    let proc: ManagedProcess
    try {
      ;({ process: proc } = await spawn(
        { exe: plan.exePath, args: args.argv, env, cwd },
        {
          timeoutMs: plan.timeoutSecs * 1000,
          signal: this.shutdownController.signal,
          ...(opts.signal ? { cancelSignal: opts.signal } : {}),
          readyMarkers: LLAMA_READY_MARKERS,
          healthCheck: () => this.healthy(plan.port, apiKey),
          onLine: (stream, line) => {
            seen.printed = true
            if (stream === 'stderr') seen.stderrPrinted = true
            if (isWeightsLoadedLine(line)) seen.weightsLoaded = true
            if (stream === 'stderr') devices.ingest(line)
            if (textMentionsCudaRuntime(line, this.platform)) devices.markCudaRuntimeMissing()
            logStream?.write(`[${stream}] ${line}\n`)
            if (opts.verbose)
              this.emit('core:log', {
                level: 'debug',
                msg: `[${plan.provider}/${plan.modelId}][${stream}] ${line}`,
              })
            reportOutput({ provider: plan.provider, model: plan.modelId, stream, line })
          },
          classifyExit: (exit, stderr, stdout) =>
            classifyProcessOutput(exit, stderr, stdout, this.platform, plan.provider),
          timeoutMessage: `Timeout: ${plan.timeoutSecs}s`,
        }
      ))
    } catch (error) {
      await closeLogStream(logStream)
      throw failed(error)
    }
    seen.ready = true

    const info: SessionInfo = {
      pid: proc.pid,
      port: plan.port,
      model_id: plan.modelId,
      model_path: plan.modelPath,
      is_embedding: plan.isEmbedding,
      api_key: apiKey,
      mmproj_path: plan.mmprojPath ?? null,
      runtime_device: devices.snapshot(),
    }
    const session: Session = {
      info,
      process: proc,
      plan,
      overrides: opts.overrides,
      devices,
      journalled: false,
      ...(logStream ? { logStream } : {}),
    }
    try {
      // A cancel that raced the ready signal still wins: no session is published for it.
      throwIfLoadCancelled(opts.signal)
      await this.journalSpawn(session)
      this.assertRunning()
      throwIfLoadCancelled(opts.signal)
      this.sessions.set(plan.modelId, session)
      this.watchExit(session)
    } catch (error) {
      await proc.terminate(isLoadCancelled(opts.signal) ? 0 : undefined).catch(() => {})
      if (session.journalled) await this.options.journal?.remove(hostPid(session.info)).catch(() => {})
      await closeLogStream(session.logStream)
      throw failed(error)
    }

    this.emit('session:started', { ...info, provider: plan.provider })
    this.reportRuntimeDevice(plan, devices.snapshot())
    return { ...info }
  }

  private async journalSpawn(session: Session): Promise<void> {
    const journal = this.options.journal
    if (!journal) return
    const record: ChildProcessRecord = {
      instance_id: this.options.instanceId,
      pid: hostPid(session.info),
      process_start_id: (await processStartId(hostPid(session.info))) ?? null,
      exe: session.plan.exePath,
      provider: session.plan.provider,
      model_id: session.plan.modelId,
      port: session.info.port,
      started_at: new Date().toISOString(),
    }
    await journal.add(record)
    session.journalled = true
  }

  private watchExit(session: Session): void {
    void session.process.exited.then(async (exit: ExitInfo) => {
      const current = this.sessions.get(session.plan.modelId)
      if (current !== session) return // already replaced or unloaded
      this.sessions.delete(session.plan.modelId)
      if (session.journalled) await this.options.journal?.remove(hostPid(session.info)).catch(() => {})
      await closeLogStream(session.logStream)
      const { stderr, stdout } = session.process.output()
      const error = classifyProcessOutput(exit, stderr, stdout, this.platform, session.plan.provider)
      this.emit('session:died', {
        provider: session.plan.provider,
        pid: hostPid(session.info),
        model_id: session.plan.modelId,
        exit_code: exit.code,
        signal: exit.signal === null ? null : String(exit.signal),
        message: error.message,
      })
    })
  }

  private reportRuntimeDevice(plan: LoadPlan, runtimeDevice: RuntimeDeviceInfo): void {
    const configured = `${plan.version}/${plan.backend}`
    // After a backend fallback the settings still name the build that could not run: report that one.
    const configuredVersionBackend = plan.configuredVersionBackend ?? plan.config.version_backend
    const mismatch = classifyBackendMismatch({
      configuredBackend: configuredVersionBackend.split('/')[1] ?? '',
      effectiveBackend: plan.backend,
      runtimeDevice,
      requestedGpuLayers: plan.config.n_gpu_layers,
      categoryOf: (backend) => backend,
    })
    this.emit('backend:runtime-reported', {
      provider: plan.provider,
      modelId: plan.modelId,
      configuredVersionBackend,
      effectiveVersionBackend: configured,
      runtimeDevice,
      mismatch: mismatch.kind !== 'ok',
    })
  }

  private async healthy(port: number, apiKey: string): Promise<boolean> {
    const res = await this.fetchImpl(`http://127.0.0.1:${port}/health`, {
      headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {},
    }).catch(() => undefined)
    return res !== undefined && res.ok
  }

  /** Stop one session. Unloading something that is not loaded is not an error. */
  async unload(modelId: string): Promise<UnloadResult> {
    this.assertRunning()
    return this.unloadSession(modelId)
  }

  /**
   * The context window a loaded session was asked for. Under fit that is not the one it runs with:
   * no `--ctx-size` is sent (only the load plan's ceiling on a small unified-memory Mac) and llama.cpp
   * picks the window, which only the server's `/props` knows.
   */
  getCtxSize(modelId: string): number | undefined {
    const configured = this.sessions.get(modelId)?.plan.config.ctx_size
    return typeof configured === 'number' && configured > 0 ? configured : undefined
  }

  /**
   * Reload a model with the next context size up the ladder, because a request did not fit.
   *
   * Ported from the app's `auto_increase_ctx` handler, including the two cases where it declines:
   *
   * - `fit`: with fit on, llama.cpp sizes the window itself at load and `--ctx-size` is not even
   *   emitted, so a reload would change nothing and cost the user a model load.
   * - `at_max`: the ladder has reached what the model was trained for, or the window is already the
   *   largest the load's context plan says this device holds. Reloading at the same size would loop —
   *   the next request would overflow again and ask again.
   *
   * With a context plan the window grows once, straight to the plan's maximum, instead of a ladder
   * step: every step is a model load, and a step short of the request only overflows again.
   *
   * The unload is allowed to fail: a session that is already gone is still a reload candidate, and
   * refusing to reload because the corpse would not die is worse than reloading.
   */
  async autoIncreaseCtx(modelId: string, reason = 'ctx-overflow'): Promise<CtxIncreaseResult> {
    this.assertRunning()
    const session = this.sessions.get(modelId)
    if (!session) return { ok: false, reason: 'not-loaded' }
    if (session.plan.sparkArgs)
      return {
        ok: false,
        reason: 'at_max',
        current_ctx_len: session.plan.config.ctx_size,
        max_ctx_len: session.plan.config.ctx_size,
      }
    if (session.plan.config.fit === true) return { ok: false, reason: 'fit' }

    const currentCtxLen = this.getCtxSize(modelId) ?? DEFAULT_CTX_LEN
    const deviceMax = session.plan.contextPlan?.maxCtx
    const maxCtxLen = deviceMax ?? session.plan.maxCtxTrain
    const newCtxLen = deviceMax ?? computeNextCtxLen(currentCtxLen, maxCtxLen)
    if (newCtxLen <= currentCtxLen)
      return {
        ok: false,
        reason: 'at_max',
        current_ctx_len: currentCtxLen,
        ...(maxCtxLen !== undefined ? { max_ctx_len: maxCtxLen } : {}),
      }

    const unloaded = await this.unloadSession(modelId)
    if (!unloaded.success)
      this.emit('core:log', {
        level: 'warn',
        msg: `auto_increase_ctx: unload of ${modelId} failed, reloading anyway: ${unloaded.error}`,
      })

    // `bypassAutoUnload`: this is a reload of the model the user is talking to, not a new model
    // taking its place, so it must not evict anything else.
    const info = await this.load(modelId, {
      overrides: { ...session.overrides, ctx_size: newCtxLen },
      bypassAutoUnload: true,
    })
    // Informational only: the reload emitted `session:started` with the new port and pid, so a
    // mirror that is following events already knows where the model moved to. This says why.
    this.emit('session:ctx-increased', {
      provider: this.provider,
      modelId,
      oldCtx: currentCtxLen,
      newCtx: newCtxLen,
      reason,
    })
    return { ok: true, new_ctx_len: newCtxLen, session: info }
  }

  /**
   * Reload a model at the context it already has, because its engine is unusable: a fatal compute
   * failure (a Metal OOM during prompt processing) leaves the ggml backend in an error state that
   * only a new process clears. The window is deliberately not grown — more context would only make
   * an out-of-memory failure more likely. As with `autoIncreaseCtx`, a failed unload does not stop
   * the reload.
   */
  async recreateSession(modelId: string, rollback?: () => Promise<void>): Promise<RecreateResult> {
    this.assertRunning()
    if (rollback) await this.loading.get(modelId)
    const session = this.sessions.get(modelId)
    if (!session) return { ok: false, reason: 'not-loaded' }
    if (rollback) {
      const response = await this.fetchImpl(`http://127.0.0.1:${session.plan.port}/slots`, {
        headers: { Authorization: 'Bearer ' + session.plan.apiKey },
        signal: AbortSignal.timeout(3000),
      })
      if (response.ok) {
        const slots = (await response.json()) as Array<{ is_processing?: boolean }>
        if (Array.isArray(slots) && slots.some((slot) => slot.is_processing))
          throw new AtomicCoreError(
            'JOB_BUSY',
            'Wait for the current response before changing model attachments.'
          )
      }
    }
    const ctxLen = this.getCtxSize(modelId)
    const unloaded = await this.unloadSession(modelId)
    if (!unloaded.success)
      this.emit('core:log', {
        level: 'warn',
        msg: `compute_error_recovery: unload of ${modelId} failed, reloading anyway: ${unloaded.error}`,
      })
    // The model's own settings (its `fit_ctx` under fit, its layers) survive the restart.
    const overrides = { ...session.overrides, ...(ctxLen !== undefined ? { ctx_size: ctxLen } : {}) }
    const reload = () =>
      this.load(modelId, {
        ...(Object.keys(overrides).length > 0 ? { overrides } : {}),
        bypassAutoUnload: true,
      })
    try {
      return { ok: true, session: await reload() }
    } catch (error) {
      if (rollback) {
        await rollback()
        await reload()
      }
      throw error
    }
  }

  private unloadSession(modelId: string): Promise<UnloadResult> {
    // A stop already in flight is joined: its answer comes only once the process has exited.
    const inFlight = this.stopping.get(modelId)
    if (inFlight) return inFlight.done
    const session = this.sessions.get(modelId)
    if (!session) return Promise.resolve({ success: true })
    this.sessions.delete(modelId)
    const done = this.terminateSession(modelId, session)
    const entry = { session, done }
    this.stopping.set(modelId, entry)
    // `.catch`: `done` goes back to the caller, who handles its rejection; this derived promise would
    // otherwise be a second, unhandled one (final review M-8).
    void done
      .finally(() => {
        if (this.stopping.get(modelId) === entry) this.stopping.delete(modelId)
      })
      .catch(() => {})
    return done
  }

  private async terminateSession(modelId: string, session: Session): Promise<UnloadResult> {
    try {
      await session.process.terminate()
      if (session.journalled) await this.options.journal?.remove(hostPid(session.info)).catch(() => {})
      await closeLogStream(session.logStream)
      this.emit('session:unloaded', {
        provider: session.plan.provider,
        model_id: modelId,
        pid: hostPid(session.info),
      })
      return { success: true }
    } catch (e) {
      if (session.process.child.exitCode === null && session.process.child.signalCode === null)
        this.sessions.set(modelId, session)
      else if (session.journalled) await this.options.journal?.remove(hostPid(session.info)).catch(() => {})
      return { success: false, error: (e as Error).message }
    }
  }

  async unloadAll(): Promise<void> {
    this.assertRunning()
    await Promise.all([...this.sessions.keys()].map((id) => this.unloadSession(id)))
  }

  /** `llama-server --list-devices` against an installed backend. */
  async getDevices(exePath: string): Promise<DeviceInfo[]> {
    this.assertRunning()
    let pending = this.deviceProbes.get(exePath)
    if (!pending) {
      pending = this.probeDevices(exePath).finally(() => this.deviceProbes.delete(exePath))
      this.deviceProbes.set(exePath, pending)
    }
    return (await pending).map((device) => ({ ...device }))
  }

  private async probeDevices(exePath: string): Promise<DeviceInfo[]> {
    const spawnOne = this.options.probeDevicesWith ?? spawnManaged
    const { env, cwd } = buildProcessEnv({
      platform: this.platform,
      baseEnv: this.options.baseEnv ?? process.env,
      exeDir: dirname(exePath),
      cuda: discoverCudaPaths(nodeCudaProbeEnv(this.platform, this.options.baseEnv ?? process.env)),
      userEnv: {},
    })
    let proc: ManagedProcess
    try {
      proc = spawnOne({ exe: exePath, args: ['--list-devices'], env, cwd })
    } catch (error) {
      // spawnManaged wraps runtimes that throw before they can emit a child-process error.
      if (!(error instanceof AtomicCoreError) || error.code !== 'IO_ERROR') throw error
      throw deviceProbeSpawnFailure(error, error.details)
    }
    const pipes = [proc.child.stdout, proc.child.stderr].filter((pipe) => pipe != null)
    // Process exit can arrive before stdout and stderr finish delivering the device list.
    const completed = proc.exited.then(async (exit) => {
      if (!proc.spawnFailure())
        await Promise.allSettled(pipes.map((pipe) => finished(pipe, { writable: false, cleanup: true })))
      return exit
    })
    let timer: ReturnType<typeof setTimeout> | undefined
    const timeout = new Promise<'timeout'>((resolve) => {
      timer = setTimeout(() => resolve('timeout'), DEVICE_PROBE_TIMEOUT_MS).unref()
    })
    const outcome = await Promise.race([completed, timeout]).finally(() => clearTimeout(timer))
    if (outcome === 'timeout') {
      try {
        await proc.terminate(500)
      } finally {
        for (const pipe of pipes) pipe.destroy()
      }
      throw new AtomicCoreError(
        'DEVICE_LIST_PARSE_FAILED',
        'Timed out while listing llama.cpp devices.',
        `${exePath} --list-devices`,
        {
          diagnostic: {
            component: 'runtime',
            operation: 'request',
            stage: 'execute',
            category: 'operational',
            reason: 'timeout',
            operationDetail: 'device_probe_timeout',
          },
        }
      )
    }
    const failure = proc.spawnFailure()
    if (failure) throw deviceProbeSpawnFailure(failure)
    const { stdout, stderr } = proc.output()
    try {
      return parseDeviceOutput(`${stdout}\n${stderr}`)
    } catch (error) {
      if (!(error instanceof AtomicCoreError) || error.code !== 'DEVICE_LIST_PARSE_FAILED') throw error
      const failed = outcome.code !== 0 || outcome.signal !== null
      throw new AtomicCoreError(error.code, error.message, error.details, {
        cause: error,
        diagnostic: {
          component: 'runtime',
          operation: 'request',
          stage: 'execute',
          category: failed ? 'operational' : 'unknown',
          reason: failed ? 'process_exit' : 'unknown',
          operationDetail: failed ? 'device_probe_nonzero_exit' : 'device_probe_missing_header',
          exitCode: outcome.code,
          signal: outcome.signal,
        },
      })
    }
  }

  async shutdown(): Promise<void> {
    if (this.shutdownPromise) return this.shutdownPromise
    this.closing = true
    this.shutdownController.abort()
    this.shutdownPromise = (async () => {
      await this.loadTail
      const results = await Promise.all([...this.sessions.keys()].map((id) => this.unloadSession(id)))
      const failure = results.find((result) => !result.success)
      if (failure) {
        throw new AtomicCoreError(
          'LLAMA_CPP_PROCESS_ERROR',
          'Could not stop every llama.cpp session during shutdown.',
          failure.error
        )
      }
    })()
    return this.shutdownPromise
  }

  async dispose(): Promise<void> {
    await this.shutdown()
  }

  private assertRunning(): void {
    if (this.closing) {
      throw new AtomicCoreError('CORE_NOT_RUNNING', 'The llama.cpp runtime is stopping or has stopped.')
    }
  }
}

function draftDownloadUnavailable(): Promise<void> {
  return Promise.reject(
    new AtomicCoreError(
      'INTERNAL_ERROR',
      'Downloading speculative draft models is not wired into this core yet.',
      'pass ensureGemmaMtpDraft / ensureDflashDraft to LlamacppRuntime'
    )
  )
}
