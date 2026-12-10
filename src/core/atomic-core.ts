/**
 * `AtomicCore` — the owner process assembled from its parts (PLAN.md §3.3, §3.4, §3.6).
 *
 * Creating one *is* taking ownership of a data folder: it acquires the instance lock, mints the
 * control token, cleans up backend processes the previous owner left behind, starts the control
 * listener and only then publishes its endpoint. A client that sees `state: "ready"` in the lock can
 * dial the port and expect an answer.
 *
 * The public `/v1` listener is deliberately not started here — it is a separate, optional listener
 * whose stop must never take control down with it.
 */

import { AtomicCoreError, CONTROL_PROTOCOL_VERSION } from '../contracts/index.js'
import type { ReadyLine } from '../contracts/index.js'
import type {
  CompactRequest,
  CompactResult,
  ContextMeasureRequest,
  ContextMeasureResult,
  ContextPlan,
  LlamacppProviderId,
  LocalApiServerState,
  LocalProviderId,
  ManagedProviderId,
  RemoteAccessStatus,
  SessionInfo,
  UnloadResult,
} from '../contracts/index.js'
import type { DataLayout } from '../config/index.js'
import type { DecisionService } from '../decision/index.js'
import type { EmbeddingService } from '../embedding/index.js'
import type { DiffusionService } from '../diffusion/index.js'
import type { AudioService } from '../audio/index.js'
import type { CoreEmitter } from '../events/index.js'
import type { FlmMaintenance } from '../runtime/fastflowlm/index.js'
import type { PreparationCoordinator } from '../runtime/fastflowlm/environment/index.js'
import type { ManagedRuntimes } from '../runtime/environment/index.js'
import { assertNotLoadedByLegacy } from '../lock/index.js'
import type { InstanceLock } from '../lock/index.js'
import type { FastFlowLmRegistry, ModelRegistry } from '../models/index.js'
import { RemoteAccessManager } from '../remote-access/index.js'
import type { RemoteAccessManagerDeps } from '../remote-access/index.js'
import { LlamacppRuntime } from '../runtime/llamacpp/index.js'
import { MlxRuntime } from '../runtime/mlx/index.js'
import { managedExternalRoutePolicy } from './managed-engines.js'
import type { ManagedModelRegistry } from '../runtime/managed-models/index.js'
import type { CtxIncreaseResult, ExternalSessions, LocalRuntime, RecreateResult } from '../runtime/index.js'
import type { SettingsStore } from '../settings/index.js'
import { captureReport, failureObserver, loadFailureReport } from '../telemetry/index.js'
import type { ErrorSink, TelemetryControl } from '../telemetry/index.js'
import type { ApiKeyStore, ChatGptAuth } from '../credentials/index.js'
import type { ChatGptBackend, CloudRegistry } from '../cloud/index.js'
import { DynamicTrustedHosts, SessionWindows, sessionWindow } from '../server/index.js'
import type { ClientRegistry, ControlServer, SessionSummary } from '../server/index.js'
import {
  HistoryCompactor,
  SessionPlans,
  compactFailureError,
  contextMeasureResult,
} from '../server/compaction/index.js'
import type { CompactionTarget } from '../server/compaction/index.js'
import type { LocalProvider } from '../router/index.js'
import { CORE_VERSION } from '../version.js'
import { createAtomicCore } from './create.js'
import { PublicServerLifecycle } from './public-server.js'
import type { PublicServerStartOptions } from './public-server.js'
import { LocalSessions, sessionsOf, unknownProvider } from './sessions.js'
import { LOCAL_PROVIDER } from './types.js'
import type { AtomicCoreOptions, CoreLoadOptions, CoreLogger } from './types.js'

/** Everything `create()` wires before the facade exists; see `create.ts`. */
export interface AtomicCoreParts {
  /** `AtomicCoreOptions.publicApiKeys`, handed to every public listener. */
  publicApiKeys?: () => readonly string[] | undefined
  layout: DataLayout
  events: CoreEmitter
  settings: SettingsStore
  clients: ClientRegistry
  lock: InstanceLock
  runtimes: Map<LocalProviderId, LocalRuntime>
  splashGuardLoad?: (provider: LocalProviderId, modelId: string) => Promise<() => void>
  /**
   * The llama.cpp/MLX registries share one `ModelRegistry` class (GGUF `model.yml`); `tensorrt-llm`
   * (task 2.16w round 1, finding 2) has its own, a different `model.yml` schema entirely, so this
   * map holds either. `AtomicCore.registry`'s overloads narrow the return type back per provider.
   */
  registries: Map<LocalProviderId, ModelRegistry | ManagedModelRegistry | FastFlowLmRegistry>
  control: ControlServer
  log: CoreLogger
  controlToken: string
  apiKeys: ApiKeyStore
  cloud: CloudRegistry
  chatgpt: ChatGptAuth
  chatgptBackend: ChatGptBackend
  externalSessions: ExternalSessions
  /** Set for an app owner: the timer that shuts the core down once the app's registration lapses. */
  appLeaseTimer: NodeJS.Timeout | undefined
  /** How the remote-access tunnel is started, proven and journalled; the facade supplies the rest. */
  remoteAccess: Pick<RemoteAccessManagerDeps, 'spawner' | 'prober' | 'timings' | 'journal'>
  /** Image generation (stage 7): its own module, not a runtime. */
  diffusion: DiffusionService
  /** Audio generation on audio.cpp: its own module, like image generation. */
  audio: AudioService
  /** The managed container runtime: its durable operations, and what a snapshot shows of them. */
  fastFlowLmMaintenance: FlmMaintenance
  fastFlowLmOperations: PreparationCoordinator
  managed: ManagedRuntimes
  /**
   * The public server's trusted hosts, kept in this one array while it runs: every managed session
   * gateway gates `Host` on the same reference (task 2.11/2.14).
   */
  managedTrustedHosts: string[]
  /** The decision model: its own module and process, outside the sessions registry. */
  decision: DecisionService
  /** The embedding model the public `/v1/embeddings` serves by name: its own module and process too. */
  embedding: EmbeddingService
  /** Where a failed load and the public server's failures are reported; absent, nothing is. */
  errors?: ErrorSink | undefined
  /** The same reporter, for a host that changes consent, user or tags at run time. */
  telemetry?: TelemetryControl | undefined
  /**
   * The window plan of a model (`ModelCapabilities.contextPlan`), for the engines that grow by reload:
   * what a measure reports as the device maximum, and what decides grow-or-compact on `:1337`.
   */
  contextPlan?: (provider: LocalProviderId, modelId: string) => Promise<ContextPlan | undefined>
}

export class AtomicCore {
  readonly version = CORE_VERSION
  private lifecycle: 'running' | 'stopping' | 'stopped' = 'running'
  private shutdownPromise: Promise<void> | undefined
  /** Whether the app's API screen is watching; previews are collected only then. */
  inspecting = false
  /**
   * The provider the app selected to serve each model id on the public server, read per request;
   * kept across server restarts, not across core restarts (the app hands it over again).
   */
  servedSelection: ReadonlyMap<string, string> = new Map()
  /**
   * Extra keys the public listener accepts next to its own `api_key` (`setClientKeys`), read per
   * request. Private and in memory only: never in a snapshot, the server state or telemetry.
   */
  private clientKeys: readonly string[] = []
  private resolveStopped: (() => void) | undefined
  /** Resolves once this core has stopped, however that was triggered (API, signal, or in-process). */
  readonly stopped: Promise<void> = new Promise<void>((resolve) => {
    this.resolveStopped = resolve
  })

  readonly layout: DataLayout
  readonly events: CoreEmitter
  readonly settings: SettingsStore
  readonly clients: ClientRegistry
  readonly control: ControlServer
  readonly controlToken: string
  /** Cloud provider API keys (`credentials.json`). */
  readonly apiKeys: ApiKeyStore
  readonly cloud: CloudRegistry
  /** The ChatGPT subscription session (`atomic-chatgpt-auth.json`). */
  readonly chatgpt: ChatGptAuth
  /** Engines the desktop app still owns, registered for routing only (stage 4d). */
  readonly externalSessions: ExternalSessions
  private readonly lock: InstanceLock
  private readonly runtimes: Map<LocalProviderId, LocalRuntime>
  private readonly registries: Map<LocalProviderId, ModelRegistry | ManagedModelRegistry | FastFlowLmRegistry>
  private readonly log: CoreLogger
  private readonly appLeaseTimer: NodeJS.Timeout | undefined
  private readonly errors: ErrorSink | undefined
  /**
   * This core's error reporting, for an embedding program: `state()` says whether it reports and
   * why, `update({ enabled, user_id, tags })` is what `PUT /atomic/v1/telemetry` does. Undefined
   * when the host turned reporting off with `telemetry: false`.
   */
  readonly telemetry: TelemetryControl | undefined
  /** Model claims and per-model load/unload transitions. */
  private readonly localSessions: LocalSessions
  /** The public `/v1` listener and its serialized start/stop. */
  private readonly publicServer: PublicServerLifecycle
  /** What the public listener trusts beyond its configuration: the tunnel name, the socket's address. */
  private readonly trustedHosts = new DynamicTrustedHosts()
  /** The window each loaded session serves, for `/v1/models` and the request log. */
  private readonly sessionWindows = new SessionWindows()
  /**
   * History compaction's summary cache and prompt calibration, shared by the control API's
   * `compact` and the public server, so one chat is summarized once whichever way it comes.
   */
  private readonly compactor = new HistoryCompactor()
  /** Each loaded session's device maximum (`ContextPlan.maxCtx`), for the engines that grow by reload. */
  private readonly plans: SessionPlans
  /** The Cloudflare quick tunnel in front of the public listener. */
  private readonly remoteAccess: RemoteAccessManager
  /** Image generation on stable-diffusion.cpp: the resident `sd-server`, its jobs and the gallery. */
  readonly diffusion: DiffusionService
  /** Audio generation on audio.cpp: the resident `audiocpp_server`, its jobs and the gallery. */
  readonly audio: AudioService
  /** The managed container runtime: its durable operations, and what a snapshot shows of them. */
  readonly fastFlowLmMaintenance: FlmMaintenance
  readonly fastFlowLmOperations: PreparationCoordinator
  readonly managed: ManagedRuntimes
  /**
   * The decision model (`llama-server --decision`): `scoreCandidates` and `decide` for the router,
   * fail-open; it survives model switches and the chat auto-unload.
   */
  readonly decision: DecisionService
  /** The embedding model (`llama-server --embedding`) the public `/v1/embeddings` serves by name. */
  readonly embedding: EmbeddingService

  private constructor(parts: AtomicCoreParts) {
    this.layout = parts.layout
    this.events = parts.events
    this.settings = parts.settings
    this.clients = parts.clients
    this.control = parts.control
    this.controlToken = parts.controlToken
    this.apiKeys = parts.apiKeys
    this.cloud = parts.cloud
    this.chatgpt = parts.chatgpt
    this.externalSessions = parts.externalSessions
    this.lock = parts.lock
    this.runtimes = parts.runtimes
    this.registries = parts.registries
    this.log = parts.log
    this.appLeaseTimer = parts.appLeaseTimer
    this.diffusion = parts.diffusion
    this.audio = parts.audio
    this.fastFlowLmMaintenance = parts.fastFlowLmMaintenance
    this.fastFlowLmOperations = parts.fastFlowLmOperations
    this.managed = parts.managed
    this.decision = parts.decision
    this.embedding = parts.embedding
    this.errors = parts.errors
    this.telemetry = parts.telemetry
    this.plans = new SessionPlans(parts.contextPlan)
    this.localSessions = new LocalSessions({
      layout: parts.layout,
      instanceId: parts.lock.instanceId,
      runtimes: parts.runtimes,
      externalSessions: parts.externalSessions,
      runtime: (provider) => this.runtime(provider),
      ...(parts.splashGuardLoad ? { guardLoad: parts.splashGuardLoad } : {}),
      assertRunning: () => this.assertRunning(),
      increaseCtx: (provider, modelId, reason) => this.increaseCtx(provider, modelId, reason),
      recreateSession: (provider, modelId) => this.recreateSession(provider, modelId),
      // A `tensorrt-llm` session another process registered still only serves the declared routes.
      externalPolicy: managedExternalRoutePolicy,
      // MLX cannot report its window: the runtime knows the `--max-kv-size` it started with.
      knownWindow: (provider, modelId) => {
        const runtime = this.runtimes.get(provider)
        return runtime instanceof MlxRuntime ? runtime.getCtxSize(modelId) : undefined
      },
    })
    this.remoteAccess = new RemoteAccessManager({
      onFailure: failureObserver(parts.errors),
      ...parts.remoteAccess,
      server: () => this.publicServer.endpoint(),
      hosts: this.trustedHosts,
      emit: (status) => this.events.emit('remote-access:status', status),
      log: parts.log,
    })
    this.publicServer = new PublicServerLifecycle({
      layout: parts.layout,
      events: parts.events,
      log: parts.log,
      assertRunning: () => this.assertRunning(),
      remoteAccess: this.remoteAccess,
      liveTrustedHosts: parts.managedTrustedHosts,
      serverDeps: () => ({
        ...(parts.publicApiKeys ? { apiKeys: parts.publicApiKeys } : {}),
        clientKeys: () => this.clientKeys,
        findLocal: (provider, modelId) => this.localSessions.localTarget(provider, modelId),
        listLocal: () => this.localSessions.listLocalTargets(),
        contextWindow: (target) => this.sessionWindows.of(target),
        providers: () => this.cloud.routing(),
        selection: () => this.servedSelection,
        chatgpt: parts.chatgptBackend,
        increaseCtx: (provider, modelId, trigger) =>
          this.localSessions.serverCtxRequest(provider, modelId, trigger),
        emit: (name, payload) => this.events.emit(name, payload),
        inspecting: () => this.inspecting,
        dynamicTrustedHosts: (localAddress) => this.trustedHosts.groupFor(localAddress),
        images: this.diffusion.imagesBackend(),
        videos: this.diffusion.videosBackend(),
        speech: this.audio.speechBackend(),
        decision: this.decision.publicBackend(),
        embedding: this.embedding.publicBackend(),
        errors: parts.errors,
        compaction: { compactor: this.compactor, maxWindow: (target) => this.plans.maxWindow(target) },
      }),
    })
  }

  get instanceId(): string {
    return this.lock.instanceId
  }

  /** Take ownership of a data folder and start the control listener. */
  static create(options: AtomicCoreOptions = {}): Promise<AtomicCore> {
    return createAtomicCore(options, (parts) => new AtomicCore(parts))
  }

  readyLine(): ReadyLine {
    return {
      event: 'core:ready',
      pid: process.pid,
      instance_id: this.instanceId,
      protocol: CONTROL_PROTOCOL_VERSION,
      version: CORE_VERSION,
      control_host: this.control.host,
      control_port: this.control.port,
    }
  }

  /**
   * The per-provider model listing (task 2.16w round 1, finding 2): `ModelRegistry` for every
   * llama.cpp/MLX provider, `ManagedModelRegistry` for a managed one (`MANAGED_PROVIDER_IDS`) — the
   * same scan of the managed model store for every one of them, fresh on every `list()`, so a model
   * the app finishes downloading appears with no restart, the same guarantee the llama.cpp registry
   * already gives. `unknownProvider` when this core does not offer the provider at all (a managed one
   * off Linux and Windows, for instance).
   */
  registry(provider: 'fastflowlm'): FastFlowLmRegistry
  registry(provider?: Exclude<LocalProviderId, ManagedProviderId | 'fastflowlm'>): ModelRegistry
  registry(provider: ManagedProviderId): ManagedModelRegistry
  registry(provider: LocalProviderId): ModelRegistry | ManagedModelRegistry | FastFlowLmRegistry
  registry(
    provider: LocalProviderId = LOCAL_PROVIDER
  ): ModelRegistry | ManagedModelRegistry | FastFlowLmRegistry {
    const registry = this.registries.get(provider)
    if (!registry) throw unknownProvider(provider, this.registries.keys())
    return registry
  }

  runtime(provider: LocalProviderId = LOCAL_PROVIDER): LocalRuntime {
    const runtime = this.runtimes.get(provider)
    if (!runtime) throw unknownProvider(provider, this.runtimes.keys())
    return runtime
  }

  /** A llama.cpp runtime, for what only llama.cpp has (devices, runtime device info, context size). */
  llamacpp(provider: LlamacppProviderId = 'llamacpp-upstream'): LlamacppRuntime {
    const runtime = this.runtime(provider)
    if (!(runtime instanceof LlamacppRuntime)) throw unknownProvider(provider, this.runtimes.keys())
    return runtime
  }

  sessions(): SessionSummary[] {
    return sessionsOf(this.runtimes)
  }

  async load(
    provider: LocalProviderId,
    modelId: string,
    options: CoreLoadOptions = {}
  ): Promise<SessionInfo> {
    return (await this.acquire(provider, modelId, options)).session
  }

  /** Load or attach without making an attaching client accidentally own the shared session. */
  async acquire(
    provider: LocalProviderId,
    modelId: string,
    options: CoreLoadOptions = {}
  ): Promise<{ session: SessionInfo; created: boolean }> {
    this.assertRunning()
    return this.reportingLoad(provider, modelId, options, () =>
      this.localSessions.acquire(provider, modelId, options)
    )
  }

  /**
   * Reload a model with a larger context because a request did not fit. Guarded like `load`: the
   * desktop app may still own this model, and reloading it here would take it from under the app.
   */
  async increaseCtx(provider: LocalProviderId, modelId: string, reason?: string): Promise<CtxIncreaseResult> {
    this.assertRunning()
    await assertNotLoadedByLegacy(this.layout, modelId)
    return this.reportingLoad(provider, modelId, {}, () =>
      this.runtime(provider).autoIncreaseCtx(modelId, reason)
    )
  }

  /** Restart a poisoned engine at its current context; guarded like `load`. */
  async recreateSession(provider: LocalProviderId, modelId: string): Promise<RecreateResult> {
    this.assertRunning()
    await assertNotLoadedByLegacy(this.layout, modelId)
    return this.reportingLoad(provider, modelId, {}, () => this.runtime(provider).recreateSession(modelId))
  }

  /**
   * What a chat request takes in a loaded session, against the window the session serves
   * (`POST /models/:provider/*modelId/context/measure`): counted by the engine where it can, else
   * estimated and calibrated by what the session reported before.
   */
  async measureContext(
    provider: LocalProviderId,
    modelId: string,
    request: ContextMeasureRequest
  ): Promise<ContextMeasureResult> {
    this.assertRunning()
    const { target, window } = await this.contextSession(provider, modelId)
    const count = await this.compactor.count(target, request)
    return contextMeasureResult(provider, count, window, await this.plans.maxWindow(target))
  }

  /**
   * Summarize the oldest turns of a chat that no longer fits its session's window, by the model
   * loaded there (`POST /models/:provider/*modelId/compact`); apply the answer with `applyCompaction`.
   * Emits `session:history-compacted` with `source: 'control'`.
   */
  async compactHistory(
    provider: LocalProviderId,
    modelId: string,
    request: CompactRequest
  ): Promise<CompactResult> {
    this.assertRunning()
    const { target, window } = await this.contextSession(provider, modelId)
    if (window === undefined) {
      throw new AtomicCoreError(
        'INVALID_ARGUMENT',
        `${provider} does not report the context window of ${modelId}, so its history cannot be compacted.`,
        `${provider}/${modelId}`
      )
    }
    const outcome = await this.compactor.compact(target, request, window)
    if (!outcome.ok) throw compactFailureError(outcome, provider, modelId)
    const { result } = outcome
    this.events.emit('session:history-compacted', {
      provider,
      modelId: target.modelId,
      summarizedMessages: result.summarizedCount,
      tokensBefore: result.tokensBefore,
      tokensAfter: result.tokensAfter,
      cached: result.cached,
      source: 'control',
    })
    return result
  }

  /**
   * The loaded chat session a context request is about, and the window it serves. Apple Foundation
   * Models is not routed by the public server; its runtime's own session answers, with no window (its
   * server declares none). `MODEL_NOT_LOADED` when nothing serves the model.
   */
  private async contextSession(
    provider: LocalProviderId,
    modelId: string
  ): Promise<{ target: CompactionTarget; window: number | undefined }> {
    if (provider === 'foundation-models') {
      const session = this.runtime(provider).findSession(modelId)
      if (!session) throw notLoaded(provider, modelId)
      return {
        target: { provider, modelId: session.model_id, port: session.port, apiKey: session.api_key },
        window: undefined,
      }
    }
    const target = this.localSessions.localTarget(provider as LocalProvider, modelId)
    if (!target) {
      if (!this.runtimes.has(provider)) throw unknownProvider(provider, this.runtimes.keys())
      throw notLoaded(provider, modelId)
    }
    if (target.isEmbedding) {
      throw new AtomicCoreError(
        'INVALID_ARGUMENT',
        `${modelId} is an embedding session, not a chat.`,
        provider
      )
    }
    const window = await sessionWindow({ contextWindow: (t) => this.sessionWindows.of(t) }, target)
    return { target, window }
  }

  /**
   * Cancel a load that has not answered yet. `false` when nothing is pending for the model — it has
   * already loaded (unload it instead) or the load has not arrived.
   */
  cancelLoad(provider: LocalProviderId, modelId: string): boolean {
    this.assertRunning()
    return this.localSessions.cancelLoad(provider, modelId)
  }

  async unload(provider: LocalProviderId, modelId: string): Promise<UnloadResult> {
    this.assertRunning()
    return this.localSessions.unload(provider, modelId)
  }

  publicState(): LocalApiServerState {
    return this.publicServer.state()
  }

  /** Start the public listener; an identical start is idempotent, an incompatible one is a conflict. */
  async startPublicServer(options: PublicServerStartOptions = {}): Promise<LocalApiServerState> {
    this.assertRunning()
    return this.publicServer.start(options)
  }

  async stopPublicServer(): Promise<LocalApiServerState> {
    this.assertRunning()
    return this.publicServer.stop()
  }

  /**
   * Replace the extra keys the public listener accepts next to its own `api_key`, effective on the
   * next request and kept across listener restarts, not across core restarts. They apply only while
   * the listener has a key and the host keeps no keyring (`AtomicCoreOptions.publicApiKeys`).
   */
  setClientKeys(keys: readonly string[]): void {
    this.clientKeys = Object.freeze([...keys])
  }

  remoteAccessStatus(): RemoteAccessStatus {
    return this.remoteAccess.status()
  }

  /** Open the tunnel; answers `starting` at once, the rest arrives as `remote-access:status`. */
  startRemoteAccess(): RemoteAccessStatus {
    this.assertRunning()
    return this.remoteAccess.start()
  }

  /** Close the tunnel; answers once its process is gone. */
  async stopRemoteAccess(): Promise<RemoteAccessStatus> {
    this.assertRunning()
    return this.remoteAccess.stop()
  }

  /** Stop everything this core owns and release the lock last. */
  async shutdown(): Promise<void> {
    if (this.shutdownPromise) return this.shutdownPromise
    // Before anything that can wait: a public URL must not outlive the core that answers behind it.
    this.remoteAccess.killNow()
    this.lifecycle = 'stopping'
    if (this.appLeaseTimer) clearInterval(this.appLeaseTimer)
    this.shutdownPromise = (async () => {
      await this.publicServer.stop()
      // The public server no longer forwards to it; the decision process goes next.
      await this.decision.shutdown()
      await this.embedding.shutdown()
      // A multi-gigabyte sd-server or audiocpp_server must not outlive the core; they go before the
      // chat runtimes.
      await this.diffusion.shutdown()
      await this.audio.shutdown()
      // Whatever a managed-runtime operation is doing stops here; its intent stays on disk for the
      // next core to resume, so this never races the lock release below.
      await this.managed.shutdown(AbortSignal.timeout(5_000)).catch(() => {})
      for (const runtime of this.runtimes.values()) await runtime.shutdown()
      await this.fastFlowLmOperations.close()
      await this.fastFlowLmMaintenance.close()
      await this.localSessions.releaseAll()
      await this.control.close()
      await this.lock.release()
      this.lifecycle = 'stopped'
      this.log('info', 'core stopped')
      this.resolveStopped?.()
    })()
    return this.shutdownPromise
  }

  /** Alias so the facade reads the same as the library docs. */
  dispose(): Promise<void> {
    return this.shutdown()
  }

  /**
   * Run a load (or a reload at another context) and report it when it fails, from whichever caller:
   * the app, the public API, a remote client or the CLI. The error still reaches the caller.
   */
  private async reportingLoad<T>(
    provider: LocalProviderId,
    modelId: string,
    options: CoreLoadOptions,
    load: () => Promise<T>
  ): Promise<T> {
    try {
      return await load()
    } catch (error) {
      if (this.errors) {
        // The settings the runtime loads with, so the report names the backend and context it used.
        let settings: Record<string, unknown> = {}
        try {
          settings = this.settings.get(provider)
        } catch {
          // an unknown provider: the error being reported already says so
        }
        captureReport(
          this.errors,
          loadFailureReport({
            provider,
            modelId,
            error,
            overrides: { ...settings, ...options.overrides },
            isEmbedding: options.isEmbedding,
          })
        )
      }
      throw error
    }
  }

  private assertRunning(): void {
    if (this.lifecycle !== 'running') {
      throw new AtomicCoreError('CORE_NOT_RUNNING', 'The Atomic Chat core is stopping or has stopped.')
    }
  }
}

function notLoaded(provider: string, modelId: string): AtomicCoreError {
  return new AtomicCoreError(
    'MODEL_NOT_LOADED',
    `${modelId} is not loaded on ${provider}.`,
    `${provider}/${modelId}`
  )
}
