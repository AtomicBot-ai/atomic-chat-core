import type {
  StrataCheckRequest,
  StrataCheckResult,
  StrataPreparationRequest,
  StrataPreparationOperation,
  StrataMaintenanceRequest,
  StrataMaintenance,
} from '../contracts/index.js'
/**
 * Browser-safe client of the control API (`/atomic/v1`). The CLI uses it over plain `fetch`; the
 * Tauri adapter will hand it an `invoke`-backed transport so the control token never enters the
 * webview (PLAN.md §3.6). No `node:*` may appear in this folder.
 *
 * Every failure comes back as `AtomicCoreError` with the code the core sent, so callers branch on
 * the same strings whether the core is in-process or across a socket.
 */

import type { CloudProviderInput, CloudProviderView, SubscriptionModel } from '../cloud/index.js'
import type { ChatGptStatus } from '../credentials/index.js'
import { AtomicCoreError, CONTROL_API_PREFIX, CONTROL_PROTOCOL_VERSION } from '../contracts/index.js'
import { CORE_VERSION } from '../version.js'
import type {
  SplashBinding,
  SplashInstallStage,
  SplashReplacementPlan,
  SplashVariantDescriptor,
  SplashCheckRequest,
  SplashCheckResult,
  SplashOperation,
  SplashMaintenance,
  SplashMaintenanceAuthorization,
  SplashMaintenanceConfirmation,
  SplashMaintenanceDecisionRequest,
  SplashMaintenanceFinishRequest,
  SplashMaintenanceRequest,
  SplashPrepareRequest,
  FastFlowLmAccelerators,
  FastFlowLmCheckRequest,
  FastFlowLmCheckResult,
  FastFlowLmProbePlan,
  FastFlowLmOperation,
  FastFlowLmMaintenance,
  FastFlowLmMaintenanceRequest,
  FastFlowLmMaintenanceResult,
  FastFlowLmConsent,
  FoundryLocalAccelerators,
  FoundryLocalPrepareRequest,
  FoundryLocalPrepareResult,
  LiteRtLmAccelerators,
  LiteRtLmCheckRequest,
  LiteRtLmCheckResult,
  LiteRtLmPrepareRequest,
  LiteRtLmPrepareResult,
  EngineBuildCatalog,
  EngineBuildCatalogRequest,
  EngineBuildId,
  EngineBuildInstallRequest,
  EngineBuildInstallResult,
  EngineBuildRemoveResult,
  EngineActivateResult,
  EngineBuildDeleteResult,
  EngineId,
  EngineOperationStarted,
  EngineUpdateRequest,
  EngineUpdateResult,
  EngineVersionsRequest,
  EngineVersionsResponse,
  EngineBuildUpdateCheck,
  EngineBuildUpdateCheckRequest,
  BackendCatalogRequest,
  BackendCatalogResponse,
  BackendRecommendationRequest,
  BackendRecommendationResponse,
  BackendUpdateCheckRequest,
  BackendUpdateCheckResponse,
  BeginOperation,
  CoreEventName,
  DownloadProgress,
  EnvironmentOperation,
  ModelCompatibilityRequest,
  ModelCompatibilityResponse,
  PrismFamiliesResponse,
  EnvironmentSnapshot,
  FastFlowLmHostReceipt,
  ManagedHostReceipt,
  ProbeEnvironmentInput,
  RequirementPlan,
  ResumeOperation,
  RuntimeDescriptorSummary,
  ManagedModelDeletion,
  ManagedModelLocation,
  LlamacppProviderId,
  DiffusionCancelResult,
  DiffusionConfig,
  DiffusionModelFile,
  DiffusionStatus,
  ErrorCode,
  GalleryFlags,
  GalleryImageItem,
  GalleryListOptions,
  GalleryPage,
  ImageCapabilities,
  ImageGenerateRequest,
  ImageJob,
  LoadDiffusionModelRequest,
  AudioCancelResult,
  AudioCapabilities,
  AudioConfig,
  AudioGalleryListOptions,
  AudioGalleryPage,
  AudioGenerateRequest,
  AudioJob,
  AudioMode,
  AudioModelFile,
  AudioStatus,
  LoadAudioModelRequest,
  LoadedAudioModel,
  VideoCapabilities,
  VideoEstimate,
  VideoGalleryPage,
  VideoGenerateRequest,
  VideoJob,
  GalleryVideoItem,
  HardwareInfoResponse,
  HardwareOverride,
  HardwareOverrideInput,
  LoadedDiffusionModel,
  LocalApiServerState,
  ServedModelSelection,
  RemoteAccessStatus,
  SessionInfo,
  UnloadResult,
  MediaCatalogView,
  MediaKind,
  MediaProviderModels,
  CompactRequest,
  CompactResult,
  ContextMeasureRequest,
  ContextMeasureResult,
} from '../contracts/index.js'

export interface CoreClientOptions {
  baseUrl: string
  token: string
  fetch?: typeof fetch
  /** Identify this client in `clients` and in the core's logs. */
  name?: string
}

export interface ClientRegistration {
  client: { id: string; name: string; pid: number | null }
  heartbeat_interval_ms: number
  snapshot: CoreSnapshot
}

export interface CoreSnapshot {
  instance_id: string
  owner_scope?: 'app' | 'cli'
  protocol: number
  version: string
  pid: number
  data_folder: string
  cursor: string
  sessions: Array<SessionInfo & { provider: string }>
  server: LocalApiServerState
  clients: Array<{ id: string; name: string; pid: number | null }>
  /** Running engine-build downloads' last progress; the core does not download model files. */
  downloads: DownloadProgress[]
  optimal_backends?: Record<string, { revision: number; optimal: unknown | null }>
  /**
   * The managed container runtimes and the changes in flight on them. Optional so a client can
   * still read a snapshot from a core that predates them.
   */
  environments?: EnvironmentSnapshot[]
  environment_operations?: EnvironmentOperation[]
  splash_operations?: SplashOperation[]
  splash_bindings?: SplashBinding[]
  splash_maintenance?: SplashMaintenance[]
  strata_preparations?: StrataPreparationOperation[]
  strata_maintenance?: StrataMaintenance[]
}

export interface CoreEventMessage {
  id: string
  event: CoreEventName | 'resync'
  data: unknown
}

export class CoreClient {
  private readonly fetchImpl: typeof fetch
  readonly baseUrl: string

  constructor(private readonly options: CoreClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, '')
    this.fetchImpl = options.fetch ?? fetch
  }

  private url(path: string): string {
    return `${this.baseUrl}${CONTROL_API_PREFIX}${path}`
  }

  private async call<T>(path: string, init: RequestInit = {}): Promise<T> {
    let res: Response
    try {
      res = await this.fetchImpl(this.url(path), {
        ...init,
        headers: {
          authorization: `Bearer ${this.options.token}`,
          ...(init.body ? { 'content-type': 'application/json' } : {}),
          ...(init.headers ?? {}),
        },
      })
    } catch (e) {
      throw new AtomicCoreError(
        'CORE_NOT_RUNNING',
        'Cannot reach the Atomic Chat core.',
        (e as Error).message
      )
    }
    const text = await res.text()
    const body = text ? (JSON.parse(text) as Record<string, unknown>) : {}
    if (!res.ok) throw errorFromBody(body, res.status)
    return body as T
  }

  /**
   * A typed call to any control route, for a host that needs a route family this client does not
   * wrap yet (backends, settings, environments). Same transport and error mapping as the named
   * methods; `path` is relative to `/atomic/v1`.
   */
  request<T>(method: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE', path: string, body?: unknown): Promise<T> {
    return this.call<T>(path, { method, ...(body === undefined ? {} : { body: JSON.stringify(body) }) })
  }

  health(): Promise<{ ok: true; pid: number; version: string; instance_id: string; protocol: number }> {
    return this.call('/health')
  }

  snapshot(): Promise<CoreSnapshot> {
    return this.call('/snapshot')
  }

  /** The machine as the core measured it, or the override standing in for the probe. */
  hardwareInfo(): Promise<HardwareInfoResponse> {
    return this.call('/hardware/info')
  }

  /** Probe again; answers with the new description. */
  refreshHardware(): Promise<HardwareInfoResponse> {
    return this.call('/hardware/refresh', { method: 'POST' })
  }

  /** What fits this machine for a llama.cpp provider: features, supported ids, the gated catalog. */
  backendCatalog(
    provider: LlamacppProviderId,
    request: BackendCatalogRequest = {}
  ): Promise<BackendCatalogResponse> {
    return this.call(`/backends/${provider}/catalog`, { method: 'POST', body: JSON.stringify(request) })
  }

  /** Detect the ideal backend and resolve it to a concrete `<tag>/<id>`; the core stores the record. */
  recommendBackend(
    provider: LlamacppProviderId,
    request: BackendRecommendationRequest
  ): Promise<BackendRecommendationResponse> {
    return this.call(`/backends/${provider}/recommendation`, {
      method: 'POST',
      body: JSON.stringify(request),
    })
  }

  /** Is a newer build of the current backend's type published, and is it the same family? */
  checkBackendUpdates(
    provider: LlamacppProviderId,
    request: BackendUpdateCheckRequest = {}
  ): Promise<BackendUpdateCheckResponse> {
    return this.call(`/backends/${provider}/updates`, { method: 'POST', body: JSON.stringify(request) })
  }

  /** sd.cpp or MLX: the accepted manifest, the build this host would install, what is installed. */
  engineBuildCatalog(
    engine: EngineBuildId,
    request: EngineBuildCatalogRequest = {}
  ): Promise<EngineBuildCatalog> {
    return this.call(`/engine-builds/${engine}/catalog`, { method: 'POST', body: JSON.stringify(request) })
  }

  /** Is a strictly newer build published? Never installs anything: the client picks the moment. */
  checkEngineBuildUpdates(
    engine: EngineBuildId,
    request: EngineBuildUpdateCheckRequest = {}
  ): Promise<EngineBuildUpdateCheck> {
    return this.call(`/engine-builds/${engine}/updates`, { method: 'POST', body: JSON.stringify(request) })
  }

  /**
   * Install the host's build of the current manifest and make it active, unloading what ran from
   * another build. Answers when done; progress is `download:progress` under `request.task_id`, and
   * `cancelDownload(task_id)` stops it.
   */
  installEngineBuild(
    engine: EngineBuildId,
    request: EngineBuildInstallRequest
  ): Promise<EngineBuildInstallResult> {
    return this.call(`/engine-builds/${engine}/install`, { method: 'POST', body: JSON.stringify(request) })
  }

  /** A downloaded build only; `BACKEND_IN_USE` while a session runs from it. */
  removeEngineBuild(engine: EngineBuildId, tag: string, backendId: string): Promise<EngineBuildRemoveResult> {
    return this.call(`/engine-builds/${engine}/${encodeURIComponent(tag)}/${encodeURIComponent(backendId)}`, {
      method: 'DELETE',
    })
  }

  checkSplashModel(request: SplashCheckRequest): Promise<SplashCheckResult> {
    return this.request('POST', '/models/splash/check', request)
  }

  prepareSplashModel(request: SplashPrepareRequest): Promise<SplashOperation> {
    return this.request('POST', '/models/splash/prepare', request)
  }

  splashOperation(id: string): Promise<SplashOperation> {
    return this.request('GET', `/models/splash/operations/${encodeURIComponent(id)}`)
  }

  cancelSplashOperation(id: string): Promise<SplashOperation> {
    return this.request('POST', `/models/splash/operations/${encodeURIComponent(id)}/cancel`, {})
  }

  beginSplashMaintenance(request: SplashMaintenanceRequest): Promise<SplashMaintenance> {
    return this.request('POST', '/models/splash/maintenance', request)
  }

  splashMaintenance(id: string): Promise<SplashMaintenance> {
    return this.request('GET', `/models/splash/maintenance/${encodeURIComponent(id)}`)
  }

  planSplashReplacement(id: string, candidateOperationId: string): Promise<SplashVariantDescriptor[]> {
    return this.request('POST', `/models/splash/maintenance/${encodeURIComponent(id)}/plan-replacement`, {
      candidate_operation_id: candidateOperationId,
    })
  }

  planSplashRegistryReplacement(id: string, candidateOperationId: string): Promise<SplashReplacementPlan> {
    return this.request('POST', `/models/splash/maintenance/${encodeURIComponent(id)}/plan-replacement`, {
      candidate_operation_id: candidateOperationId,
      include_registries: true,
    })
  }

  stageSplashInstall(id: string, staged: SplashInstallStage): Promise<SplashMaintenance> {
    return this.request('POST', `/models/splash/maintenance/${encodeURIComponent(id)}/stage`, staged)
  }

  cancelSplashReservation(id: string): Promise<SplashMaintenance> {
    return this.request('POST', `/models/splash/maintenance/${encodeURIComponent(id)}/cancel`, {})
  }

  confirmSplashMaintenance(
    id: string,
    confirmation: SplashMaintenanceConfirmation
  ): Promise<SplashMaintenanceAuthorization> {
    return this.request('POST', `/models/splash/maintenance/${encodeURIComponent(id)}/confirm`, confirmation)
  }

  decideSplashMaintenance(
    id: string,
    decision: SplashMaintenanceDecisionRequest
  ): Promise<SplashMaintenance> {
    return this.request('POST', `/models/splash/maintenance/${encodeURIComponent(id)}/decide`, decision)
  }

  finishSplashMaintenance(id: string, finish: SplashMaintenanceFinishRequest): Promise<SplashMaintenance> {
    return this.request('POST', `/models/splash/maintenance/${encodeURIComponent(id)}/finish`, finish)
  }

  checkStrataModel(request: StrataCheckRequest): Promise<StrataCheckResult> {
    return this.call(`/models/strata/check`, { method: 'POST', body: JSON.stringify(request) })
  }

  beginStrataPreparation(request: StrataPreparationRequest): Promise<StrataPreparationOperation> {
    return this.call(`/strata/preparations`, { method: 'POST', body: JSON.stringify(request) })
  }

  strataPreparations(): Promise<StrataPreparationOperation[]> {
    return this.call(`/strata/preparations`)
  }

  strataPreparation(id: string): Promise<StrataPreparationOperation> {
    return this.call(`/strata/preparations/${encodeURIComponent(id)}`)
  }

  cancelStrataPreparation(id: string): Promise<StrataPreparationOperation> {
    return this.call(`/strata/preparations/${encodeURIComponent(id)}/cancel`, {
      method: 'POST',
      body: JSON.stringify({}),
    })
  }

  resumeStrataPreparation(id: string): Promise<StrataPreparationOperation> {
    return this.call(`/strata/preparations/${encodeURIComponent(id)}/resume`, {
      method: 'POST',
      body: JSON.stringify({}),
    })
  }

  beginStrataMaintenance(request: StrataMaintenanceRequest): Promise<StrataMaintenance> {
    return this.call(`/models/strata/maintenance`, { method: 'POST', body: JSON.stringify(request) })
  }

  listStrataMaintenance(): Promise<StrataMaintenance[]> {
    return this.call(`/models/strata/maintenance`)
  }

  strataMaintenance(id: string): Promise<StrataMaintenance> {
    return this.call(`/models/strata/maintenance/${encodeURIComponent(id)}`)
  }

  completeStrataMaintenance(id: string): Promise<StrataMaintenance> {
    return this.call(`/models/strata/maintenance/${encodeURIComponent(id)}/complete`, {
      method: 'POST',
      body: JSON.stringify({}),
    })
  }

  checkFastFlowLmModel(request: FastFlowLmCheckRequest): Promise<FastFlowLmCheckResult> {
    return this.call('/models/fastflowlm/check', { method: 'POST', body: JSON.stringify(request) })
  }

  fastFlowLmAccelerators(): Promise<FastFlowLmAccelerators> {
    return this.call('/runtimes/fastflowlm/accelerators')
  }

  probeFastFlowLm(): Promise<FastFlowLmProbePlan> {
    return this.call('/runtimes/fastflowlm/probe', { method: 'POST', body: JSON.stringify({}) })
  }

  beginFastFlowLmOperation(request: { request_id: string }): Promise<FastFlowLmOperation> {
    return this.call('/runtimes/fastflowlm/operations', { method: 'POST', body: JSON.stringify(request) })
  }

  fastFlowLmOperations(): Promise<FastFlowLmOperation[]> {
    return this.call('/runtimes/fastflowlm/operations')
  }

  fastFlowLmOperation(id: string): Promise<FastFlowLmOperation> {
    return this.call(`/runtimes/fastflowlm/operations/${encodeURIComponent(id)}`)
  }

  consentFastFlowLmOperation(id: string, consent: FastFlowLmConsent): Promise<FastFlowLmOperation> {
    return this.call(`/runtimes/fastflowlm/operations/${encodeURIComponent(id)}/consent`, {
      method: 'POST',
      body: JSON.stringify(consent),
    })
  }

  /** Claim after journalling the launch intent. Only this caller may dispatch the returned step. */
  claimFastFlowLmHostStep(id: string, expectedRevision: number): Promise<FastFlowLmOperation> {
    return this.call(`/runtimes/fastflowlm/operations/${encodeURIComponent(id)}/claim-host-step`, {
      method: 'POST',
      body: JSON.stringify({ expected_revision: expectedRevision }),
    })
  }

  submitFastFlowLmHostReceipt(id: string, receipt: FastFlowLmHostReceipt): Promise<FastFlowLmOperation> {
    return this.call(`/runtimes/fastflowlm/operations/${encodeURIComponent(id)}/host-step-receipt`, {
      method: 'POST',
      body: JSON.stringify(receipt),
    })
  }

  cancelFastFlowLmOperation(id: string): Promise<FastFlowLmOperation> {
    return this.call(`/runtimes/fastflowlm/operations/${encodeURIComponent(id)}/cancel`, {
      method: 'POST',
      body: JSON.stringify({}),
    })
  }

  resumeFastFlowLmOperation(id: string, expectedRevision: number): Promise<FastFlowLmOperation> {
    return this.call(`/runtimes/fastflowlm/operations/${encodeURIComponent(id)}/resume`, {
      method: 'POST',
      body: JSON.stringify({ expected_revision: expectedRevision }),
    })
  }

  beginFastFlowLmMaintenance(request: FastFlowLmMaintenanceRequest): Promise<FastFlowLmMaintenanceResult> {
    return this.call('/models/fastflowlm/maintenance', { method: 'POST', body: JSON.stringify(request) })
  }

  listFastFlowLmMaintenance(): Promise<FastFlowLmMaintenance[]> {
    return this.call('/models/fastflowlm/maintenance')
  }

  fastFlowLmMaintenance(id: string): Promise<FastFlowLmMaintenance> {
    return this.call(`/models/fastflowlm/maintenance/${encodeURIComponent(id)}`)
  }

  completeFastFlowLmMaintenance(id: string): Promise<FastFlowLmMaintenance> {
    return this.call(`/models/fastflowlm/maintenance/${encodeURIComponent(id)}/complete`, {
      method: 'POST',
      body: JSON.stringify({}),
    })
  }

  // --- LiteRT-LM's accelerator and check (change `add-litert-lm-runtime`, tasks 6.4–6.5) ---------

  /** What this machine is offered (OpenVINO on an Intel NPU LiteRT-LM targets), with what is prepared. */
  liteRtLmAccelerators(): Promise<LiteRtLmAccelerators> {
    return this.call('/runtimes/litert-lm/accelerators')
  }

  /**
   * Download and unpack the accelerators named (none: every one offered); progress arrives as
   * `litert-lm:accelerators` events. `ENGINE_INSTALL_IN_PROGRESS` while another prepare runs.
   */
  prepareLiteRtLmAccelerators(request: LiteRtLmPrepareRequest = {}): Promise<LiteRtLmPrepareResult> {
    return this.call('/runtimes/litert-lm/accelerators/prepare', {
      method: 'POST',
      body: JSON.stringify(request),
    })
  }

  /** Whether a variant, a downloaded file or an installed model would run here; files come with their facts. */
  checkLiteRtLmModel(request: LiteRtLmCheckRequest): Promise<LiteRtLmCheckResult> {
    return this.call('/models/litert-lm/check', { method: 'POST', body: JSON.stringify(request) })
  }

  // --- Foundry Local's accelerators (change `add-foundry-local`, task 6.4) ------------------------

  /** The last probe of the active Foundry Local build; `force` probes again. Never downloads. */
  foundryLocalAccelerators(options: { force?: boolean } = {}): Promise<FoundryLocalAccelerators> {
    return this.call(`/runtimes/foundry-local/accelerators${options.force ? '?force=1' : ''}`)
  }

  /**
   * Download and register the accelerators named (none: every one offered); progress arrives as
   * `foundry-local:accelerators` events. `ENGINE_INSTALL_IN_PROGRESS` while another prepare runs.
   */
  prepareFoundryLocalAccelerators(
    request: FoundryLocalPrepareRequest = {}
  ): Promise<FoundryLocalPrepareResult> {
    return this.call('/runtimes/foundry-local/accelerators/prepare', {
      method: 'POST',
      body: JSON.stringify(request),
    })
  }

  // --- the /engines layer (change `unify-engine-lifecycle`) ------------------------------------

  /** What every engine of this host has installed, runs and could move to. Reads only. */
  engineVersions(request: EngineVersionsRequest = {}): Promise<EngineVersionsResponse> {
    return this.call('/engines/versions', { method: 'POST', body: JSON.stringify(request) })
  }

  /**
   * Apply an update. llama.cpp, sd.cpp and MLX answer once applied (progress under `task_id`,
   * `cancelDownload(task_id)` stops it); a managed engine answers with the removal that begins its
   * reinstall, followed on `environment:operation`.
   */
  updateEngine(
    engine: EngineId,
    request: EngineUpdateRequest
  ): Promise<EngineUpdateResult | EngineOperationStarted> {
    return this.call(`/engines/${engine}/update`, { method: 'POST', body: JSON.stringify(request) })
  }

  /** llama.cpp only: make an installed build the one the next load runs; the provider's models unload. */
  activateEngineBuild(engine: EngineId, version: string, variant: string): Promise<EngineActivateResult> {
    return this.call(
      `/engines/${engine}/builds/${encodeURIComponent(version)}/${encodeURIComponent(variant)}/activate`,
      {
        method: 'POST',
      }
    )
  }

  /**
   * Remove one build (`removeEngineBuild` is the older `/engine-builds` route). A managed engine
   * answers with its removal; `retain_models` keeps its models (the default).
   */
  deleteEngineBuild(
    engine: EngineId,
    version: string,
    variant: string,
    options: { retain_models?: boolean } = {}
  ): Promise<EngineBuildDeleteResult | EngineOperationStarted> {
    const query = options.retain_models === undefined ? '' : `?retain_models=${options.retain_models}`
    return this.call(
      `/engines/${engine}/builds/${encodeURIComponent(version)}/${encodeURIComponent(variant)}${query}`,
      {
        method: 'DELETE',
      }
    )
  }

  hardwareOverride(): Promise<{ override: HardwareOverride | null }> {
    return this.call('/hardware/override')
  }

  /** Replace the probe wholesale with `input` until `clearHardwareOverride`. */
  setHardwareOverride(input: HardwareOverrideInput): Promise<{ override: HardwareOverride }> {
    return this.call('/hardware/override', { method: 'PUT', body: JSON.stringify(input) })
  }

  clearHardwareOverride(): Promise<{ cleared: boolean }> {
    return this.call('/hardware/override', { method: 'DELETE' })
  }

  /** Refuse a binary or ownership scope we cannot safely share. */
  async handshake(expectedScope?: 'app' | 'cli'): Promise<CoreSnapshot> {
    const snapshot = await this.snapshot()
    if (snapshot.protocol !== CONTROL_PROTOCOL_VERSION) {
      throw new AtomicCoreError(
        'CORE_PROTOCOL_MISMATCH',
        'The running Atomic Chat core speaks a different control protocol.',
        `core protocol ${snapshot.protocol} (version ${snapshot.version}), this build expects ${CONTROL_PROTOCOL_VERSION}`
      )
    }
    if (snapshot.version !== CORE_VERSION || (expectedScope && snapshot.owner_scope !== expectedScope))
      throw new AtomicCoreError(
        'CORE_PROTOCOL_MISMATCH',
        'The running Atomic Chat core has a different version or ownership scope.',
        `running ${snapshot.version}/${snapshot.owner_scope ?? 'legacy'}, expected ${CORE_VERSION}/${expectedScope ?? 'any'}`
      )
    return snapshot
  }

  register(pid?: number): Promise<ClientRegistration> {
    return this.call('/clients', {
      method: 'POST',
      body: JSON.stringify({ name: this.options.name ?? 'atomic-chat-core client', pid: pid ?? null }),
    })
  }

  heartbeat(clientId: string): Promise<{ ok: true }> {
    return this.call(`/clients/${encodeURIComponent(clientId)}/heartbeat`, { method: 'POST' })
  }

  unregister(clientId: string): Promise<{ ok: true }> {
    return this.call(`/clients/${encodeURIComponent(clientId)}`, { method: 'DELETE' })
  }

  sessions(): Promise<{ sessions: Array<SessionInfo & { provider: string }> }> {
    return this.call('/sessions')
  }

  async loadModel(
    provider: string,
    modelId: string,
    body: Record<string, unknown> = {}
  ): Promise<SessionInfo> {
    return (await this.acquireModel(provider, modelId, body)).session
  }

  /** Load or attach, while preserving whether this request created the session. */
  async acquireModel(
    provider: string,
    modelId: string,
    body: Record<string, unknown> = {}
  ): Promise<{ session: SessionInfo; created: boolean }> {
    return this.call<{ session: SessionInfo; created: boolean }>(`/models/${provider}/${modelId}/load`, {
      // The compiled CLI's fetch has a five-minute idle limit. A cold GGUF checksum
      // scan can take longer. Leave readiness and explicit cancellation to the owner.
      // Standard fetch implementations ignore this optional transport setting.
      ...(provider === 'atomic-engine' ? { timeout: false } : {}),
      method: 'POST',
      body: JSON.stringify(body),
    })
  }

  /**
   * Cancel a load that has not answered yet. `false` means nothing was pending for the model: the
   * load request has not arrived, or it has already answered and the model is to be unloaded.
   */
  async cancelModelLoad(provider: string, modelId: string): Promise<boolean> {
    const result = await this.call<{ cancelled: boolean }>(`/models/${provider}/${modelId}/load/cancel`, {
      method: 'POST',
    })
    return result.cancelled === true
  }

  /**
   * Free bytes where a download would land, or `null` when the platform cannot say. `path` must be
   * inside the data folder; without one the answer is for the data folder itself.
   */
  async availableDiskSpace(path?: string): Promise<number | null> {
    const result = await this.call<{ bytes: number | null }>('/disk/available', {
      method: 'POST',
      body: JSON.stringify(path === undefined ? {} : { path }),
    })
    return result.bytes
  }

  /** The Cloudflare quick tunnel in front of the public server. */
  remoteAccessStatus(): Promise<RemoteAccessStatus> {
    return this.call('/remote-access')
  }

  /** Answers `starting` at once; a refusal carries the app's reason (`server_stopped`, …) in `details`. */
  startRemoteAccess(): Promise<RemoteAccessStatus> {
    return this.call('/remote-access/start', { method: 'POST' })
  }

  /** Answers once the tunnel's process is gone. */
  stopRemoteAccess(): Promise<RemoteAccessStatus> {
    return this.call('/remote-access/stop', { method: 'POST' })
  }

  /** IPv4 literals a device on the network can dial, default-route address first. Display only. */
  async lanAddresses(): Promise<string[]> {
    return (await this.call<{ addresses: string[] }>('/lan-addresses')).addresses
  }

  // --- image generation (stage 7h): the app's `DiffusionService`, one method each -------------

  /** Once per core generation, before anything else; `dataFolder` must be the core's own. */
  configureDiffusion(config: DiffusionConfig): Promise<DiffusionStatus> {
    return this.call('/diffusion/config', { method: 'PUT', body: JSON.stringify(config) })
  }

  diffusionStatus(): Promise<DiffusionStatus> {
    return this.call('/diffusion/status')
  }

  /** An empty path restores `<data>/images`. */
  setDiffusionOutputDir(path: string): Promise<DiffusionStatus> {
    return this.call('/diffusion/output-dir', { method: 'PUT', body: JSON.stringify({ path }) })
  }

  async listDiffusionModelFiles(): Promise<DiffusionModelFile[]> {
    return (await this.call<{ files: DiffusionModelFile[] }>('/diffusion/model-files')).files
  }

  async deleteDiffusionModelFile(path: string): Promise<void> {
    await this.call('/diffusion/model-files/delete', { method: 'POST', body: JSON.stringify({ path }) })
  }

  /** Answers once the server serves the model: minutes for a large one. */
  loadDiffusionModel(request: LoadDiffusionModelRequest): Promise<LoadedDiffusionModel> {
    return this.call('/diffusion/model/load', { method: 'POST', body: JSON.stringify(request) })
  }

  async unloadDiffusionModel(): Promise<void> {
    await this.call('/diffusion/model/unload', { method: 'POST' })
  }

  diffusionCapabilities(): Promise<ImageCapabilities> {
    return this.call('/diffusion/capabilities')
  }

  /** Reset the idle-unload deadline without generating. */
  async touchDiffusionIdle(): Promise<void> {
    await this.call('/diffusion/idle/touch', { method: 'POST' })
  }

  /** Answers with the job id at once; progress and the outcome arrive as `diffusion:*` events. */
  generateImage(request: ImageGenerateRequest): Promise<{ jobId: string }> {
    return this.call('/diffusion/jobs', { method: 'POST', body: JSON.stringify(request) })
  }

  async diffusionJob(jobId: string): Promise<ImageJob | null> {
    return (await this.call<{ job: ImageJob | null }>(`/diffusion/jobs/${encodeURIComponent(jobId)}`)).job
  }

  cancelImageJob(jobId: string): Promise<DiffusionCancelResult> {
    return this.call(`/diffusion/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' })
  }

  listGallery(options: GalleryListOptions): Promise<GalleryPage> {
    const query = new URLSearchParams({ offset: String(options.offset), limit: String(options.limit) })
    if (options.includeArchived !== undefined) query.set('includeArchived', String(options.includeArchived))
    return this.call(`/diffusion/gallery?${query.toString()}`)
  }

  async galleryItem(id: string): Promise<GalleryImageItem | null> {
    return (
      await this.call<{ item: GalleryImageItem | null }>(`/diffusion/gallery/${encodeURIComponent(id)}`)
    ).item
  }

  async deleteGalleryItems(ids: string[]): Promise<void> {
    await this.call('/diffusion/gallery/delete', { method: 'POST', body: JSON.stringify({ ids }) })
  }

  setGalleryFlags(id: string, flags: GalleryFlags): Promise<GalleryImageItem> {
    return this.call(`/diffusion/gallery/${encodeURIComponent(id)}/flags`, {
      method: 'PATCH',
      body: JSON.stringify(flags),
    })
  }

  async exportGalleryItem(id: string, targetPath: string): Promise<void> {
    await this.call(`/diffusion/gallery/${encodeURIComponent(id)}/export`, {
      method: 'POST',
      body: JSON.stringify({ targetPath }),
    })
  }

  // --- video generation (stage 9d): the same session, its own jobs and gallery ------------------

  diffusionVideoCapabilities(): Promise<VideoCapabilities> {
    return this.call('/diffusion/video/capabilities')
  }

  /** Answers with the job id at once; progress and the outcome arrive as `diffusion:video-*` events. */
  generateVideo(request: VideoGenerateRequest): Promise<{ jobId: string }> {
    return this.call('/diffusion/video/jobs', { method: 'POST', body: JSON.stringify(request) })
  }

  /** What `request` would cost on the owner's machine with the loaded model; starts nothing. */
  async estimateVideo(request: VideoGenerateRequest): Promise<VideoEstimate> {
    return (
      await this.call<{ estimate: VideoEstimate }>('/diffusion/video/estimate', {
        method: 'POST',
        body: JSON.stringify(request),
      })
    ).estimate
  }

  async videoJob(jobId: string): Promise<VideoJob | null> {
    return (await this.call<{ job: VideoJob | null }>(`/diffusion/video/jobs/${encodeURIComponent(jobId)}`))
      .job
  }

  cancelVideoJob(jobId: string): Promise<DiffusionCancelResult> {
    return this.call(`/diffusion/video/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' })
  }

  listVideoGallery(options: GalleryListOptions): Promise<VideoGalleryPage> {
    const query = new URLSearchParams({ offset: String(options.offset), limit: String(options.limit) })
    if (options.includeArchived !== undefined) query.set('includeArchived', String(options.includeArchived))
    return this.call(`/diffusion/video/gallery?${query.toString()}`)
  }

  async videoGalleryItem(id: string): Promise<GalleryVideoItem | null> {
    return (
      await this.call<{ item: GalleryVideoItem | null }>(`/diffusion/video/gallery/${encodeURIComponent(id)}`)
    ).item
  }

  async deleteVideoGalleryItems(ids: string[]): Promise<void> {
    await this.call('/diffusion/video/gallery/delete', { method: 'POST', body: JSON.stringify({ ids }) })
  }

  setVideoGalleryFlags(id: string, flags: GalleryFlags): Promise<GalleryVideoItem> {
    return this.call(`/diffusion/video/gallery/${encodeURIComponent(id)}/flags`, {
      method: 'PATCH',
      body: JSON.stringify(flags),
    })
  }

  async exportVideoGalleryItem(id: string, targetPath: string): Promise<void> {
    await this.call(`/diffusion/video/gallery/${encodeURIComponent(id)}/export`, {
      method: 'POST',
      body: JSON.stringify({ targetPath }),
    })
  }

  /** The poster the app rendered from the clip's first frame, as base64 PNG (a data-URL prefix accepted). */
  setVideoPoster(id: string, pngBase64: string): Promise<GalleryVideoItem> {
    return this.call(`/diffusion/video/gallery/${encodeURIComponent(id)}/poster`, {
      method: 'PUT',
      body: JSON.stringify({ png: pngBase64 }),
    })
  }

  // --- audio generation on audio.cpp: speech, music and sound effects ---------------------------

  audioStatus(): Promise<AudioStatus> {
    return this.call('/audio/status')
  }

  /** Optional settings: the output folder (`null` restores `<data>/audios`) and the idle unload. */
  configureAudio(config: AudioConfig): Promise<AudioStatus> {
    return this.call('/audio/config', { method: 'PUT', body: JSON.stringify(config) })
  }

  /** An empty path restores `<data>/audios`. */
  setAudioOutputDir(path: string): Promise<AudioStatus> {
    return this.call('/audio/output-dir', { method: 'PUT', body: JSON.stringify({ path }) })
  }

  async listAudioModelFiles(): Promise<AudioModelFile[]> {
    return (await this.call<{ files: AudioModelFile[] }>('/audio/model-files')).files
  }

  /** A file named relative to `<data>/audio/models`. */
  async deleteAudioModelFile(relativePath: string): Promise<void> {
    await this.call('/audio/model-files', { method: 'DELETE', body: JSON.stringify({ relativePath }) })
  }

  /** Answers once the server serves the model. */
  loadAudioModel(request: LoadAudioModelRequest): Promise<LoadedAudioModel> {
    return this.call('/audio/model/load', { method: 'POST', body: JSON.stringify(request) })
  }

  async unloadAudioModel(): Promise<void> {
    await this.call('/audio/model/unload', { method: 'POST' })
  }

  /** Reset the idle-unload deadline without generating. */
  async touchAudioIdle(): Promise<void> {
    await this.call('/audio/idle/touch', { method: 'POST' })
  }

  audioCapabilities(): Promise<AudioCapabilities> {
    return this.call('/audio/capabilities')
  }

  /** Answers the job at once; its phases and outcome arrive as `audio:job` events. */
  generateAudio(mode: AudioMode, request: AudioGenerateRequest): Promise<AudioJob> {
    return this.call('/audio/jobs', { method: 'POST', body: JSON.stringify({ mode, request }) })
  }

  async audioJob(id: string): Promise<AudioJob | null> {
    return (await this.call<{ job: AudioJob | null }>(`/audio/jobs/${encodeURIComponent(id)}`)).job
  }

  cancelAudioJob(id: string): Promise<AudioCancelResult> {
    return this.call(`/audio/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' })
  }

  audioGallery(options: AudioGalleryListOptions): Promise<AudioGalleryPage> {
    const query = new URLSearchParams({ offset: String(options.offset), limit: String(options.limit) })
    return this.call(`/audio/gallery?${query.toString()}`)
  }

  async deleteAudioGalleryItem(id: string): Promise<void> {
    await this.call(`/audio/gallery/${encodeURIComponent(id)}`, { method: 'DELETE' })
  }

  /** Restart a poisoned engine at the context it already has. */
  recreateSession(provider: string, modelId: string): Promise<{ ok: boolean; reason?: string }> {
    return this.call(`/models/${provider}/${modelId}/recreate`, { method: 'POST' })
  }

  unloadModel(provider: string, modelId: string): Promise<UnloadResult> {
    return this.call(`/models/${provider}/${modelId}/unload`, { method: 'POST' })
  }

  /**
   * What a chat request takes in a loaded session, against the window the session serves and the
   * device maximum; decide what to do with `decideOverflowAction`. `MODEL_NOT_LOADED` without a session.
   */
  measureContext(
    provider: string,
    modelId: string,
    request: ContextMeasureRequest
  ): Promise<ContextMeasureResult> {
    return this.call(`/models/${provider}/${modelId}/context/measure`, {
      method: 'POST',
      body: JSON.stringify(request),
    })
  }

  /**
   * Summarize the oldest turns of a chat by the model loaded for it; apply the answer to the same
   * `messages` with `applyCompaction`. `INVALID_ARGUMENT` when there is no earlier turn to summarize
   * or the session reports no window, `UPSTREAM_ERROR` when the model could not write the summary.
   */
  compactHistory(provider: string, modelId: string, request: CompactRequest): Promise<CompactResult> {
    return this.call(`/models/${provider}/${modelId}/compact`, {
      method: 'POST',
      body: JSON.stringify(request),
    })
  }

  cloudProviders(): Promise<{ providers: CloudProviderView[] }> {
    return this.call('/cloud/providers')
  }

  setCloudProvider(
    provider: string,
    input: Omit<CloudProviderInput, 'provider'>
  ): Promise<CloudProviderView> {
    return this.call(`/cloud/providers/${encodeURIComponent(provider)}`, {
      method: 'PUT',
      body: JSON.stringify(input),
    })
  }

  removeCloudProvider(provider: string): Promise<{ removed: true }> {
    return this.call(`/cloud/providers/${encodeURIComponent(provider)}`, { method: 'DELETE' })
  }

  /** The remote media catalog: cloud and self-hosted providers' image and video models. */
  mediaCatalog(): Promise<MediaCatalogView> {
    return this.call('/media/catalog')
  }

  /** A provider's image or video models: the catalog's, with its live listing merged in. */
  mediaProviderModels(provider: string, kind: MediaKind): Promise<MediaProviderModels> {
    return this.call(`/media/providers/${encodeURIComponent(provider)}/models?kind=${kind}`)
  }

  chatgptStatus(): Promise<ChatGptStatus> {
    return this.call('/auth/chatgpt')
  }

  chatgptStartLogin(): Promise<{ authorize_url: string }> {
    return this.call('/auth/chatgpt/login', { method: 'POST' })
  }

  chatgptWaitLogin(): Promise<ChatGptStatus> {
    return this.call('/auth/chatgpt/login/wait', { method: 'POST' })
  }

  chatgptCancelLogin(): Promise<{ cancelled: true }> {
    return this.call('/auth/chatgpt/login/cancel', { method: 'POST' })
  }

  chatgptLogout(): Promise<ChatGptStatus> {
    return this.call('/auth/chatgpt/logout', { method: 'POST' })
  }

  chatgptModels(): Promise<{ models: SubscriptionModel[] }> {
    return this.call('/auth/chatgpt/models')
  }

  serverStatus(): Promise<LocalApiServerState> {
    return this.call('/server')
  }

  startServer(options: {
    host?: string
    port?: number
    prefix?: string
    api_key?: string
    trusted_hosts?: string[]
    proxy_timeout_secs?: number
    state_file?: boolean
    fallback_port?: boolean
  }): Promise<LocalApiServerState> {
    return this.call('/server/start', { method: 'POST', body: JSON.stringify(options) })
  }

  /** The provider the app selected to serve each model id on the public server. */
  serverSelection(): Promise<{ models: ServedModelSelection[] }> {
    return this.call('/server/selection')
  }

  /** Replace the whole selection: those ids go to their selected provider only. */
  setServerSelection(models: ServedModelSelection[]): Promise<{ models: ServedModelSelection[] }> {
    return this.call('/server/selection', { method: 'PUT', body: JSON.stringify({ models }) })
  }

  /**
   * Replace the whole list of extra keys the public listener accepts next to its own `api_key`
   * (at most 200, each 20–256 characters of `[A-Za-z0-9._~-]`). In memory only: send it again after
   * every reattach. There is no read-back.
   */
  setServerClientKeys(keys: readonly string[]): Promise<{ count: number }> {
    return this.call('/server/client-keys', { method: 'PUT', body: JSON.stringify({ keys }) })
  }

  /** Tell the core whether the app's API screen is watching, which gates prompt previews. */
  setInspecting(enabled: boolean): Promise<{ enabled: boolean }> {
    return this.call('/server/inspector', { method: 'PUT', body: JSON.stringify({ enabled }) })
  }

  stopServer(): Promise<LocalApiServerState> {
    return this.call('/server/stop', { method: 'POST' })
  }

  shutdown(options: { force?: boolean; client_id?: string } = {}): Promise<{ ok: true }> {
    return this.call('/shutdown', { method: 'POST', body: JSON.stringify(options) })
  }

  // ── Managed container runtimes ───────────────────────────────────────────────────────────────

  /** Every environment this user has, with the engines installed into it. */
  async environments(): Promise<EnvironmentSnapshot[]> {
    return (await this.call<{ environments: EnvironmentSnapshot[] }>('/environments')).environments
  }

  /** What setting this up would involve. Reads the machine; changes nothing on it. */
  probeEnvironment(input: ProbeEnvironmentInput): Promise<RequirementPlan> {
    return this.call('/environments/probe', { method: 'POST', body: JSON.stringify(input) })
  }

  /**
   * One runtime descriptor the core has cached, as a client shows it: NVIDIA notices, curated models,
   * supported architectures. Pass the id an installation pins (`active_descriptor_id`) or a plan
   * names (`descriptor_id`). The core reads its cache only, never the network; an id it has not
   * cached is 404 `MANAGED_METADATA_INVALID`, and off Linux the answer is 422
   * `MANAGED_ADAPTER_UNAVAILABLE`.
   */
  environmentDescriptor(descriptorId: string): Promise<RuntimeDescriptorSummary> {
    return this.call(`/environments/descriptors/${encodeURIComponent(descriptorId)}`)
  }

  /**
   * Where the managed engines' models go on this machine and how much room is left (spec
   * `managed-model-store`): download, check and write `model.yml` only under `root`. On Windows that is
   * a `\\wsl.localhost\…` path; before Atomic Chat's distribution exists the answer is 422
   * `MANAGED_ADAPTER_UNAVAILABLE`, and where no managed provider is offered 404 `PROVIDER_NOT_FOUND`.
   */
  managedModelLocation(): Promise<ManagedModelLocation> {
    return this.call('/managed-models/location')
  }

  /**
   * Delete a model of the managed store: core stops it in whichever managed provider holds it, then
   * removes every engine cache of it and its folder. The id is sent as it is — a nested id keeps its
   * `/` — and an id the store does not have is 404 `MODEL_NOT_FOUND`.
   */
  deleteManagedModel(modelId: string): Promise<ManagedModelDeletion> {
    return this.call(`/managed-models/${modelId.split('/').map(encodeURIComponent).join('/')}`, {
      method: 'DELETE',
    })
  }

  /**
   * Start a change, or get back the one this request already started. Answers as soon as the
   * operation is recorded: what it does next outlives the call, and is watched through `get`.
   */
  beginEnvironmentOperation(environmentId: string, input: BeginOperation): Promise<EnvironmentOperation> {
    return this.call(`/environments/${encodeURIComponent(environmentId)}/operations`, {
      method: 'POST',
      body: JSON.stringify(input),
    })
  }

  environmentOperation(operationId: string): Promise<EnvironmentOperation> {
    return this.call(`/environments/operations/${encodeURIComponent(operationId)}`)
  }

  /** Ask it to stop. Work that cannot be interrupted safely finishes first. */
  cancelEnvironmentOperation(operationId: string): Promise<EnvironmentOperation> {
    return this.call(`/environments/operations/${encodeURIComponent(operationId)}/cancel`, {
      method: 'POST',
    })
  }

  /**
   * Approve the plan, or carry on after a sign-out, a restart, a failure or a cancellation. The
   * revision is what the caller saw: if the operation has moved since, this is refused rather than
   * applied to a state nobody looked at.
   */
  resumeEnvironmentOperation(operationId: string, input: ResumeOperation): Promise<EnvironmentOperation> {
    return this.call(`/environments/operations/${encodeURIComponent(operationId)}/resume`, {
      method: 'POST',
      body: JSON.stringify(input),
    })
  }

  /**
   * Report what the system authorization prompt did. The core checks it against the machine before
   * the step counts. A nonce is used once: the same receipt again (or another one for a nonce already
   * used, or for another revision) is refused with 409 `MANAGED_RECEIPT_CONFLICT`, and nothing is
   * applied a second time — a caller that lost the first answer reads the operation with
   * `environmentOperation` instead of resending.
   */
  reportHostStep(operationId: string, receipt: ManagedHostReceipt): Promise<EnvironmentOperation> {
    return this.call(`/environments/operations/${encodeURIComponent(operationId)}/host-step-result`, {
      method: 'POST',
      body: JSON.stringify(receipt),
    })
  }

  // ── Model compatibility ───────────────────────────────────────────────────────────────────

  /** What a file needs and whether this core runs it; for a Hub file, before it is downloaded. */
  modelCompatibility(request: ModelCompatibilityRequest): Promise<ModelCompatibilityResponse> {
    return this.call('/models/compatibility', { method: 'POST', body: JSON.stringify(request) })
  }

  /** The Bonsai families the conf model rules name, each with the files the Hub may offer. */
  prismFamilies(): Promise<PrismFamiliesResponse> {
    return this.call('/models/atomic-prism/families')
  }

  /**
   * Subscribe to the event stream. Resolves when the stream ends; `onEvent` sees each frame,
   * including the `resync` the core sends when a cursor is too old to replay.
   */
  async events(
    onEvent: (message: CoreEventMessage) => void,
    options: { cursor?: string; signal?: AbortSignal; onOpen?: () => void } = {}
  ): Promise<void> {
    const res = await this.fetchImpl(
      this.url(`/events${options.cursor ? `?cursor=${encodeURIComponent(options.cursor)}` : ''}`),
      {
        headers: { authorization: `Bearer ${this.options.token}`, accept: 'text/event-stream' },
        ...(options.signal ? { signal: options.signal } : {}),
      }
    )
    if (!res.ok || !res.body) {
      const text = await res.text().catch(() => '')
      throw errorFromBody(text ? (JSON.parse(text) as Record<string, unknown>) : {}, res.status)
    }
    options.onOpen?.()
    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    for (;;) {
      const { done, value } = await reader.read()
      if (done) return
      buffer += decoder.decode(value, { stream: true })
      let split = buffer.indexOf('\n\n')
      while (split >= 0) {
        const frame = buffer.slice(0, split)
        buffer = buffer.slice(split + 2)
        const message = parseFrame(frame)
        if (message) onEvent(message)
        split = buffer.indexOf('\n\n')
      }
    }
  }
}

function parseFrame(frame: string): CoreEventMessage | undefined {
  let id = ''
  let event = ''
  const dataLines: string[] = []
  for (const line of frame.split('\n')) {
    if (line.startsWith(':')) continue // heartbeat comment
    if (line.startsWith('id:')) id = line.slice(3).trim()
    else if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
  }
  if (!event) return undefined
  let data: unknown
  try {
    data = dataLines.length ? JSON.parse(dataLines.join('\n')) : undefined
  } catch {
    data = dataLines.join('\n')
  }
  return { id, event: event as CoreEventMessage['event'], data }
}

function errorFromBody(body: Record<string, unknown>, status: number): AtomicCoreError {
  const error = body['error'] as { code?: string; message?: string; details?: string } | undefined
  return new AtomicCoreError(
    (error?.code as ErrorCode) ?? 'INTERNAL_ERROR',
    error?.message ?? `The core answered ${status}.`,
    error?.details
  )
}
