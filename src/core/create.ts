import { projectSplashCollection } from '../client/index.js'
import { wireAtomicEngine } from './atomic-engine.js'
import type { AtomicModelCatalog } from '../client/model-catalog.js'
/**
 * The dependency wiring behind `AtomicCore.create()`: take the instance lock, open every store, build
 * the runtimes and backend services, start the control listener, construct the facade, reap what a
 * previous owner left running and only then publish the endpoint.
 */

import { lstat, stat } from 'node:fs/promises'
import catalogBaseline from '../client/model-catalog-baseline.json' with { type: 'json' }
import { FifoLock } from '../runtime/shared/fifo-lock.js'
import { LoraService } from '../drafters/lora-service.js'
import { installedMediaBases } from '../drafters/lora-import.js'
import { catalogLoras } from '../drafters/lora-catalog.js'
import { DrafterDiscovery, repoId } from '../drafters/catalog.js'
import {
  DrafterService,
  curatedDrafters,
  catalogCheckpointSources,
  catalogCheckpointFiles,
} from '../drafters/index.js'
import { loadHostModelCatalog } from '../models/index.js'
import { wireSplash } from './splash.js'
import { wireStrata } from './strata.js'
import {
  FastFlowLmRuntime,
  FlmMaintenance,
  ownedFlmPath,
  createFlmProbe,
} from '../runtime/fastflowlm/index.js'
import { randomUUID } from 'node:crypto'
import { freemem, homedir, release as osRelease, totalmem } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { AtomicCoreError, ENGINE_KINDS } from '../contracts/index.js'
import type {
  EngineBuildId,
  LiteRtLmNpu,
  LlamacppProviderId,
  LocalProviderId,
  ModelCompatibility,
} from '../contracts/index.js'
import { dataLayout, nodeDataFolderEnv, resolveCliDataFolder, resolveDataFolder } from '../config/index.js'
import { CoreEmitter } from '../events/index.js'
import { InstanceLock, ProcessJournal, writeControlToken } from '../lock/index.js'
import {
  checkFastFlowLmModel,
  FastFlowLmRegistry,
  EmbedService,
  ModelCapabilityService,
  ModelRegistry,
  modelYmlContextPlan,
} from '../models/index.js'
import {
  matchesSpark,
  sparkRecipes,
  LlamacppRuntime,
  ggufContextPlanner,
  processPackDirs,
} from '../runtime/llamacpp/index.js'
import { ExternalSessions } from '../runtime/index.js'
import type { LocalRuntime } from '../runtime/index.js'
import { FoundationModelsRuntime } from '../runtime/foundation-models/index.js'
import { MlxRuntime } from '../runtime/mlx/index.js'
import { CudaRuntimeStore } from '../runtime/foundry-local/cuda/index.js'
import {
  FoundryLocalAcceleratorService,
  FoundryLocalRuntime,
  foundryHostCommand,
  foundryLocalVerdict,
  parseFoundryLocalCheckRequest,
  runFoundryHostProbe,
} from '../runtime/foundry-local/index.js'
import {
  LiteRtLmAcceleratorService,
  LiteRtLmCheckService,
  LiteRtLmRuntime,
  liteRtHostCommand,
  liteRtNpuGeneration,
  parseLiteRtLmCheckRequest,
  liteRtHostProber,
} from '../runtime/litert-lm/index.js'
import {
  GeniexAcceleratorService,
  GeniexCheckService,
  geniexHostCommand,
  geniexHostPlatform,
  geniexHostProber,
  GeniexRuntime,
  parseGeniexCheckRequest,
} from '../runtime/geniex/index.js'
import type { GeniexBuild, GeniexHostPlatform } from '../runtime/geniex/index.js'
import { SettingsStore, canonicalProviderDefaults } from '../settings/index.js'
import { TRANSCRIPTION_MODEL_ID } from '../speculative/index.js'
import type { SettingsScope } from '../settings/index.js'
import { ApiKeyStore, ChatGptAuth } from '../credentials/index.js'
import { CloudRegistry, listSubscriptionModels } from '../cloud/index.js'
import type { ChatGptBackend } from '../cloud/index.js'
import {
  HardwareService,
  nodeProbeDeps,
  probeFastFlowLm,
  probeNpu,
  probeSystemInfo,
  probeStrataHost,
  probeUnifiedMemory,
} from '../hardware/index.js'
import {
  BackendAdvisor,
  BackendService,
  CudaRuntimeGuard,
  PrismCatalogService,
  TurboquantCatalogService,
  UpstreamReleasesCatalogService,
  upstreamManifestForTag,
  upstreamRemoteBackends,
  upstreamTagBuild,
  llamaBackendFallback,
  OptimalBackendStore,
  ensureBackend,
  readRuntimeSettings,
  resolveBackendExe,
} from '../backend/index.js'
import { noticeEngineInstall, wireDecision } from '../decision/index.js'
import {
  EngineBuildEngine,
  EnginesService,
  LlamacppEngine,
  ManagedEngine,
  hostEngines,
} from '../engines/index.js'
import type { EngineHandle } from '../engines/index.js'
import { DEFAULT_ENVIRONMENT_ID } from '../runtime/environment/index.js'
import { noticeEmbeddingEngineInstall, wireEmbedding } from '../embedding/index.js'
import { AsyncMutex, wireDiffusion } from '../diffusion/index.js'
import { wireAudio } from '../audio/index.js'
import { MEDIA_ADAPTERS, MediaCatalogService, MediaService } from '../media/index.js'
import {
  EngineBuildsService,
  fastFlowLmHostPlatform,
  EngineManifestSource,
  IDLE_ENGINE_HOST,
  manifestKinds,
  splashHostRequirement,
  foundryLocalHostPlatform,
  liteRtLmHostPlatform,
} from '../engine-builds/index.js'
import type { ManagedModelRegistry } from '../runtime/managed-models/index.js'
import type { ManagedTextRuntime } from '../runtime/managed-engines/index.js'
import { Downloader, availableDiskSpace, defaultAvailableSpace, policyFetchFor } from '../downloads/index.js'
import type { ProxyConfig } from '../downloads/index.js'
import { lanAddresses, reapTunnelOrphan, wireRemoteAccess } from '../remote-access/index.js'
import { ClientRegistry, CLIENT_EXPIRY_MS, ControlServer } from '../server/index.js'
import {
  captureReport,
  failureObserver,
  createCoreReporter,
  processFailureReport,
  reportCoreEvents,
} from '../telemetry/index.js'
import {
  EnvironmentManifestStore,
  PreparationCoordinator,
  preparationBoot,
  type FlmManifest,
  preparationHost,
  probePreparation,
} from '../runtime/fastflowlm/environment/index.js'
import { CORE_VERSION } from '../version.js'
import type { AtomicCore, AtomicCoreParts } from './atomic-core.js'
import { wireManagedEnvironment } from './managed-environment.js'
import { compatibilityFor, removeLegacyPrismSetups, wirePrismCompatibility } from './prism.js'
import { APP_LEASE_CHECK_MS, appLeaseDecision, stalledMs, workInProgress } from './app-lease.js'
import { AUDIO_GPU_PROVIDER, DIFFUSION_GPU_PROVIDER, wireGpuResidency } from './gpu-residency.js'
import { reapOrphans } from './reap-orphans.js'
import { sessionsOf, unknownProvider } from './sessions.js'
import {
  leftoverContainers,
  managedEngineRegistry,
  managedModelDeleter,
  managedModelExclusivity,
  managedSessionUnloader,
  managedModelLocation,
  managedModelRegistry,
  createStoreMigration,
  windowsModelFilesFor,
  wiredExec,
  wireManagedEngine,
  wireManagedModelCheck,
} from './managed-engines.js'
import { LOCAL_PROVIDER } from './types.js'
import type { AtomicCoreOptions, CoreLoadOptions } from './types.js'

/**
 * Take ownership of a data folder and start the control listener. `construct` builds the facade
 * from the wired parts; `AtomicCore.create` passes its private constructor.
 */
export async function createAtomicCore(
  options: AtomicCoreOptions,
  construct: (parts: AtomicCoreParts) => AtomicCore
): Promise<AtomicCore> {
  const log = options.logger ?? (() => {})
  const warn = (message: string) => log('warn', message)
  // The core logger as the local runtimes and diffusion take it: they may also say `debug`, which is
  // dropped here, because the host's `logger` only understands three levels.
  const runtimeLog = (level: 'debug' | 'info' | 'warn' | 'error', message: string): void => {
    if (level !== 'debug') log(level, message)
  }
  const scope = options.ownerScope ?? 'cli'
  const root =
    options.dataFolder ??
    (scope === 'app'
      ? resolveDataFolder(nodeDataFolderEnv(options.env))
      : resolveCliDataFolder(nodeDataFolderEnv(options.env)))
  const layout = dataLayout(root)
  const lock = await InstanceLock.acquire(layout, { ownerScope: scope })
  let core: AtomicCore | undefined
  try {
    const token = await writeControlToken(layout)
    const reporter =
      options.errorReporter ??
      (options.telemetry === false
        ? undefined
        : await createCoreReporter({
            host: options.telemetry?.host ?? 'library',
            hostVersion: options.telemetry?.hostVersion,
            enabled: options.telemetry?.enabled,
            ownerScope: scope,
            dataFolder: layout.root,
            telemetryFile: layout.core.telemetry,
            homeDir: homedir(),
            env: options.env ?? process.env,
            platform: options.platform ?? process.platform,
            arch: process.arch,
            version: CORE_VERSION,
            warn,
            fetch: options.fetch,
          }))
    const emitter = new CoreEmitter({
      instanceId: lock.instanceId,
      onListenerError: (event, error) =>
        captureReport(reporter, processFailureReport('event_listener', error, { event })),
    })
    const onFailure = failureObserver(reporter)
    if (reporter) reportCoreEvents(emitter, reporter, options.platform ?? process.platform, false)
    const settings = await SettingsStore.open(layout.core.settings, { ownerScope: scope })
    // Settings written through the CLI/control API must reach the attached app immediately so it
    // can refresh the legacy rollback copy before acknowledging the revision. Migration
    // bookkeeping lives under `state`; it is deliberately not a provider event, otherwise an
    // acknowledge would trigger another mirror+acknowledge cycle forever.
    settings.onChange((change) => {
      if (change.scope === 'state') return
      emitter.emit('settings:changed', {
        provider: change.scope,
        key: change.key,
        value: change.value,
      })
    })
    const apiKeys = await ApiKeyStore.open(layout.core.credentials)
    const cloud = new CloudRegistry(settings, apiKeys)
    const env = options.env ?? process.env
    // Test hooks only: point sign-in and the subscription at local stubs. Production never sets them.
    const chatgptIssuer = env['ATOMIC_CHATGPT_ISSUER']
    const chatgptBaseUrl = env['ATOMIC_CHATGPT_BASE_URL']
    const chatgptCallbackPort = env['ATOMIC_CHATGPT_CALLBACK_PORT']
    const chatgpt = new ChatGptAuth({
      path: layout.chatgptAuthFile,
      endpoint: {
        ...(chatgptIssuer ? { issuer: chatgptIssuer } : {}),
        ...(options.fetch ? { fetch: options.fetch } : {}),
      },
      ...(chatgptCallbackPort ? { callbackPort: Number(chatgptCallbackPort) } : {}),
    })
    const chatgptBackend: ChatGptBackend = {
      accessToken: (force) => chatgpt.accessToken(force),
      ...(chatgptBaseUrl ? { baseUrl: chatgptBaseUrl } : {}),
      ...(options.fetch ? { fetch: options.fetch } : {}),
    }
    const externalSessions = new ExternalSessions({ emit: (name, payload) => emitter.emit(name, payload) })
    const journal = await ProcessJournal.open(layout)
    const clients = new ClientRegistry()
    const platform = options.platform ?? process.platform
    // One per core process, in memory: hardware changes between runs, and a stale file claiming
    // a GPU that is gone would pick a backend that cannot start. The same service is deliberately
    // shared by control and the runtime: accepting an override that load never reads is worse
    // than rejecting the endpoint, because it tells the app a hardware handover succeeded. The
    // probe starts now and runs while the rest is wired; the first load waits for it.
    const hardware = new HardwareService({
      probe:
        options.hardware?.probe ??
        (() =>
          probeSystemInfo(nodeProbeDeps({ platform, arch: process.arch, env: options.env ?? process.env }))),
      arch: process.arch,
      platform,
      log,
    })
    hardware.start()

    // One downloader per core process: it owns the active-task table that `cancel` works from, so
    // two of them would each know only half of what is running.
    const downloader = new Downloader({
      onFailure,
      dataFolder: layout.root,
      platform: process.platform,
      fetch: options.fetch ?? fetch,
      emit: (name, payload) => emitter.emit(name, payload),
    })
    const registries = new Map<LocalProviderId, ModelRegistry | ManagedModelRegistry | FastFlowLmRegistry>([
      [LOCAL_PROVIDER, new ModelRegistry(layout, LOCAL_PROVIDER)],
      ['llamacpp', new ModelRegistry(layout, 'llamacpp')],
      ['atomic-prism', new ModelRegistry(layout, 'atomic-prism')],
    ])
    // A Windows CUDA pack whose CUDA runtime could not be repaired leaves backend selection for this
    // run instead of dying at load with an empty stderr (`backend/install/cuda-guard.ts`).
    const cudaGuard = new CudaRuntimeGuard({ platform, env, log })
    // The three llama.cpp providers run through one runtime class; what differs — backend ids, the
    // argument rules and Windows CUDA runtime repair — is decided by the provider it is given.
    const attachmentMutations = new FifoLock()
    const drafters = new DrafterService(
      layout.root,
      registries.get(LOCAL_PROVIDER) as ModelRegistry,
      downloader,
      options.fetch ?? fetch,
      curatedDrafters(catalogBaseline),
      async (id, rollback) => upstreamRuntime.recreateSession(id, rollback),
      async () => curatedDrafters(await loadHostModelCatalog(options.env, options.fetch)),
      catalogCheckpointSources(catalogBaseline),
      catalogCheckpointFiles(catalogBaseline),
      attachmentMutations
    )
    const mediaCheckpoints = new DrafterDiscovery(options.fetch ?? fetch)
    let loraModels: Pick<AtomicModelCatalog, 'models'> = catalogBaseline
    const loras: LoraService = new LoraService(
      layout.root,
      downloader,
      options.fetch ?? fetch,
      catalogLoras(catalogBaseline),
      (model, previous) => drafters.checkpoint(model, previous),
      (model, rollback) => upstreamRuntime.recreateSession(model, rollback),
      async () => {
        loraModels = await loadHostModelCatalog(options.env, options.fetch)
        return catalogLoras(loraModels)
      },
      async (mode, model) => {
        const entry = loraModels.models['diffusion:' + model.split(':')[0]]
        if (entry?.kind !== 'diffusion' || entry.definition.modality !== mode) return
        const transformer = entry.definition.transformer as { repo?: string } | undefined
        if (repoId(transformer?.repo))
          return mediaCheckpoints.checkpoint(transformer.repo).catch(() => undefined)
      },
      async (format) => {
        if (format === 'safetensors') return installedMediaBases(loraModels, await diffusion.listModelFiles())
        const registry = registries.get(LOCAL_PROVIDER) as ModelRegistry
        const rows = await registry.listChatModels()
        const installed = await Promise.all(
          rows.map(async ({ id, yml }) => {
            const info = await stat(registry.resolvePaths(yml).modelPath).catch(() => undefined)
            return info?.isFile() ? [{ model: id, mode: 'chat' as const }] : []
          })
        )
        return installed.flat()
      },
      attachmentMutations
    )
    const llamacppRuntime = (provider: LlamacppProviderId) =>
      new LlamacppRuntime({
        layout,
        registry: registries.get(provider) as ModelRegistry,
        sparkHardware: async () => (await hardware.info()).info,
        installSparkBackend: async (backend) => {
          const { catalog } = await upstreamCatalog.catalog()
          const target = upstreamRemoteBackends(
            catalog,
            { coreVersion: CORE_VERSION, allowCandidates: false },
            'windows',
            'arm64'
          ).find((item) => item.backend === backend && (upstreamTagBuild(item.version) ?? 0) >= 12948)
          if (!target)
            throw new AtomicCoreError(
              'BINARY_NOT_FOUND',
              'No approved RTX Spark CUDA ARM64 build (b12948 or newer) is available.'
            )
          const service = backendService(provider)
          if (!(await service.isInstalled(target.version, backend)))
            await service.install(target.version, backend, { taskId: 'rtx-spark-' + target.version })
          return target.version
        },
        selectedLoraPath: (id) => loras.resolve('chat', id),
        selectedDsparkPath: (id) => drafters.resolve(id),
        instanceId: lock.instanceId,
        provider,
        journal,
        emit: (name, payload) => emitter.emit(name, payload),
        readSettings: () =>
          readRuntimeSettings(settings, provider, layout, cudaGuard.facts(provider, hardware)),
        ensureBackendReady: async (backend, version) => {
          const ready = await cudaGuard.ensureBackend(
            layout,
            provider,
            backend,
            version,
            hardware,
            process.arch,
            // The provider's own companion first, then whatever source can supply the rest of the
            // runtime; a rejection is what makes the guard pick another pack.
            (repairBackend, repairVersion) =>
              backendService(provider).repairCudaRuntime(repairVersion, repairBackend)
          )
          await backendService(provider).repairRocmRuntime(ready.version, ready.backend)
          return ready
        },
        // A GPU build this card or driver cannot run (CUDA 13 on Turing before R616, a pack Windows
        // cannot load) is remembered and the load is retried once on the next installed build.
        backendFallback: (failed, reason) =>
          llamaBackendFallback(layout, provider, hardware, failed, reason, {
            hostArch: process.arch,
            log: (message) => log('warn', message),
          }),
        cpuInfo: async () => {
          // Unknown flags stay `undefined`: the no-AVX preflight fires on a positive signal only.
          const facts = await hardware.facts()
          return facts.cpuExtensions ? { arch: facts.arch, extensions: facts.cpuExtensions } : undefined
        },
        // The voice model the app loads next to a chat model: auxiliary, like an embedding model —
        // never auto-unloaded, never evicted by GPU residency, never evicting.
        transcriptionModelId: TRANSCRIPTION_MODEL_ID,
        claimGpu: (claim, signal) => gpuResidency.hook(provider)(claim, signal),
        checkCompatibility: (target) => prismCompatibility.gate(provider, target),
        unifiedMemory: async () =>
          probeUnifiedMemory(
            nodeProbeDeps({ platform, arch: process.arch, env: options.env ?? process.env })
          ),
        // Any platform: the host prompt cache (`--cache-ram`) and the context plan are sized by RAM.
        systemMemory: async () => ({ totalMemoryBytes: totalmem(), freeMemoryBytes: freemem() }),
        log: runtimeLog,
        ...(options.fetch ? { fetch: options.fetch } : {}),
        ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
      })
    // The managed engines this core can run (change `add-vllm-runtime`, design D3).
    const upstreamRuntime: LlamacppRuntime = llamacppRuntime('llamacpp-upstream')
    const managedEngines = managedEngineRegistry()
    const runtimes = new Map<LocalProviderId, LocalRuntime>([
      [LOCAL_PROVIDER, upstreamRuntime],
      ['llamacpp', llamacppRuntime('llamacpp')],
      ['atomic-prism', llamacppRuntime('atomic-prism')],
    ])
    // The facade, constructed last: what GPU residency and an engine removal stop a session through,
    // exactly as a client's unload would. Read when they act, never before.
    const facade = (): AtomicCore => core as AtomicCore
    // GPU residency (task 2.15, spec `gpu-residency`): one resident model per card across every local
    // engine of this core. Every part is read at claim time — image generation, the Docker executor's
    // leftovers and the facade are wired further down.
    const gpuResidency = wireGpuResidency({
      runtimes,
      diffusion: () => diffusion,
      audio: () => audio,
      leftovers: () => managedLeftovers(),
      sessions: facade,
    })

    if (platform === 'darwin') {
      const mlxRegistry = new ModelRegistry(layout, 'mlx')
      registries.set('mlx', mlxRegistry)
      runtimes.set(
        'mlx',
        new MlxRuntime({
          layout,
          registry: mlxRegistry,
          instanceId: lock.instanceId,
          resourcesDir: options.resourcesDir,
          // The newest of the installer's `mlx-server` and the ones the core downloaded, per load.
          resolveBinary: () => engineBuilds.resolveMlxBinary(),
          readSettings: async () => settings.get('mlx'),
          journal,
          emit: (name, payload) => emitter.emit(name, payload),
          claimGpu: gpuResidency.hook('mlx'),
          unifiedMemory: async () =>
            probeUnifiedMemory(
              nodeProbeDeps({ platform, arch: process.arch, env: options.env ?? process.env })
            ),
          log: runtimeLog,
          ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
        })
      )
      runtimes.set(
        'foundation-models',
        new FoundationModelsRuntime({
          instanceId: lock.instanceId,
          resourcesDir: options.resourcesDir,
          journal,
          emit: (name, payload) => emitter.emit(name, payload),
          log: runtimeLog,
          ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
        })
      )
    }

    // The public server's trusted hosts, kept in this one array for every session gateway to read.
    const managedTrustedHosts: string[] = []

    // Foundry Local (change `add-foundry-local`, design D7): which archive this host runs. glibc comes
    // from the process report, which Bun's compiled binaries fill in as Node does; musl has none. The
    // report is a whole diagnostic snapshot, so it is built on Linux only, where glibc decides.
    // LiteRT-LM (change `add-litert-lm-runtime`, design D7) decides on the same facts with its own
    // thresholds: macOS 12, glibc 2.27, no Windows arm64.
    const foundryLocalArch = options.foundryLocalHost?.arch ?? process.arch
    const nativeHostFacts = {
      platform,
      arch: foundryLocalArch,
      osRelease: options.foundryLocalHost?.osRelease ?? osRelease(),
      glibcVersion:
        options.foundryLocalHost?.glibcVersion ??
        (platform === 'linux'
          ? (process.report?.getReport() as { header?: { glibcVersionRuntime?: string } } | undefined)?.header
              ?.glibcVersionRuntime
          : undefined),
    }
    const foundryLocalHost = foundryLocalHostPlatform(nativeHostFacts)
    const flmHost = fastFlowLmHostPlatform(nativeHostFacts)
    const flmModels = new FastFlowLmRegistry(layout)
    if (flmHost.platform) registries.set('fastflowlm', flmModels)
    const liteRtLmHost = liteRtLmHostPlatform(nativeHostFacts)
    const liteRtHost = liteRtHostCommand(env)
    // GenieX (change `add-geniex-runtime`, design D3): Windows arm64 whose processor is a Snapdragon X
    // Elite or X2 Elite, by the CPU model string — read from the hardware probe only where the first
    // two hold, so no other host waits for it. `ATOMIC_GENIEX_TEST_CHIP` stands in for the machine in
    // the e2e tests, where no Snapdragon is.
    const geniexHost: GeniexHostPlatform = await (async () => {
      const standIn = env['ATOMIC_GENIEX_TEST_CHIP']
      if (standIn === 'x-elite' || standIn === 'x2-elite') return { platform: 'win-arm64', chip: standIn }
      const facts = { platform, arch: foundryLocalArch, cpuName: '' }
      if (platform !== 'win32' || foundryLocalArch !== 'arm64') return geniexHostPlatform(facts)
      return geniexHostPlatform({ ...facts, cpuName: (await hardware.info()).info.cpu.name })
    })()
    const geniexHostCmd = geniexHostCommand(env)
    const foundryLocalPaths = layout.provider('foundry-local')
    const foundryHost = foundryHostCommand(env)
    const foundryCuda = new CudaRuntimeStore({
      runtimeDir: foundryLocalPaths.runtimeDir as string,
      platform,
      fetch: options.fetch ?? fetch,
    })
    // The provider itself (task 6.6): one foundry-host per model, where the platform rule holds. The
    // active build and the prepared accelerators are read per load, from services wired below.
    const foundryLocalRuntime: FoundryLocalRuntime | undefined =
      foundryLocalHost.platform === null
        ? undefined
        : new FoundryLocalRuntime({
            layout,
            registry: new ModelRegistry(layout, 'foundry-local'),
            instanceId: lock.instanceId,
            platform,
            arch: foundryLocalArch,
            hostCommand: foundryHost,
            resolveBuild: (): Promise<string | undefined> => engineBuilds.activeDir('foundry-local'),
            preparedAccelerators: async (build) =>
              foundryLocalAccelerators ? foundryLocalAccelerators.prepared(build) : [],
            trustedHosts: managedTrustedHosts,
            readSettings: async () => settings.get('foundry-local'),
            journal,
            emit: (name, payload) => emitter.emit(name, payload),
            claimGpu: gpuResidency.hook('foundry-local'),
            baseEnv: env,
            cuda: foundryCuda,
            log: runtimeLog,
            ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
          })
    if (foundryLocalRuntime) {
      registries.set('foundry-local', foundryLocalRuntime.registry)
      runtimes.set('foundry-local', foundryLocalRuntime)
    }

    // LiteRT-LM (change `add-litert-lm-runtime`, task 6.6): one litert-host per model, where the
    // platform rule of design D7 holds. The active build, OpenVINO and the NPU generation are read per
    // load, from services wired below.
    const liteRtLmPaths = layout.provider('litert-lm')
    const liteRtActiveBuild = async (): Promise<{ dir: string; version: string } | undefined> => {
      const dir = await engineBuilds.activeDir('litert-lm')
      return dir ? { dir, version: basename(dirname(dir)) } : undefined
    }
    // The proxy policy of one request decides that request's fetch; nothing about it is kept.
    const fetchFor = (proxy?: ProxyConfig | null): typeof fetch =>
      policyFetchFor({ proxy: proxy ?? null }, options.fetch ?? fetch)
    const liteRtManifest = new EngineManifestSource(manifestKinds(layout)['litert-lm'], {
      env,
      fetchFor,
      log,
    })

    // Whether this machine has an NPU (task 6.5): asked once, on the first check that needs it.
    let npuAnswer: ReturnType<typeof probeNpu> | undefined
    const foundryLocalNpu = () =>
      (npuAnswer ??= probeNpu(
        nodeProbeDeps({ platform, arch: process.arch, env: options.env ?? process.env })
      ))

    // LiteRT-LM's NPU generation (change `add-litert-lm-runtime`, design D3): an NPU device on Windows,
    // then the CPU model string; asked once. `ATOMIC_LITERT_LM_TEST_NPU` stands in for the machine in
    // the e2e tests, where no Intel NPU is.
    let liteRtNpuAnswer: Promise<LiteRtLmNpu | null> | undefined
    const liteRtNpu = (): Promise<LiteRtLmNpu | null> =>
      (liteRtNpuAnswer ??= (async () => {
        const standIn = env['ATOMIC_LITERT_LM_TEST_NPU']
        if (standIn === 'intel-lnl' || standIn === 'intel-ptl') return standIn
        if (liteRtLmHost.platform !== 'win-x64' || (await foundryLocalNpu()).present === false) return null
        return liteRtNpuGeneration((await hardware.info()).info.cpu.name)
      })())

    // LiteRT-LM's OpenVINO (task 6.4): offered on an Intel NPU LiteRT-LM targets, prepared on order.
    const liteRtLmAccelerators =
      liteRtLmHost.platform === null
        ? undefined
        : new LiteRtLmAcceleratorService({
            acceleratorsDir: liteRtLmPaths.acceleratorsDir as string,
            tmpDir: liteRtLmPaths.tmpDir,
            resolveBuild: liteRtActiveBuild,
            // The cached manifest first: a published release never changes (conf's rule), and a load
            // must not wait on the network for it.
            release: async (version) =>
              (await liteRtManifest.cached())?.releases.find((release) => release.version === version) ??
              (await liteRtManifest.read()).manifest?.releases.find(
                (release) => release.version === version
              ) ??
              null,
            npuGeneration: liteRtNpu,
            download: async (taskId, item, onFraction) => {
              const off = emitter.on('download:progress', (progress) => {
                if (progress.taskId === taskId && progress.total > 0)
                  onFraction(Math.min(1, progress.transferred / progress.total))
              })
              try {
                await downloader.download(taskId, [{ ...item, model_id: taskId }])
              } finally {
                off()
              }
            },
            emit: (name, payload) => emitter.emit(name, payload),
          })

    const liteRtLmRuntime: LiteRtLmRuntime | undefined =
      liteRtLmHost.platform === null || !liteRtLmAccelerators
        ? undefined
        : new LiteRtLmRuntime({
            layout,
            registry: new ModelRegistry(layout, 'litert-lm'),
            instanceId: lock.instanceId,
            hostPlatform: liteRtLmHost.platform,
            hostCommand: liteRtHost,
            resolveBuild: liteRtActiveBuild,
            openVinoLibs: liteRtLmAccelerators.libsDir.bind(liteRtLmAccelerators),
            npuGeneration: liteRtNpu,
            trustedHosts: managedTrustedHosts,
            readSettings: async () => settings.get('litert-lm'),
            journal,
            emit: (name, payload) => emitter.emit(name, payload),
            claimGpu: gpuResidency.hook('litert-lm'),
            baseEnv: env,
            log: runtimeLog,
            ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
          })
    if (liteRtLmRuntime) {
      registries.set('litert-lm', liteRtLmRuntime.registry)
      runtimes.set('litert-lm', liteRtLmRuntime)
    }

    // GenieX (change `add-geniex-runtime`, task 6.6): one geniex-host per model, on a Snapdragon X only
    // (design D3). The active build — its folder, version and the devices its probe found — is read
    // per load from the engine-builds service wired below.
    const geniexPaths = layout.provider('geniex')
    const geniexActiveBuild = async (): Promise<GeniexBuild | undefined> => {
      const build = await engineBuilds.activeBuild('geniex')
      return build ? { dir: build.dir, version: build.tag, devices: build.devices ?? [] } : undefined
    }
    const geniexRuntime: GeniexRuntime | undefined =
      geniexHost.platform === null
        ? undefined
        : new GeniexRuntime({
            layout,
            registry: new ModelRegistry(layout, 'geniex'),
            instanceId: lock.instanceId,
            chip: geniexHost.chip,
            hostCommand: geniexHostCmd,
            resolveBuild: geniexActiveBuild,
            trustedHosts: managedTrustedHosts,
            readSettings: async () => settings.get('geniex'),
            journal,
            emit: (name, payload) => emitter.emit(name, payload),
            claimGpu: gpuResidency.hook('geniex'),
            baseEnv: env,
            log: runtimeLog,
            ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
          })
    if (geniexRuntime) {
      registries.set('geniex', geniexRuntime.registry)
      runtimes.set('geniex', geniexRuntime)
    }
    const geniexAccelerators =
      geniexHost.platform === null
        ? undefined
        : new GeniexAcceleratorService({ resolveBuild: geniexActiveBuild, chip: geniexHost.chip })
    const geniexCheck =
      geniexRuntime && geniexHost.platform !== null
        ? new GeniexCheckService({
            chip: geniexHost.chip,
            modelsDir: geniexPaths.modelsDir,
            registry: geniexRuntime.registry,
            resolveBuild: geniexActiveBuild,
            inspect: (path) => geniexRuntime.inspect(path),
          })
        : undefined

    const optimalStore = await OptimalBackendStore.open(layout.core.optimalBackend, (provider, state) => {
      emitter.emit('backend:optimal-changed', { provider, ...state })
    })
    const capabilities = new ModelCapabilityService({
      sparkContext: async (id, recipe) => {
        const profile = sparkRecipes.find((p) => p.id === id.replaceAll('\\', '/') && p.recipe === recipe)
        if (profile && matchesSpark((await hardware.info()).info, profile))
          return Number(profile.flags['--ctx-size'])
        return undefined
      },
      layout,
      registry: (provider) => registries.get(provider) as ModelRegistry,
      // The default window of a GGUF that is not loaded, on the hardware probe's facts (context plan).
      planContext: ggufContextPlanner({
        settings: (provider) => ({ ...canonicalProviderDefaults(provider), ...settings.get(provider) }),
        unifiedMemory: async () =>
          probeUnifiedMemory(
            nodeProbeDeps({ platform, arch: process.arch, env: options.env ?? process.env })
          ),
        systemMemory: async () => ({ totalMemoryBytes: totalmem(), freeMemoryBytes: freemem() }),
        gpus: async () => (await hardware.facts()).gpus,
      }),
    })
    const embeddings = new EmbedService({
      findSession: (provider, modelId) =>
        sessionsOf(runtimes).find((session) => session.provider === provider && session.model_id === modelId),
      load: async (provider, modelId) =>
        (await (core as AtomicCore).acquire(provider, modelId, { isEmbedding: true })).session,
      unload: (provider, modelId) => (core as AtomicCore).unload(provider, modelId),
      fetch: options.fetch ?? fetch,
    })
    // One release-index service for the fork: its memory TTL and in-flight coalescing only help
    // when every caller shares them.
    const turboquantCatalog = new TurboquantCatalogService({
      layout,
      fetchFor,
      platform,
      log: (level, message) => log(level, message),
    })
    // Test hooks (docs/contracts.md "Test hooks"): where the upstream release list, the PrismML
    // manifest and the model rules are read from. Unset in production.
    const upstreamReleasesUrl = env['ATOMIC_LLAMACPP_UPSTREAM_RELEASES_URL']
    const prismManifestUrl = env['ATOMIC_PRISM_MANIFEST_URL']
    const prismRulesUrl = env['ATOMIC_PRISM_MODEL_RULES_URL']
    // One release list for the advisor and the installs, so a catalog and the download it leads to
    // read the same hashes.
    const upstreamCatalog = new UpstreamReleasesCatalogService({
      layout,
      fetchFor,
      ...(upstreamReleasesUrl ? { url: upstreamReleasesUrl } : {}),
      log,
    })
    const prismCatalog = new PrismCatalogService({
      layout,
      fetchFor,
      ...(prismManifestUrl ? { url: prismManifestUrl } : {}),
      log,
    })
    // One compatibility service for the control routes and every llama.cpp load gate; the gate
    // reads only what is cached, so a load never waits on the network for it.
    const prismCompatibility = wirePrismCompatibility({
      ...(options.remoteGgufTimeoutMs !== undefined
        ? { remoteGgufTimeoutMs: options.remoteGgufTimeoutMs }
        : {}),
      layout,
      settings,
      hardware,
      prismCatalog,
      fetch: fetchFor(),
      ...(prismRulesUrl ? { rulesUrl: prismRulesUrl } : {}),
      env,
      log,
    })
    const advisors = new Map<LlamacppProviderId, BackendAdvisor>()
    const backendAdvisor = (provider: LlamacppProviderId): BackendAdvisor => {
      const existing = advisors.get(provider)
      if (existing) return existing
      const created = new BackendAdvisor({
        provider,
        layout,
        hardware: () => hardware.facts(),
        currentVersionBackend: () => String(settings.get(provider)['version_backend'] ?? ''),
        optimalStore,
        emit: (name, payload) => emitter.emit(name, payload),
        fetchFor,
        upstreamCatalog,
        turboquantCatalog,
        prismCatalog,
        allowCandidateBuilds: () => settings.get(provider)['allow_candidate_builds'] === true,
        // The Windows tier check runs `--list-devices` on the installed pack of that tier.
        listDevices: async (installed) => {
          const exePath = await resolveBackendExe(layout, provider, installed.version, installed.backend)
          if (!exePath) return []
          const runtime = (core as AtomicCore).runtime(provider)
          return runtime instanceof LlamacppRuntime ? runtime.getDevices(exePath) : []
        },
        platform,
        log: (level, message) => log(level, message),
      })
      advisors.set(provider, created)
      return created
    }
    const backendServices = new Map<LocalProviderId, BackendService>()
    const backendService = (provider: LocalProviderId): BackendService => {
      const existing = backendServices.get(provider)
      if (existing) return existing
      const created = new BackendService({
        readGpus: async () => (await hardware.facts()).gpus,
        onFailure,
        layout,
        provider,
        downloader,
        optimalStore,
        prismCatalog,
        resourcesDir: options.resourcesDir,
        log: (message) => log('warn', message),
        // An install or removal by any route; an update and an activation report themselves.
        onChanged: (reason) =>
          emitter.emit('engine:changed', { engine: provider as LlamacppProviderId, reason }),
        // Read when a removal or update acts: the runtime's load queue and what its sessions, the
        // decision model and the embedding model run from (change `unify-engine-lifecycle`, 2.4).
        host: {
          exclusive: (fn) => {
            const runtime = runtimes.get(provider)
            return runtime instanceof LlamacppRuntime ? runtime.exclusive(fn) : fn()
          },
          inUse: async () => {
            const runtime = runtimes.get(provider)
            return [
              ...(runtime instanceof LlamacppRuntime ? runtime.buildDirsInUse() : []),
              ...processPackDirs([decision.getStatus(), embedding.getStatus()]),
            ]
          },
        },
        readManifest: async (tag, proxy) =>
          upstreamManifestForTag((await upstreamCatalog.catalog({ proxy: proxy ?? null })).catalog, tag),
        cudaRuntimeFetchFor: (proxy) => fetchFor(proxy),
      })
      backendServices.set(provider, created)
      return created
    }
    // `POST /models/compatibility` by `model_id`: the verdict is read from the registered file on disk.
    const modelFile = async (provider: LocalProviderId, modelId: string) => {
      const registry = registries.get(provider)
      if (!(registry instanceof ModelRegistry)) throw unknownProvider(provider, registries.keys())
      const yml = await registry.read(modelId)
      return {
        modelPath: registry.resolvePaths(yml).modelPath,
        ...(yml.model_sha256 ? { sha256: yml.model_sha256 } : {}),
      }
    }

    // Cloud and self-hosted providers' image and video models (ADR
    // 2026-10-13-remote-media-shares-the-diffusion-job-table). `ATOMIC_MEDIA_CATALOG_URL` is a test hook
    // (docs/contracts.md "Test hooks"): an https or file URL of the catalog to read instead of conf's.
    const mediaCatalogUrl = env['ATOMIC_MEDIA_CATALOG_URL']
    const media = new MediaService({
      catalog: new MediaCatalogService({
        cachePath: layout.core.mediaCatalogCache,
        fetch: options.fetch ?? fetch,
        ...(mediaCatalogUrl ? { url: mediaCatalogUrl } : {}),
        log,
      }),
      providers: () => cloud.routing(),
      adapters: MEDIA_ADAPTERS,
      fetch: options.fetch ?? fetch,
      log: runtimeLog,
    })

    const diffusion = wireDiffusion({
      acquireLora: (mode, model) => loras.acquire(mode, model),
      onFailure,
      layout,
      journal,
      instanceId: lock.instanceId,
      hardware,
      emit: (name, payload) => emitter.emit(name, payload),
      log: runtimeLog,
      platform,
      env,
      claimGpu: gpuResidency.hook(DIFFUSION_GPU_PROVIDER),
      remoteMedia: media,
      ...(options.diffusion ? { overrides: options.diffusion } : {}),
      ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
    })

    // Audio generation on audio.cpp: one resident `audiocpp_server`, an exclusive GPU occupant like
    // image generation. Its builds are the engine-builds row `audio-cpp`.
    const audio = wireAudio({
      layout,
      journal,
      instanceId: lock.instanceId,
      emit: (name, payload) => emitter.emit(name, payload),
      log: runtimeLog,
      platform,
      env,
      claimGpu: gpuResidency.hook(AUDIO_GPU_PROVIDER),
      ...(options.audio ? { overrides: options.audio } : {}),
      ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
    })

    // sd.cpp, audio.cpp and MLX builds (change `move-sdcpp-mlx-install-to-core`): the core reads
    // conf's manifests, installs, activates and removes them; image generation and the MLX runtime
    // lend it their load locks and their sessions.
    const engineManifestKinds = manifestKinds(layout)
    const mlxRuntime = runtimes.get('mlx')
    const flmBuildLock = new AsyncMutex()
    const flmDeps = nodeProbeDeps({ platform, arch: foundryLocalArch, env, ...options.hardware?.fastFlowLm })
    const inspectNpu = async () => {
      const build = await engineBuilds.activeBuild('fastflowlm')
      if (build)
        await ownedFlmPath(layout.root, join(build.dir, platform === 'win32' ? 'flm.exe' : 'flm-real'))
      return probeFastFlowLm(flmDeps, {
        supported: flmHost.platform !== null,
        build: build ?? null,
        desktop: options.ownerScope === 'app',
      })
    }
    const flmProbe = createFlmProbe(flmBuildLock, inspectNpu)
    const flmPaths = layout.provider('fastflowlm')
    const fastFlowLmMaintenance: FlmMaintenance = new FlmMaintenance(
      join(flmPaths.runtimeDir!, 'maintenance'),
      flmBuildLock,
      async (id) => {
        const result = await flmRuntime?.unload(id)
        if (result && !result.success)
          throw new AtomicCoreError(
            'FASTFLOWLM_DEVICE_BUSY',
            'FastFlowLM is still using the installation.',
            result.error
          )
      },
      async (op) => {
        const path = join(flmModels.modelsDir, op.model_id)
        // Only a first installation can roll back to absence; replacement of an existing model stays guarded.
        if (
          (op.kind === 'remove' || op.initially_absent === true) &&
          !(await lstat(path).catch((e: NodeJS.ErrnoException) => {
            if (e.code === 'ENOENT') return null
            throw e
          }))
        )
          return
        await flmModels.get(op.model_id)
      },
      layout.root,
      async (id) =>
        !(await lstat(join(flmModels.modelsDir, id)).catch((e: NodeJS.ErrnoException) => {
          if (e.code === 'ENOENT') return null
          throw e
        }))
    )
    const flmRuntime: FastFlowLmRuntime | undefined = flmHost.platform
      ? new FastFlowLmRuntime({
          registry: flmModels,
          cache: flmPaths.cacheDir!,
          dataRoot: layout.root,
          instanceId: lock.instanceId,
          journal,
          platform,
          env,
          emit: (name, payload) => emitter.emit(name, payload),
          trustedHosts: managedTrustedHosts,
          settings: async () => settings.get('fastflowlm'),
          resolveBuild: () => engineBuilds.activeBuild('fastflowlm'),
          probe: inspectNpu,
          assertLoadable: (id) => fastFlowLmMaintenance.assertLoadable(id),
          lock: flmBuildLock,
        })
      : undefined
    if (flmRuntime) runtimes.set('fastflowlm', flmRuntime)
    const splashHardware = async () => (await hardware.info()).info
    const supportsSplash =
      platform === 'darwin' && !('reason' in splashHostRequirement(await splashHardware()))
    const splash = supportsSplash
      ? await wireSplash({
          layout,
          build: () => engineBuilds.activeBuild('splash'),
          catalog: async () => projectSplashCollection(await loadHostModelCatalog(env, fetchFor())),
          registry(provider) {
            const registry = registries.get(provider as LocalProviderId)
            return registry instanceof ModelRegistry ? registry : undefined
          },
          settings: () => settings.get('splash'),
          unifiedMemory: async () => (await splashHardware()).total_memory * 1024 * 1024,
          sessions: () =>
            sessionsOf(runtimes).map((session) => ({
              provider: session.provider as LocalProviderId,
              modelId: session.model_id,
              path: session.model_path,
            })),
          stop: async (provider, id) => {
            facade().cancelLoad(provider, id)
            return (await facade().unload(provider, id)).success
          },
          allowedHosts: managedTrustedHosts,
          claimGpu: gpuResidency.hook('splash'),
          emit: (name, payload) => emitter.emit(name, payload),
        })
      : undefined
    if (splash) {
      runtimes.set('splash', splash.runtime)
      registries.set('splash', new ModelRegistry(layout, 'splash'))
    }
    const strataFacts = async () =>
      probeStrataHost((await hardware.info()).info, nodeProbeDeps({ platform, arch: process.arch, env }))
    const strata = await wireStrata({
      layout,
      platform,
      env,
      instanceId: lock.instanceId,
      builds: () => engineBuilds,
      facts: strataFacts,
      settings: () => settings.get('strata'),
      trustedHosts: managedTrustedHosts,
      claimGpu: gpuResidency.hook('strata'),
      emit: (name, payload) => emitter.emit(name, payload),
      log,
    })
    const atomicEngine = wireAtomicEngine({
      downloader,
      log,
      layout,
      platform,
      env,
      facts: strataFacts,
      build: () => engineBuilds.activeBuild('atomic-engine'),
      settings: () => settings.get('atomic-engine'),
      trustedHosts: managedTrustedHosts,
      claimGpu: gpuResidency.hook('atomic-engine'),
      emit: (name, payload) => emitter.emit(name, payload),
    })
    runtimes.set('atomic-engine', atomicEngine.runtime)
    registries.set('atomic-engine', atomicEngine.registry)
    runtimes.set('strata', strata.runtime)
    registries.set('strata', new ModelRegistry(layout, 'strata'))
    const engineBuilds: EngineBuildsService = new EngineBuildsService({
      strataHardware: strataFacts,
      splashHardware,
      env,
      dataFolder: layout.root,
      roots: {
        'sd-cpp': layout.diffusion.backendsDir,
        'mlx': layout.provider('mlx').backendsDir,
        'foundry-local': foundryLocalPaths.backendsDir,
        'litert-lm': layout.provider('litert-lm').backendsDir,
        'fastflowlm': layout.provider('fastflowlm').backendsDir,
        'atomic-engine': layout.provider('atomic-engine').backendsDir,
        'strata': layout.provider('strata').backendsDir,
        'splash': layout.provider('splash').backendsDir,
        'geniex': layout.provider('geniex').backendsDir,
        'audio-cpp': layout.audio.backendsDir,
      },
      failedBackendsFiles: {
        'sd-cpp': join(layout.diffusion.root, 'failed-backends.json'),
        'audio-cpp': layout.audio.failedBackendsFile,
      },
      resourcesDir: options.resourcesDir,
      platform,
      downloader,
      manifests: {
        'sd-cpp': new EngineManifestSource(engineManifestKinds['sd-cpp'], { env, fetchFor, log }),
        'mlx': new EngineManifestSource(engineManifestKinds.mlx, { env, fetchFor, log }),
        'foundry-local': new EngineManifestSource(engineManifestKinds['foundry-local'], {
          env,
          fetchFor,
          log,
        }),
        'litert-lm': liteRtManifest,
        'fastflowlm': new EngineManifestSource(engineManifestKinds.fastflowlm, { env, fetchFor, log }),
        'atomic-engine': new EngineManifestSource(engineManifestKinds['atomic-engine'], {
          env,
          fetchFor,
          log,
        }),
        'strata': new EngineManifestSource(engineManifestKinds.strata, { env, fetchFor, log }),
        'splash': new EngineManifestSource(engineManifestKinds.splash, { env, fetchFor, log }),
        'geniex': new EngineManifestSource(engineManifestKinds.geniex, { env, fetchFor, log }),
        'audio-cpp': new EngineManifestSource(engineManifestKinds['audio-cpp'], { env, fetchFor, log }),
      },
      hostPlatforms: {
        'fastflowlm': flmHost,
        'foundry-local': foundryLocalHost,
        'litert-lm': liteRtLmHost,
        'geniex': geniexHost,
      },
      hostProbes: {
        'foundry-local': async (libDir) => {
          const probe = await runFoundryHostProbe(
            foundryHost,
            {
              libDir,
              appDataDir: foundryLocalPaths.runtimeDir as string,
              logsDir: foundryLocalPaths.logsDir as string,
            },
            { env }
          )
          return { libraryVersion: probe.version ?? null, cApiVersion: probe.c_api_version, devices: [] }
        },
        'litert-lm': liteRtHostProber(liteRtHost, env),
        'geniex': geniexHostProber(geniexHostCmd, env),
      },
      hardware: () => hardware.facts(),
      hosts: {
        'sd-cpp': diffusion.engineHost(),
        // Off macOS there is no MLX runtime: nothing runs, so nothing to hold off or unload.
        'mlx': mlxRuntime instanceof MlxRuntime ? mlxRuntime.engineHost() : IDLE_ENGINE_HOST,
        // Where the provider is not registered nothing runs from a build.
        'foundry-local': foundryLocalRuntime ? foundryLocalRuntime.engineHost() : IDLE_ENGINE_HOST,
        'litert-lm': liteRtLmRuntime ? liteRtLmRuntime.engineHost() : IDLE_ENGINE_HOST,
        'fastflowlm': flmRuntime?.engineHost() ?? IDLE_ENGINE_HOST,
        'atomic-engine': atomicEngine.runtime.engineHost(),
        'strata': strata.runtime.engineHost(),
        'splash': splash?.runtime.engineHost() ?? IDLE_ENGINE_HOST,
        'geniex': geniexRuntime ? geniexRuntime.engineHost() : IDLE_ENGINE_HOST,
        'audio-cpp': audio.engineHost(),
      },
      availableSpace: defaultAvailableSpace,
      emit: (name, payload) => emitter.emit(name, payload),
      log,
    })

    const flmEnvironment = new EnvironmentManifestStore({
      platform: platform === 'win32' ? 'windows' : 'linux',
      cache: layout.provider('fastflowlm').cacheDir!,
      env,
      fetch: fetchFor(),
    })
    const flmPreparation = async (pinned?: FlmManifest, pinnedBuild?: string | null) => {
      const facts = await flmProbe()
      const plan = await probePreparation(facts, platform, foundryLocalArch, {
        pinned: pinned !== undefined,
        host: () => preparationHost(flmDeps, nativeHostFacts.osRelease),
        manifest: () => (pinned ? Promise.resolve(pinned) : flmEnvironment.latest()),
        selectedBuild: async () => {
          if (pinnedBuild !== undefined) return pinnedBuild
          const catalog = await engineBuilds.catalog('fastflowlm').catch(() => null)
          return catalog?.host_backend_id ? (catalog.manifest?.tag ?? null) : null
        },
      })
      return { facts: { ...facts, automatic_repair_available: plan.status === 'action-required' }, plan }
    }

    const fastFlowLmOperations = new PreparationCoordinator({
      dir: join(layout.provider('fastflowlm').runtimeDir!, 'operations'),
      dataRoot: layout.root,
      inspect: flmPreparation,
      facts: flmProbe,
      pinned: (d) => flmEnvironment.pinned(d),
      boot: () => preparationBoot(flmDeps),
      emit: (op) => emitter.emit('fastflowlm:operation', op),
    })

    const liteRtLmCheck =
      liteRtLmRuntime && liteRtLmAccelerators && liteRtLmHost.platform !== null
        ? new LiteRtLmCheckService({
            platform: liteRtLmHost.platform,
            modelsDir: liteRtLmPaths.modelsDir,
            registry: liteRtLmRuntime.registry,
            resolveBuild: liteRtActiveBuild,
            npuGeneration: liteRtNpu,
            openVinoLibs: liteRtLmAccelerators.libsDir.bind(liteRtLmAccelerators),
            inspect: (buildDir, file) => liteRtLmRuntime.inspect(buildDir, file),
          })
        : undefined

    // Foundry Local's accelerators (task 6.4, design D3): probed from the active build when a client
    // asks, prepared only when one orders it. Only where the platform rule registers the provider.
    const foundryLocalAccelerators =
      foundryLocalHost.platform === null
        ? undefined
        : new FoundryLocalAcceleratorService({
            hostCommand: foundryHost,
            resolveBuild: () => engineBuilds.activeDir('foundry-local'),
            runtimeDir: foundryLocalPaths.runtimeDir as string,
            logsDir: foundryLocalPaths.logsDir as string,
            emit: (name, payload) => emitter.emit(name, payload),
            env,
            cuda: foundryCuda,
          })

    // The managed container environment and the one Docker executor of this core (task 2.6). The
    // `tensorrt-llm` provider (task 2.14) takes `managedContainers`, never a second executor, and the
    // environment's machine (`managedHost`: the e2e stand-in under `ATOMIC_MANAGED_TEST_HOST`, whose
    // platform counts as Linux). A removal unloads the provider's loaded model first.
    // TensorRT-LLM's models move into the managed model store before anything lists or loads one
    // (change `add-vllm-runtime`, design D5), under this core's lock on its data folder. On Linux the
    // old root is in the data folder; on Windows it is in the guest and moves on first use (below).
    const storeMigration = createStoreMigration(log)
    if (process.platform !== 'win32') await storeMigration.onLinux(layout)
    const {
      managed,
      containers: managedContainers,
      platform: managedPlatform,
      host: managedHost,
      arch: managedArch,
      windows: managedWindows,
    } = wireManagedEnvironment({
      onFailure,
      env,
      platform,
      layout,
      instanceId: lock.instanceId,
      emit: (name, payload) => emitter.emit(name, payload),
      newId: () => randomUUID(),
      log,
      onWarn: (message) => log('warn', message),
      ...(options.fetch ? { fetch: options.fetch } : {}),
      ...(options.dockerPath !== undefined ? { dockerPath: options.dockerPath } : {}),
      engines: managedEngines.descriptorSources(),
      storeMigration: storeMigration.current,
      unloadEngineSessions: managedSessionUnloader(() => managedRuntimes, facade),
    })
    // Containers a previous core left that startup reconcile could not confirm stopped: they hold every
    // card for GPU residency until a retried stop is confirmed.
    const managedLeftovers = leftoverContainers({
      containers: managedContainers,
      instanceId: lock.instanceId,
      log,
      dockerConfigDir: layout.managed.dockerConfigDir,
      // On Windows the executor is the guest's docker through WSL: its retries go the same way.
      ...(managedWindows === undefined ? {} : { exec: wiredExec }),
    })

    // Every engine of the managed engine registry, wired the same way (change `add-vllm-runtime`,
    // design D3): offered on Linux and on Windows with Atomic Chat's WSL distribution, absent elsewhere.
    // `engine_id` is the provider id, so each runtime registers under its own engine id.
    const managedRuntimes = new Map<string, ManagedTextRuntime>()
    const releaseElsewhere = managedModelExclusivity(() => managedRuntimes, facade)
    const managedModelChecks: Record<string, (body: unknown) => Promise<ModelCompatibility>> = {}
    for (const engine of managedEngines.list()) {
      const provider = engine.provider as LocalProviderId
      // Shared by the runtime and its model check: one settings reader, not two.
      const settingsOf = (): Record<string, unknown> => settings.get(provider)
      const runtime = wireManagedEngine(engine, {
        platform: managedPlatform,
        arch: managedArch,
        ...(managedWindows === undefined ? {} : { windows: managedWindows }),
        layout,
        instanceId: lock.instanceId,
        scope,
        descriptors: managed.descriptors,
        installations: managed.installations,
        containers: managedContainers,
        host: managedHost,
        trustedHosts: managedTrustedHosts,
        settings: settingsOf,
        emit: (name, payload) => emitter.emit(name, payload),
        log,
        claimGpu: gpuResidency.hook(provider),
        // One store model, one managed provider (design D11): another engine lets it go first.
        releaseModelElsewhere: releaseElsewhere(engine.provider),
        // The engine container runs as this core's own user (final review I-1, ADR
        // 2026-09-29-the-engine-container-runs-as-the-invoking-user).
        containerUser:
          process.getuid !== undefined && process.getgid !== undefined
            ? { uid: process.getuid(), gid: process.getgid() }
            : null,
      })
      if (runtime !== null) {
        runtimes.set(provider, runtime)
        managedRuntimes.set(engine.provider, runtime)
      }
      // `POST /models/<engine>/check`: composed apart from the runtime (its own deps, never Docker), so
      // a compatibility question answers the same whether or not the engine is even installed yet.
      const check = wireManagedModelCheck(managedPlatform, engine, {
        descriptors: managed.descriptors,
        installations: managed.installations,
        host: managedHost,
        settings: settingsOf,
        arch: managedArch,
        ...(managedWindows === undefined ? {} : { windows: managedWindows }),
      })
      if (check !== null) managedModelChecks[engine.provider] = check
    }
    // The managed models' registry: the same gate as the runtimes, so the two are never offered one
    // without the other.
    const storeRegistry = managedModelRegistry(managedPlatform, layout, managedWindows)
    for (const provider of managedRuntimes.keys()) registries.set(provider as LocalProviderId, storeRegistry)
    // Windows moves this scope's TensorRT-LLM models into the store in the guest before the first look
    // at it (`windowsStoreMigration`); the outcome goes to the environment diagnostics.
    if (managedWindows !== undefined && managedRuntimes.size > 0) storeMigration.onWindows(managedWindows)
    /** A managed runtime, or `PROVIDER_NOT_FOUND` where this core does not offer it. */
    const managedOr = (provider: string): ManagedTextRuntime => {
      const runtime = managedRuntimes.get(provider)
      if (runtime === undefined) throw unknownProvider(provider, runtimes.keys())
      return runtime
    }
    // Deleting a downloaded model: wherever a managed provider is offered.
    const managedModelDelete =
      managedRuntimes.size === 0
        ? null
        : managedModelDeleter({
            runtimes: () => managedRuntimes,
            sessions: facade,
            registry: storeRegistry,
            paths: layout.managed,
            ...(managedWindows === undefined
              ? {}
              : { windowsFiles: windowsModelFilesFor(managedWindows, layout) }),
          })

    // The decision model: its own process outside the sessions registry. Started (in the background,
    // nothing waits for it) only once the facade exists, below.
    // Both start on the user's own llama.cpp build first when it is new enough: it runs on this machine.
    const upstreamBackend = () => String(settings.get('llamacpp-upstream')['version_backend'] ?? '')
    const decision = wireDecision({
      onFailure,
      layout,
      settings,
      upstreamBackend,
      journal,
      instanceId: lock.instanceId,
      hardware,
      emit: (name, payload) => emitter.emit(name, payload),
      on: (name, listener) => emitter.on(name, listener),
      log: runtimeLog,
      platform,
      env,
      ...(options.decision ? { overrides: options.decision } : {}),
      ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
    })
    // The embedding model the public `/v1/embeddings` serves by name: its own process too, started
    // with the decision model below.
    const embedding = wireEmbedding({
      onFailure,
      layout,
      settings,
      upstreamBackend,
      journal,
      instanceId: lock.instanceId,
      emit: (name, payload) => emitter.emit(name, payload),
      on: (name, listener) => emitter.on(name, listener),
      log: runtimeLog,
      platform,
      env,
      ...(options.embedding ? { overrides: options.embedding } : {}),
      ...(options.backendOutput ? { backendOutput: options.backendOutput } : {}),
    })

    // The `/engines` layer (change `unify-engine-lifecycle`): one handle per engine of this host, over
    // the system that installs it. Every part is read when a command arrives.
    const engineHandles: EngineHandle[] = []
    for (const engine of hostEngines(platform, [...managedRuntimes.keys()], {
      foundryLocal: foundryLocalHost.platform !== null,
      liteRtLm: liteRtLmHost.platform !== null,
      atomicEngine:
        (platform === 'darwin' && process.arch === 'arm64') ||
        ((platform === 'linux' || platform === 'win32') && process.arch === 'x64'),
      fastflowlm: flmHost.platform !== null,
      geniex: geniexHost.platform !== null,
      splash: supportsSplash,
    })) {
      const kind = ENGINE_KINDS[engine]
      if (kind === 'llamacpp') {
        const provider = engine as LlamacppProviderId
        engineHandles.push(
          new LlamacppEngine({
            engine: provider,
            backends: backendService(provider),
            advisor: backendAdvisor(provider),
            currentVersionBackend: () => String(settings.get(provider)['version_backend'] ?? ''),
            selectVersionBackend: async (versionBackend) => {
              await settings.update(provider, { version_backend: versionBackend })
            },
            // The facade's unload, as a client's would go: it also lets go of the model's claims.
            unloadSessions: async () => {
              for (const modelId of runtimes.get(provider)?.getLoadedModels() ?? []) {
                const result = await (core as AtomicCore).unload(provider, modelId)
                if (!result.success)
                  throw new AtomicCoreError(
                    'LLAMA_CPP_PROCESS_ERROR',
                    result.error ?? `The unload of ${modelId} failed.`
                  )
              }
            },
            emit: (name, payload) => emitter.emit(name, payload),
            onInstalled: (installed) => {
              noticeEngineInstall(decision, provider, installed)
              noticeEmbeddingEngineInstall(embedding, provider, installed)
            },
            log: (level, message) => log(level, message),
          })
        )
      } else if (kind === 'engine-build') {
        engineHandles.push(new EngineBuildEngine({ engine: engine as EngineBuildId, builds: engineBuilds }))
      } else {
        const runtime = managedRuntimes.get(engine)
        if (runtime !== undefined)
          engineHandles.push(
            new ManagedEngine({
              engine,
              environmentId: DEFAULT_ENVIRONMENT_ID,
              platform: managedArch === 'arm64' ? 'linux/arm64' : 'linux/amd64',
              installations: () => managed.installations.list(),
              newSetup: (engineId) => managed.descriptors.forNewSetup(engineId),
              residentModels: () => runtime.residentModels(),
              environment: managed.service,
            })
          )
      }
    }
    const engines = new EnginesService({ engines: engineHandles })

    if (splash) {
      for (const [provider, registry] of registries) {
        if (registry instanceof ModelRegistry)
          registry.guardMutations((id, dir, mutate) => splash.guardMutation(provider, id, dir, mutate))
      }
    }

    const control = await ControlServer.start(
      {
        token,
        instanceId: lock.instanceId,
        version: CORE_VERSION,
        ownerScope: scope,
        dataFolder: layout.root,
        drafters,
        loras,
        environments: managed.service,
        environmentsSnapshot: managed.environments,
        environmentOperations: managed.operations,
        emitter,
        clients,
        sessions: () => sessionsOf(runtimes),
        loadModel: (provider: string, modelId: string, body: Record<string, unknown>) =>
          (core as AtomicCore).acquire(provider as LocalProviderId, modelId, body as CoreLoadOptions),
        cancelModelLoad: (provider: string, modelId: string) =>
          (core as AtomicCore).cancelLoad(provider as LocalProviderId, modelId),
        unloadModel: (provider: string, modelId: string) =>
          (core as AtomicCore).unload(provider as LocalProviderId, modelId),
        increaseCtx: (provider: string, modelId: string, reason?: string) =>
          (core as AtomicCore).increaseCtx(provider as LocalProviderId, modelId, reason),
        recreateSession: (provider: string, modelId: string) =>
          (core as AtomicCore).recreateSession(provider as LocalProviderId, modelId),
        context: {
          measure: (provider, modelId, request) =>
            (core as AtomicCore).measureContext(provider as LocalProviderId, modelId, request),
          compact: (provider, modelId, request) =>
            (core as AtomicCore).compactHistory(provider as LocalProviderId, modelId, request),
        },
        hardware,
        fastFlowLmAccelerators: async () => (await flmPreparation()).facts,
        fastFlowLmMaintenance,
        fastFlowLmOperations,
        fastFlowLmPreparation: async () => (await flmPreparation()).plan,
        strata,
        ...(splash ? { splash } : {}),
        nativeModelChecks: {
          'atomic-engine': atomicEngine.check,
          'strata': strata.check,
          'fastflowlm': (body) => checkFastFlowLmModel(body, flmModels, flmProbe),
          ...(foundryLocalAccelerators
            ? {
                // Task 6.5: the platform, the active build, the last probe, the NPU — no network.
                'foundry-local': async (body: unknown) => {
                  const request = parseFoundryLocalCheckRequest(body)
                  const active = await engineBuilds.activeBuild('foundry-local')
                  const installed = active !== undefined
                  return foundryLocalVerdict(
                    {
                      platform,
                      arch: foundryLocalArch,
                      installed,
                      ...(active ? { runtimeVersion: active.tag.replace(/^v/, '') } : {}),
                      accelerators: active
                        ? (await foundryLocalAccelerators.list({ build: active.dir })).accelerators
                        : [],
                      npu: (await foundryLocalNpu()).present,
                    },
                    request
                  )
                },
              }
            : {}),
          // LiteRT-LM (task 6.5): the variant without the network, a file with its own facts.
          ...(liteRtLmCheck
            ? { 'litert-lm': async (body: unknown) => liteRtLmCheck.check(parseLiteRtLmCheckRequest(body)) }
            : {}),
          // GenieX (change `add-geniex-runtime`, task 6.5): the same, a bundle judged by this machine's chip.
          ...(geniexCheck
            ? { geniex: async (body: unknown) => geniexCheck.check(parseGeniexCheckRequest(body)) }
            : {}),
        },
        ...(foundryLocalAccelerators
          ? {
              foundryLocal: {
                accelerators: (force: boolean) => foundryLocalAccelerators.list({ force }),
                prepare: (request) => foundryLocalAccelerators.prepare(request),
              },
            }
          : {}),
        ...(liteRtLmAccelerators
          ? {
              liteRtLm: {
                accelerators: () => liteRtLmAccelerators.list(),
                prepare: (request) => liteRtLmAccelerators.prepare(request),
              },
            }
          : {}),
        ...(geniexAccelerators
          ? {
              geniex: {
                accelerators: () => geniexAccelerators.list(),
                prepare: (request) => geniexAccelerators.prepare(request),
              },
            }
          : {}),
        foundationModelsAvailability: (force: boolean) => {
          const runtime = runtimes.get('foundation-models')
          return runtime instanceof FoundationModelsRuntime
            ? runtime.checkAvailability(force)
            : Promise.resolve('unavailable')
        },
        models: {
          capabilities: async (provider, modelId) => {
            if (provider === 'splash') {
              if (!splash) throw unknownProvider(provider, runtimes.keys())
              const facts = splash.runtime.capabilities(modelId)
              const binding = splash.operations.launchBinding(modelId, facts?.variant, facts?.owner)
              if (!binding) throw new AtomicCoreError('MODEL_NOT_FOUND', 'Splash binding was not found.')
              return {
                modelId,
                ...(facts
                  ? {
                      contextPlan: {
                        maxCtx: facts.contextLength,
                        recommendedCtx: facts.contextLength,
                        basis: 'engine' as const,
                      },
                    }
                  : {}),
                ...(facts?.trainedContext !== undefined && { maxCtxTrain: facts.trainedContext }),
                mmprojExists: facts?.vision ?? false,
                isDecision: false,
                isEmbedding: false,
                vision: facts?.vision ?? false,
                tools: facts?.tools ?? false,
                reasoning: facts?.reasoning ?? false,
                structured_output: facts?.structuredOutput ?? false,
                audio: false,
                gemmaMtp: false,
                dflash: true,
                dflashDrafts: [],
              }
            }
            if (provider === 'atomic-engine') {
              const m = (await atomicEngine.check({ model_id: modelId })).models[0]
              if (!m)
                throw new AtomicCoreError(
                  'MODEL_INCOMPATIBLE',
                  'No compatible Atomic Engine model is installed.'
                )
              return {
                modelId,
                maxCtxTrain: m.contextLength,
                contextPlan: m.contextPlan,
                mmprojExists: m.capabilities.vision,
                isDecision: false,
                isEmbedding: false,
                audio: false,
                gemmaMtp: false,
                dflash: false,
                dflashDrafts: [],
                ...m.capabilities,
              }
            }
            if (provider === 'fastflowlm') {
              if (!flmHost.platform) throw unknownProvider(provider, registries.keys())
              const installed = await flmModels.get(modelId)
              const contextPlan = modelYmlContextPlan(installed.yml)
              return {
                modelId,
                maxCtxTrain: installed.yml.fastflowlm.context_length,
                ...(contextPlan ? { contextPlan } : {}),
                mmprojExists: false,
                isEmbedding: false,
                isDecision: false,
                vision: false,
                audio: false,
                gemmaMtp: false,
                dflash: false,
                dflashDrafts: [],
              }
            }
            return managedEngines.has(provider)
              ? managedOr(provider).capabilities(modelId)
              : capabilities.capabilities(provider as LocalProviderId, modelId)
          },
          logs: async (provider, modelId) => {
            if (managedEngines.has(provider)) return managedOr(provider).logs(modelId)
            if (!runtimes.has(provider as LocalProviderId)) throw unknownProvider(provider, runtimes.keys())
            throw new AtomicCoreError(
              'INVALID_ARGUMENT',
              `The provider "${provider}" runs no container, so it keeps no model logs.`,
              provider
            )
          },
          validateGguf: (path) => capabilities.validateGguf(path),
          devices: async (provider) => {
            const id = provider as LocalProviderId
            const runtime = runtimes.get(id)
            if (!(runtime instanceof LlamacppRuntime)) return []
            // The devices of the pack a load runs on, which the app's device switches feed: the
            // configured one while it is installed and has not failed here, else the best installed
            // one (Atomic-Chat#350: the best-ranked pack answered while another was selected). Asking
            // needs a backend; with none installed the honest answer is an empty list, not an error
            // about a missing binary.
            const facts = cudaGuard.facts(id, hardware)
            const resolved = await readRuntimeSettings(settings, id, layout, facts)
              .then(({ config }) => {
                const [version, backend] = String(config.version_backend ?? '').split('/')
                return version && backend ? ensureBackend(layout, id, backend, version, facts) : undefined
              })
              .catch(() => undefined)
            return resolved ? runtime.getDevices(resolved.exePath) : []
          },
          embed: (provider, modelId, input, ubatchSize) =>
            embeddings.embed(provider as LocalProviderId, modelId, input, ubatchSize),
        },
        modelCompatibility: {
          compatibility: (request) =>
            compatibilityFor({ compatibility: prismCompatibility, modelFile }, request),
          families: () => prismCompatibility.families(),
        },
        managedModelChecks,
        ...(managedModelDelete !== null ? { managedModelDelete } : {}),
        // Where clients put tensorrt-llm models (change `add-tensorrt-llm-windows`, task 2.8): wherever
        // the provider itself is offered.
        ...(managedRuntimes.size > 0
          ? { managedModelLocation: managedModelLocation(managedPlatform, layout, managedWindows) }
          : {}),
        backends: {
          list: (provider, current) => backendService(provider as LocalProviderId).listInstalled(current),
          install: async (provider, version, backend, opts) => {
            const result = await backendService(provider as LocalProviderId).install(version, backend, opts)
            // The core emits no `backend:download-finished` for its own installs, so the decision
            // module hears about a new TurboQuant build here: it may be the first to serve `--decision`.
            noticeEngineInstall(decision, provider, result.installed)
            noticeEmbeddingEngineInstall(embedding, provider, result.installed)
            return result
          },
          remove: (provider, version, backend) =>
            backendService(provider as LocalProviderId).remove(version, backend, () =>
              String(settings.get(provider as LocalProviderId)['version_backend'] ?? '')
            ),
          cancel: (taskId) => {
            const transfer = downloader.cancel(taskId)
            return engineBuilds.cancelInstall(taskId) || transfer
          },
          getOptimal: (provider) => backendService(provider as LocalProviderId).getOptimalCache(),
          setOptimal: (provider, record, expectedRevision) =>
            backendService(provider as LocalProviderId).setOptimalCache(record, expectedRevision),
          optimalSnapshot: () => optimalStore.snapshot(),
          catalog: (provider, request) => backendAdvisor(provider as LlamacppProviderId).catalog(request),
          recommend: (provider, request) => backendAdvisor(provider as LlamacppProviderId).recommend(request),
          checkUpdates: (provider, request) =>
            backendAdvisor(provider as LlamacppProviderId).checkUpdates(request),
        },
        disk: { available: (path) => availableDiskSpace(layout.root, path) },
        remoteAccess: {
          lanAddresses,
          status: () => (core as AtomicCore).remoteAccessStatus(),
          start: () => (core as AtomicCore).startRemoteAccess(),
          stop: () => (core as AtomicCore).stopRemoteAccess(),
        },
        diffusion,
        audio,
        engineBuilds,
        engines,
        decision: {
          status: () => decision.getStatus(),
          config: () => decision.getConfig(),
          configure: (patch) => decision.configure(patch),
          load: () => decision.load(),
          unload: () => decision.unload(),
          score: (request) =>
            decision.scoreCandidates(request.task, request.criterion, request.candidates, {
              ...(request.timeout_ms !== undefined ? { timeoutMs: request.timeout_ms } : {}),
              ...(request.truncation !== undefined ? { truncation: request.truncation } : {}),
            }),
          decide: (request) =>
            decision.decide(request.state, request.questions, {
              ...(request.timeout_ms !== undefined ? { timeoutMs: request.timeout_ms } : {}),
              ...(request.truncation !== undefined ? { truncation: request.truncation } : {}),
            }),
        },
        embedding: {
          status: () => embedding.getStatus(),
          config: () => embedding.getConfig(),
          configure: (patch) => embedding.configure(patch),
          load: () => embedding.load(),
          unload: () => embedding.unload(),
          embed: (body) => embedding.embed(body),
        },
        settings: {
          get: (provider) => settings.get(provider),
          revision: () => settings.revision,
          migration: (scope) => settings.migration(scope as SettingsScope),
          update: (provider, patch, opts) => settings.update(provider, patch, opts),
          importProvider: (provider, values, opts) => settings.importProvider(provider, values, opts),
          acknowledge: (scope, revision) => settings.acknowledge(scope as SettingsScope, revision),
        },
        externalSessions: {
          publish: (owner, generation, sessions) => externalSessions.publish(owner, generation, sessions),
          heartbeat: (owner, generation) => externalSessions.heartbeat(owner, generation),
          unregister: (owner, generation) => externalSessions.unregister(owner, generation),
          list: () => externalSessions.list().map(({ api_key: _key, ...rest }) => rest),
          answerCtx: (owner, requestId, outcome) =>
            externalSessions.answerCtxIncrease(owner, requestId, outcome),
        },
        cloud: {
          list: () => cloud.list(),
          upsert: (input) => cloud.upsert(input),
          remove: (provider) => cloud.remove(provider),
        },
        media: {
          catalog: () => media.catalogView(),
          providerModels: (provider, kind) => media.providerModels(provider, kind),
        },
        chatgpt: {
          status: () => chatgpt.status(),
          reload: () => chatgpt.reload(),
          startLogin: () => chatgpt.startLogin(),
          waitLogin: () => chatgpt.waitLogin(),
          cancelLogin: () => chatgpt.cancelLogin(),
          logout: () => chatgpt.logout(),
          models: () => listSubscriptionModels(chatgptBackend),
        },
        downloads: () => downloader.snapshot(),
        publicServer: {
          setInspecting: (enabled) => {
            ;(core as AtomicCore).inspecting = enabled
          },
          selection: () =>
            [...(core as AtomicCore).servedSelection].map(([model, provider]) => ({ model, provider })),
          setSelection: (models) => {
            ;(core as AtomicCore).servedSelection = new Map(models.map((m) => [m.model, m.provider]))
          },
          setClientKeys: (keys) => (core as AtomicCore).setClientKeys(keys),
          status: () => (core as AtomicCore).publicState(),
          start: (opts) => (core as AtomicCore).startPublicServer(opts),
          stop: () => (core as AtomicCore).stopPublicServer(),
        },
        shutdown: async () => {
          await (core as AtomicCore).shutdown()
        },
        ...(reporter ? { telemetry: reporter } : {}),
      },
      {
        host: options.controlHost ?? '127.0.0.1',
        ...(options.controlPort !== undefined ? { port: options.controlPort } : {}),
      }
    )

    let appLeaseTimer: NodeJS.Timeout | undefined
    if (scope === 'app') {
      const startupDeadline = Date.now() + CLIENT_EXPIRY_MS
      let appEverRegistered = false
      let lastCheckAt = Date.now()
      let waitingFor: string | undefined
      // What a retirement would throw away, as every engine reports it (`app-lease.ts`).
      const work = (): string[] =>
        workInProgress([
          ...[...runtimes].flatMap(([provider, runtime]) =>
            (runtime.gpuOccupancy?.() ?? []).map((occupant) => ({ ...occupant, provider }))
          ),
          ...diffusion.gpuOccupancy().map((occupant) => ({ ...occupant, provider: DIFFUSION_GPU_PROVIDER })),
          ...audio.gpuOccupancy().map((occupant) => ({ ...occupant, provider: AUDIO_GPU_PROVIDER })),
        ])
      // An app that crashes cannot detach. Its registration expires after missed heartbeats;
      // unlike the CLI daemon, this owner then unloads models and releases its lock — but not for
      // time it was not running itself, and not in the middle of work (`app-lease.ts`).
      appLeaseTimer = setInterval(() => {
        const now = Date.now()
        clients.extendLeases(stalledMs(lastCheckAt, now, APP_LEASE_CHECK_MS))
        lastCheckAt = now
        const count = clients.count()
        if (count > 0) appEverRegistered = true
        const decision = appLeaseDecision({
          clients: count,
          everRegistered: appEverRegistered,
          now,
          startupDeadline,
          work: count > 0 ? [] : work(),
        })
        if (decision.action === 'wait') {
          const said = decision.work.join('; ')
          if (said !== waitingFor) log('info', `no app is attached; staying up while ${said}`)
          waitingFor = said
          return
        }
        waitingFor = undefined
        // Closing admission in the same step: an app that registers right now is refused and starts
        // over, rather than attaching to a core that is already on its way out.
        if (decision.action === 'retire' && clients.acceptShutdown(undefined, false).length === 0)
          void core!.shutdown()
      }, APP_LEASE_CHECK_MS)
      appLeaseTimer.unref()
    }
    core = construct({
      ...(options.publicApiKeys !== undefined ? { publicApiKeys: options.publicApiKeys } : {}),
      layout,
      events: emitter,
      settings,
      clients,
      fastFlowLmMaintenance,
      fastFlowLmOperations,
      lock,
      runtimes,
      registries,
      ...(splash ? { splashGuardLoad: splash.guardLoad } : {}),
      control,
      log,
      controlToken: token,
      apiKeys,
      cloud,
      chatgpt,
      chatgptBackend,
      externalSessions,
      appLeaseTimer,
      diffusion,
      audio,
      managed,
      managedTrustedHosts,
      decision,
      embedding,
      errors: reporter,
      telemetry: reporter,
      contextPlan: (provider, modelId) =>
        capabilities.capabilities(provider, modelId).then((found) => found.contextPlan),
      remoteAccess: await wireRemoteAccess({
        overrides: options.remoteAccess,
        cloudflaredPath: options.cloudflaredPath,
        resourcesDir: options.resourcesDir,
        env,
        platform,
        journalPath: layout.core.remoteAccessTunnel,
        emptyConfigPath: layout.core.cloudflaredEmptyConfig,
        instanceId: lock.instanceId,
        warn,
      }),
    })
    await reapOrphans(journal, lock.instanceId, log)
    // Model containers a previous core left running are stopped and removed before the first load is
    // served, like `reapOrphans` above does for native backends. Linux with a docker CLI only. This
    // wires the executor first, so a setup recovered just below (a pull in flight) finds it; the
    // `tensorrt-llm` provider uses the same handle. A failure here is not "no docker": the handle
    // tries again at the next load, which says the runtime failed to initialise, and why.
    await managedContainers
      .resolve()
      .catch((e: unknown) => warn(`managed runtime container reconcile: ${String(e)}`))
    // A setup the previous core was in the middle of is reconciled against the machine before the
    // endpoint is published, so the first snapshot a client sees already describes it.
    await fastFlowLmOperations
      .recover()
      .catch((e: unknown) => warn('FastFlowLM preparation recovery: ' + String(e)))
    await managed.recover().catch((e: unknown) => warn(`managed runtime recovery: ${String(e)}`))
    // Before the first load (design D5): downloaded engine builds no newer than the installer's, the
    // ones a session kept on the last install, the leftovers of an interrupted install.
    await engineBuilds.startupCleanup()
    // Bonsai setup records an older core left; the core no longer downloads models, so none resumes.
    await removeLegacyPrismSetups(layout.core.dir).catch((e: unknown) =>
      warn(`removing the old model setup records: ${String(e)}`)
    )
    // A tunnel is worse to orphan than a backend: it keeps a public URL pointed at a local port.
    await reapTunnelOrphan(layout.core.remoteAccessTunnel, { log: warn })
    // Atomic Chat 2.0.40 journalled its tunnel at the data root and reaped it at its own startup; the
    // app that replaced it does not. Same checks, and the file is consumed. Only the app owner's folder
    // can hold it: a CLI owner refuses the app's folder, and one app instance runs at a time.
    await reapTunnelOrphan(layout.legacyRemoteAccessTunnel, { log: warn })
    // An enabled and configured decision model starts now; its shutdown belongs to the facade.
    decision.start()
    embedding.start()
    await lock.publish(control.host, control.port)
    log('info', `core ${CORE_VERSION} owns ${layout.root} (control ${control.url})`)
    return core
  } catch (e) {
    // A failure after the app lease timer or control listener starts must
    // release both; otherwise an unpublished owner can still wake its timer.
    if (core) await core.shutdown().catch(() => {})
    else await lock.release().catch(() => {})
    throw e
  }
}
