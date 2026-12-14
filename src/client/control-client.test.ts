/**
 * Driven against a real `ControlServer` over a real socket: a client that only type-checks against
 * the route table proves nothing about the wire. The module under test stays fetch-only; this test
 * file imports the server (and through it `node:http`), which never ships to a browser.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { AtomicCoreError, applyCompaction, summaryBlock } from '../contracts/index.js'
import type {
  BackendCatalogRequest,
  BackendRecommendationRequest,
  BackendUpdateCheckRequest,
  DownloadProgress,
} from '../contracts/index.js'
import { fakeCatalog } from '../../test/helpers/control-harness.js'
import { fakeEngineBuildsControl } from '../../test/helpers/fake-engine-builds-control.js'
import { fakeEnginesControl } from '../../test/helpers/fake-engines-control.js'
import type {
  EnvironmentOperation,
  EnvironmentSnapshot,
  LocalApiServerState,
  RemoteAccessStatus,
  RequirementPlan,
  SessionInfo,
} from '../contracts/index.js'
import { CoreEmitter } from '../events/index.js'
import { ClientRegistry } from '../server/clients.js'
import { ControlServer } from '../server/control/index.js'
import { CoreClient } from './control-client.js'
import { fakeDiffusionControl } from '../../test/helpers/fake-diffusion-control.js'
import { fakeAudioControl } from '../../test/helpers/fake-audio-control.js'
import { fakeSettingsControl } from '../../test/helpers/fake-settings-control.js'
import { HardwareService } from '../hardware/index.js'
import { HARNESS_SYSTEM_INFO } from '../../test/helpers/control-harness.js'
import { CORE_VERSION } from '../version.js'

const TOKEN = 'client-test-token'

let server: ControlServer
let client: CoreClient
/** The bodies the core's backend catalog received, as it parsed them. */
const catalogBodies: Array<[string, BackendCatalogRequest]> = []
let emitter: CoreEmitter
let clients: ClientRegistry
let sessions: Array<SessionInfo & { provider: 'llamacpp-upstream' }>
let serverState: LocalApiServerState
let shutdowns: number
let loadFailure: Error | undefined
let inspecting = false
let selection: Array<{ model: string; provider: string }> = []
let clientKeys: readonly string[] = []
let tunnel: RemoteAccessStatus
const diffusionCalls: string[] = []
const audioCalls: string[] = []
const engineBuildCalls: string[] = []
const engineCalls: string[] = []
const environmentCalls: string[] = []
const compatibilityCalls: string[] = []

const ENGINE_DOWNLOAD: DownloadProgress = { taskId: 'engine-1', transferred: 1, total: 2, percent: 50 }

const OPERATION: EnvironmentOperation = {
  schema_version: 1,
  operation_id: 'op-1',
  request_id: 'req-1',
  environment_id: 'default',
  target: { kind: 'runtime', installation_id: 'tensorrt-llm', engine_id: 'tensorrt-llm' },
  kind: 'setup',
  instance_id: 'client-test-instance',
  revision: 3,
  phase: 'awaiting-consent',
  plan_digest: `sha256:${'a'.repeat(64)}`,
  approved_plan_digest: null,
  carried_plan_digest: null,
  progress: null,
  pending_host_step: null,
  completed_step_ids: [],
  cancellation_requested: false,
  error: null,
}

beforeEach(async () => {
  engineBuildCalls.length = 0
  engineCalls.length = 0
  emitter = new CoreEmitter({ instanceId: 'client-test-instance' })
  clients = new ClientRegistry()
  sessions = []
  shutdowns = 0
  loadFailure = undefined
  tunnel = {
    state: 'off',
    url: null,
    error: null,
    blockReason: null,
    canStart: true,
    canStop: false,
    serverHasApiKey: false,
  }
  serverState = {
    running: false,
    host: '127.0.0.1',
    port: 1337,
    prefix: '/v1',
    requires_api_key: false,
    pid: null,
  }
  server = await ControlServer.start({
    token: TOKEN,
    instanceId: 'client-test-instance',
    version: CORE_VERSION,
    dataFolder: '/tmp/data',
    emitter,
    clients,
    recreateSession: async (_provider: string, modelId: string) =>
      modelId === 'gone' ? { ok: false, reason: 'not-loaded' } : { ok: true },
    increaseCtx: async () => ({ ok: false, reason: 'not-loaded' as const }),
    context: {
      measure: async (provider, modelId, request) => ({
        promptTokens: request.messages.length * 10,
        exact: provider === 'llamacpp-upstream',
        windowTokens: modelId === 'Owner/Repo-GGUF' ? 8192 : 4096,
        resize: 'reload',
        supportsPromptProgress: true,
      }),
      compact: async (_provider, modelId, request) => {
        if (modelId === 'gone')
          throw new AtomicCoreError('MODEL_NOT_LOADED', 'gone is not loaded on llamacpp-upstream.')
        return {
          summary: 'earlier turns',
          keepFrom: request.messages.length - 1,
          summarizedCount: request.messages.length - 1,
          tokensBefore: 100,
          tokensAfter: 30,
          cached: false,
        }
      },
    },
    externalSessions: {
      publish: (_owner: string, generation: number) => ({ generation, sessions: 0 }),
      heartbeat: () => ({ alive: true }),
      unregister: () => true,
      list: () => [],
      answerCtx: () => false,
    },
    cloud: {
      list: () => [],
      upsert: async (input) => ({
        provider: input.provider,
        base_url: input.base_url ?? null,
        custom_headers: input.custom_headers ?? [],
        models: input.models ?? [],
        has_api_key: typeof input.api_key === 'string' && input.api_key !== '',
      }),
      remove: async () => {},
    },
    media: {
      catalog: async () => ({ catalog_version: 1, origin: 'baseline', dialects: {}, providers: {} }),
      providerModels: async (provider, kind) => ({ provider, kind, api: null, models: [], live: false }),
    },
    chatgpt: {
      status: async () => ({ connected: false, email: null, plan_type: null, expires_at: null }),
      startLogin: async () => ({ authorize_url: 'https://auth.example/authorize' }),
      waitLogin: async () => ({ connected: true, email: 'u@example.test', plan_type: 'plus', expires_at: 1 }),
      cancelLogin: () => {},
      logout: async () => ({ connected: false, email: null, plan_type: null, expires_at: null }),
      models: async () => [],
    },
    managedModelLocation: async () => ({ root: '/data/managed-models', free_bytes: 123 }),
    managedModelDelete: async (modelId) => ({
      model_id: modelId,
      was_loaded: false,
      freed_bytes: 7,
      engine_caches_removed: 0,
    }),
    environments: {
      list: async () => {
        environmentCalls.push('list')
        return [{ environment_id: 'default' } as EnvironmentSnapshot]
      },
      probe: async (input) => {
        environmentCalls.push(`probe:${input.descriptor_id}`)
        return { plan_digest: OPERATION.plan_digest } as RequirementPlan
      },
      reset: async (environmentId) => {
        environmentCalls.push(`reset:${environmentId}`)
        return { environment_id: environmentId, archived_operation_ids: [], archive_path: null }
      },
      diagnostics: async (environmentId) => {
        environmentCalls.push(`diagnostics:${environmentId}`)
        throw new Error('not used')
      },
      descriptor: async (descriptorId) => {
        environmentCalls.push(`descriptor:${descriptorId}`)
        return {
          descriptor_id: descriptorId,
          engine_id: 'tensorrt-llm',
          notices: ['NVIDIA terms'],
          curated_models: [],
          supported_architectures: ['LlamaForCausalLM'],
        }
      },
      begin: async (environmentId, input) => {
        environmentCalls.push(`begin:${environmentId}:${input.request_id}`)
        return OPERATION
      },
      get: async (operationId) => {
        environmentCalls.push(`get:${operationId}`)
        return OPERATION
      },
      cancel: async (operationId) => {
        environmentCalls.push(`cancel:${operationId}`)
        return { ...OPERATION, phase: 'cancelled' }
      },
      resume: async (operationId, input) => {
        environmentCalls.push(
          `resume:${operationId}:${input.expected_revision}:${input.approved_plan_digest}`
        )
        return { ...OPERATION, phase: 'checking' }
      },
      acceptHostReceipt: async (operationId, receipt) => {
        environmentCalls.push(`receipt:${operationId}:${receipt.outcome}`)
        return { ...OPERATION, phase: 'preparing-environment' }
      },
    },
    environmentsSnapshot: () => [{ environment_id: 'default' } as EnvironmentSnapshot],
    environmentOperations: () => [OPERATION],
    modelCompatibility: {
      compatibility: async (request) => {
        compatibilityCalls.push(`compatibility:${request.repo ?? request.model_id}`)
        return {
          outcome: 'engine_required',
          provider: 'atomic-prism',
          requires: ['pq2_0'],
          evidence: 'rules',
          rules_version: 1,
          reason: 'r',
        }
      },
      families: async () => {
        compatibilityCalls.push('families')
        return { rules_version: 2, families: [] }
      },
    },
    downloads: () => [ENGINE_DOWNLOAD],
    backends: {
      list: async () => [],
      install: async (_p: string, version: string, backend: string) => ({
        version,
        backend,
        installed: true,
        path: '/tmp/pack',
      }),
      remove: async () => true,
      cancel: () => false,
      getOptimal: async () => ({ revision: 0, optimal: null }),
      setOptimal: async () => ({ status: 'updated', current: { revision: 1, optimal: null } }),
      optimalSnapshot: () => ({}),
      catalog: async (provider: string, request: BackendCatalogRequest) => {
        catalogBodies.push([provider, request])
        if ((request.min_build ?? 0) > 20_000)
          throw new AtomicCoreError('BACKEND_BUILD_UNAVAILABLE', 'No engine build meets the model file')
        return { ...fakeCatalog(provider), recommended: request.force ? 'b99999/win-cpu-x64' : null }
      },
      recommend: async (provider: string, request: BackendRecommendationRequest) => ({
        provider: provider as 'llamacpp-upstream' | 'llamacpp',
        mode: request.mode,
        outcome: 'recommend' as const,
        detection: { kind: 'gpu' as const, backend: 'win-cuda-13.3-x64' },
        record: null,
        revision: 2,
        optimal: null,
        recommendation: {
          currentBackend: request.current_backend ?? '',
          recommendedBackend: 'b99999/win-cuda-13.3-x64',
          recommendedCategory: 'CUDA 13',
          provider,
          version: 'b99999',
          backendId: 'win-cuda-13.3-x64',
        },
        elapsed_ms: 1,
      }),
      checkUpdates: async (provider: string, request: BackendUpdateCheckRequest) => ({
        provider: provider as 'llamacpp-upstream' | 'llamacpp',
        current: request.current ?? '',
        current_kind: 'concrete' as const,
        update_needed: true,
        new_version: 'b99999',
        target_backend: 'b99999/win-cpu-x64',
        same_family: true,
        offer: 'b99999/win-cpu-x64',
      }),
    },
    models: {
      capabilities: async (_provider: string, modelId: string) => ({
        modelId,
        mmprojExists: false,
        isEmbedding: false,
        isDecision: false,
        vision: false,
        audio: false,
        gemmaMtp: false,
        dflash: false,
        dflashDrafts: [],
      }),
      validateGguf: async (path: string) => ({ isValid: !path.endsWith('.txt') }),
      devices: async () => [],
      embed: async (_provider, modelId) => ({
        model: modelId,
        object: 'list',
        usage: { prompt_tokens: 0, total_tokens: 0 },
        data: [],
      }),
    },
    hardware: new HardwareService({
      probe: async () => ({ info: structuredClone(HARNESS_SYSTEM_INFO), warnings: ['canned'] }),
      arch: 'x64',
      platform: 'win32',
      now: () => 4242,
    }),
    settings: fakeSettingsControl(),
    sessions: () => sessions,
    loadModel: async (_provider, modelId) => {
      if (loadFailure) throw loadFailure
      const session: SessionInfo & { provider: 'llamacpp-upstream' } = {
        pid: 7,
        port: 3456,
        model_id: modelId,
        model_path: `/models/${modelId}.gguf`,
        is_embedding: false,
        api_key: 'k',
        provider: 'llamacpp-upstream',
      }
      sessions.push(session)
      return session
    },
    cancelModelLoad: (_provider, modelId) => modelId === 'Owner/Loading-GGUF',
    disk: { available: async (path) => (path === undefined ? 42 : null) },
    remoteAccess: {
      lanAddresses: async () => ['192.168.1.5'],
      status: () => tunnel,
      start: () => {
        if (!serverState.running)
          throw new AtomicCoreError(
            'REMOTE_ACCESS_SERVER_STOPPED',
            'Start the Local API Server first.',
            'server_stopped'
          )
        tunnel = { ...tunnel, state: 'starting', canStart: false, canStop: true }
        return tunnel
      },
      stop: async () => {
        tunnel = { ...tunnel, state: 'off', canStart: true, canStop: false }
        return tunnel
      },
    },
    diffusion: fakeDiffusionControl(diffusionCalls),
    audio: fakeAudioControl(audioCalls),
    engineBuilds: fakeEngineBuildsControl(engineBuildCalls),
    engines: fakeEnginesControl(engineCalls),
    liteRtLm: {
      accelerators: async () => ({
        installed: true,
        build: '0.18.1/win-x64',
        npu: 'intel-lnl',
        accelerators: [
          { name: 'openvino', device: 'npu', version: '2026.4.1', size_bytes: 1, prepared: false },
        ],
        error: null,
      }),
      prepare: async (request) => ({
        accelerators: (request.accelerators ?? ['openvino']).map((name) => ({ name, prepared: true })),
      }),
    },
    nativeModelChecks: {
      'litert-lm': async (body) => ({ verdict: 'ok', reason: null, echo: body }),
    },
    foundryLocal: {
      accelerators: async (force) => ({
        installed: true,
        build: 'v2.1.0/macos-arm64',
        version: '2.1.0',
        c_api_version: 2,
        probed_at: force ? 2 : 1,
        accelerators: [
          { name: 'WebGpuExecutionProvider', execution_provider: 'webgpu', device: 'gpu', prepared: false },
        ],
        error: null,
      }),
      prepare: async (request) => ({
        accelerators: (request.accelerators ?? ['WebGpuExecutionProvider']).map((name) => ({
          name,
          prepared: true,
        })),
      }),
    },
    unloadModel: async (_provider, modelId) => {
      sessions = sessions.filter((s) => s.model_id !== modelId)
      return { success: true }
    },
    publicServer: {
      setInspecting: (enabled: boolean) => {
        inspecting = enabled
      },
      selection: () => [...selection],
      setSelection: (models) => {
        selection = [...models]
      },
      setClientKeys: (keys) => {
        clientKeys = [...keys]
      },
      status: () => ({ ...serverState }),
      start: async (options) => {
        Object.assign(serverState, { running: true, ...options, pid: process.pid })
        return { ...serverState }
      },
      stop: async () => {
        Object.assign(serverState, { running: false, pid: null })
        return { ...serverState }
      },
    },
    shutdown: async () => {
      shutdowns++
    },
  })
  client = new CoreClient({ baseUrl: server.url, token: TOKEN, name: 'cli-under-test' })
})
afterEach(() => server.close())

describe('handshake and registration', () => {
  it('reads health, snapshot and registers with a heartbeat interval', async () => {
    expect(await client.health()).toMatchObject({ ok: true, version: CORE_VERSION, protocol: 2 })
    const snapshot = await client.handshake()
    expect(snapshot.instance_id).toBe('client-test-instance')
    expect(snapshot.cursor).toBe('client-test-instance:0')

    const registration = await client.register(process.pid)
    expect(registration.client.name).toBe('cli-under-test')
    expect(registration.heartbeat_interval_ms).toBeGreaterThan(0)
    expect(await client.heartbeat(registration.client.id)).toEqual({ ok: true })
    expect(await client.unregister(registration.client.id)).toEqual({ ok: true })
    expect(clients.list()).toEqual([])
  })

  it('refuses an owner whose protocol differs', async () => {
    const older = new CoreClient({ baseUrl: server.url, token: TOKEN })
    const original = CoreClient.prototype.snapshot
    CoreClient.prototype.snapshot = async () => ({ ...(await original.call(older)), protocol: 99 })
    try {
      await expect(older.handshake()).rejects.toMatchObject({
        code: 'CORE_PROTOCOL_MISMATCH',
        details: expect.stringContaining('core protocol 99') as unknown as string,
      })
    } finally {
      CoreClient.prototype.snapshot = original
    }
  })

  it('rejects an incompatible version or ownership scope even with the same wire protocol', async () => {
    const original = CoreClient.prototype.snapshot
    CoreClient.prototype.snapshot = async () => ({ ...(await original.call(client)), version: '0.1.0' })
    try {
      await expect(client.handshake('cli')).rejects.toMatchObject({
        code: 'CORE_PROTOCOL_MISMATCH',
        details: expect.stringContaining('0.1.0') as unknown as string,
      })
    } finally {
      CoreClient.prototype.snapshot = original
    }
    await expect(client.handshake('app')).rejects.toMatchObject({
      code: 'CORE_PROTOCOL_MISMATCH',
      details: expect.stringContaining('expected') as unknown as string,
    })
  })
})

describe('failures', () => {
  it('turns a wrong token into UNAUTHORIZED and an unreachable core into CORE_NOT_RUNNING', async () => {
    const wrong = new CoreClient({ baseUrl: server.url, token: 'nope' })
    await expect(wrong.health()).rejects.toMatchObject({ code: 'UNAUTHORIZED' })
    const gone = new CoreClient({ baseUrl: 'http://127.0.0.1:1', token: TOKEN })
    await expect(gone.health()).rejects.toMatchObject({
      code: 'CORE_NOT_RUNNING',
      message: expect.stringContaining('Cannot reach') as unknown as string,
    })
  })

  it('rethrows the code the core sent for a failed load', async () => {
    loadFailure = Object.assign(new Error('Model not installed'), { code: 'MODEL_NOT_FOUND' })
    await expect(client.loadModel('llamacpp-upstream', 'ghost')).rejects.toMatchObject({
      code: 'MODEL_NOT_FOUND',
      message: 'Model not installed',
    })
  })
})

describe('sessions and public server', () => {
  it('loads, lists and unloads through the control API', async () => {
    const session = await client.loadModel('llamacpp-upstream', 'Owner/Repo-GGUF', { is_embedding: false })
    expect(session).toMatchObject({ model_id: 'Owner/Repo-GGUF', port: 3456 })
    expect((await client.sessions()).sessions.map((s) => s.model_id)).toEqual(['Owner/Repo-GGUF'])
    expect(await client.unloadModel('llamacpp-upstream', 'Owner/Repo-GGUF')).toEqual({ success: true })
    expect((await client.sessions()).sessions).toEqual([])
  })

  it('starts, reads and stops the public listener', async () => {
    expect(await client.serverStatus()).toMatchObject({ running: false })
    expect(await client.startServer({ host: '127.0.0.1', port: 8081, api_key: 'k' })).toMatchObject({
      running: true,
      port: 8081,
    })
    expect(await client.stopServer()).toMatchObject({ running: false })
  })

  it('replaces and reads the provider selected for each model id', async () => {
    const models = [{ model: 'qwen', provider: 'llamacpp-upstream' }]
    expect(await client.setServerSelection(models)).toEqual({ models })
    expect(await client.serverSelection()).toEqual({ models })
  })

  it('replaces the extra client keys and answers only their count', async () => {
    const keys = ['device-key-aaaaaaaaaaaa', 'device-key-bbbbbbbbbbbb']
    expect(await client.setServerClientKeys(keys)).toEqual({ count: 2 })
    expect(clientKeys).toEqual(keys)
    await expect(client.setServerClientKeys(['short'])).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' })
    expect(clientKeys).toEqual(keys)
  })

  it('asks the core to shut down', async () => {
    expect(await client.shutdown({ force: true })).toMatchObject({ ok: true })
    await new Promise((r) => setTimeout(r, 50))
    expect(shutdowns).toBe(1)
  })
})

describe('event stream', () => {
  it('parses frames into typed messages and stops on abort', async () => {
    const seen: Array<{ event: string; id: string }> = []
    const controller = new AbortController()
    // Subscribing with the current cursor removes the race between "the stream is open" and "the
    // event happened": anything after the cursor is replayed, anything later arrives live.
    const cursor = emitter.cursor()
    const streaming = client.events((message) => seen.push({ event: message.event, id: message.id }), {
      cursor,
      signal: controller.signal,
    })
    emitter.emit('server:started', { host: '127.0.0.1', port: 1337 })
    await waitFor(() => seen.length > 0)
    expect(seen[0]).toMatchObject({ event: 'server:started', id: 'client-test-instance:1' })
    controller.abort()
    await expect(streaming).rejects.toThrow()
  })

  it('replays from a cursor and reports a resync for a foreign one', async () => {
    emitter.emit('server:started', { host: '127.0.0.1', port: 1337 })
    emitter.emit('server:stopped', {})
    const replayed: string[] = []
    const first = new AbortController()
    void client
      .events((m) => replayed.push(m.event), { cursor: 'client-test-instance:1', signal: first.signal })
      .catch(() => {})
    await waitFor(() => replayed.length > 0)
    expect(replayed).toEqual(['server:stopped'])
    first.abort()

    const resync: string[] = []
    const second = new AbortController()
    void client
      .events((m) => resync.push(m.event), { cursor: 'other-instance:9', signal: second.signal })
      .catch(() => {})
    await waitFor(() => resync.length > 0)
    expect(resync).toEqual(['resync'])
    second.abort()
  })
})

async function waitFor(predicate: () => boolean, timeoutMs = 3000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error('condition not met in time')
    await new Promise((r) => setTimeout(r, 20))
  }
}

describe('cloud providers and the ChatGPT subscription', () => {
  it('registers, lists and removes a cloud provider without ever reading a key back', async () => {
    expect(
      await client.setCloudProvider('openai', {
        api_key: 'sk',
        base_url: 'https://api.openai.com/v1',
        models: ['gpt-4o'],
      })
    ).toEqual({
      provider: 'openai',
      base_url: 'https://api.openai.com/v1',
      custom_headers: [],
      models: ['gpt-4o'],
      has_api_key: true,
    })
    expect(await client.cloudProviders()).toEqual({ providers: [] })
    expect(await client.removeCloudProvider('open/ai')).toEqual({ removed: true })
  })

  it('walks a sign-in through start, wait and cancel, and reads status, models and logout', async () => {
    expect(await client.chatgptStatus()).toMatchObject({ connected: false })
    expect(await client.chatgptStartLogin()).toEqual({ authorize_url: 'https://auth.example/authorize' })
    expect(await client.chatgptWaitLogin()).toMatchObject({ connected: true, email: 'u@example.test' })
    expect(await client.chatgptCancelLogin()).toEqual({ cancelled: true })
    expect(await client.chatgptModels()).toEqual({ models: [] })
    expect(await client.chatgptLogout()).toMatchObject({ connected: false })
  })
})

describe('remote media', () => {
  it("reads the catalog and a provider's models of one kind", async () => {
    expect(await client.mediaCatalog()).toEqual({
      catalog_version: 1,
      origin: 'baseline',
      dialects: {},
      providers: {},
    })
    expect(await client.mediaProviderModels('open/router', 'video')).toEqual({
      provider: 'open/router',
      kind: 'video',
      api: null,
      models: [],
      live: false,
    })
  })
})

describe('inspector gate', () => {
  it('tells the core when the API screen starts and stops watching', async () => {
    expect(await client.setInspecting(true)).toEqual({ enabled: true })
    expect(inspecting).toBe(true)
    await client.setInspecting(false)
    expect(inspecting).toBe(false)
  })
})

describe('disk space', () => {
  it('asks for the data folder by default, for a path when given one, and passes an unknown through', async () => {
    expect(await client.availableDiskSpace()).toBe(42)
    expect(await client.availableDiskSpace('/data/diffusion/models')).toBeNull()
  })
})

describe('remote access', () => {
  it('refuses without a server with the reason the app parses, then starts, reads and stops the tunnel', async () => {
    await expect(client.startRemoteAccess()).rejects.toMatchObject({
      code: 'REMOTE_ACCESS_SERVER_STOPPED',
      details: 'server_stopped',
    })
    await client.startServer({ port: 0 })
    expect(await client.startRemoteAccess()).toMatchObject({ state: 'starting', canStop: true })
    expect((await client.remoteAccessStatus()).state).toBe('starting')
    expect(await client.stopRemoteAccess()).toMatchObject({ state: 'off', canStart: true })
  })
})

describe('LAN addresses', () => {
  it('lists what a device on the network can dial', async () => {
    expect(await client.lanAddresses()).toEqual(['192.168.1.5'])
  })
})

describe('load cancellation', () => {
  it('reports whether a load was pending, for a model id with slashes', async () => {
    expect(await client.cancelModelLoad('llamacpp-upstream', 'Owner/Loading-GGUF')).toBe(true)
    expect(await client.cancelModelLoad('llamacpp-upstream', 'Owner/Idle-GGUF')).toBe(false)
  })
})

describe('context measure and compaction', () => {
  const messages = [
    { role: 'user', content: 'a' },
    { role: 'assistant', content: 'b' },
    { role: 'user', content: 'c' },
  ]

  it('measures a chat against its session and compacts it, for a model id with slashes', async () => {
    expect(await client.measureContext('llamacpp-upstream', 'Owner/Repo-GGUF', { messages })).toEqual({
      promptTokens: 30,
      exact: true,
      windowTokens: 8192,
      resize: 'reload',
      supportsPromptProgress: true,
    })
    const compacted = await client.compactHistory('llamacpp-upstream', 'Owner/Repo-GGUF', { messages })
    expect(compacted).toMatchObject({ summary: 'earlier turns', keepFrom: 2, summarizedCount: 2 })
    expect(applyCompaction(messages, compacted)).toEqual([
      { role: 'system', content: summaryBlock('earlier turns') },
      { role: 'user', content: 'c' },
    ])
  })

  it('reports a model nothing serves with the core’s code', async () => {
    await expect(client.compactHistory('llamacpp-upstream', 'gone', { messages })).rejects.toMatchObject({
      code: 'MODEL_NOT_LOADED',
    })
  })
})

describe('recreate', () => {
  it('asks the core to restart a poisoned engine and reports a model it does not hold', async () => {
    expect(await client.recreateSession('llamacpp-upstream', 'Owner/Repo-GGUF')).toEqual({ ok: true })
    expect(await client.recreateSession('llamacpp-upstream', 'gone')).toEqual({
      ok: false,
      reason: 'not-loaded',
    })
  })
})

describe('audio generation', () => {
  it('drives the operations, unwrapping the lists and the lookups', async () => {
    audioCalls.length = 0
    expect((await client.audioStatus()).outputDir).toBe('/tmp/data/audios')
    expect((await client.configureAudio({ idleUnloadSecs: 0 })).idleUnloadSecs).toBe(0)
    expect((await client.setAudioOutputDir('/sounds')).outputDir).toBe('/sounds')
    expect((await client.listAudioModelFiles()).map((f) => f.relativePath)).toEqual(['kokoro/k.gguf'])
    await client.deleteAudioModelFile('kokoro/k.gguf')
    const loaded = await client.loadAudioModel({
      modelId: 'kokoro-82m:q8_0',
      displayName: 'Kokoro 82M',
      mode: 'speech',
      file: 'kokoro/k.gguf',
      family: 'kokoro_tts',
      task: 'tts',
    })
    expect(loaded.pid).toBe(778)
    expect((await client.audioCapabilities()).voices).toEqual(['af_heart'])
    await client.touchAudioIdle()
    const job = await client.generateAudio('speech', { text: 'hello', voice: 'af_heart' })
    expect(job).toMatchObject({ id: 'ajob-1', mode: 'speech', request: { text: 'hello', voice: 'af_heart' } })
    expect((await client.audioJob(job.id))?.state).toBe('queued')
    expect(await client.audioJob('gone/with/slashes')).toBeNull()
    expect(await client.cancelAudioJob(job.id)).toEqual({ cancelled: true, serverStopped: true })
    const page = await client.audioGallery({ offset: 0, limit: 20 })
    expect(page.items[0]?.recipe.engine.kind).toBe('audio-cpp')
    await client.deleteAudioGalleryItem(page.items[0]?.id as string)
    await client.unloadAudioModel()
    expect(audioCalls).toEqual([
      'audio config {"idleUnloadSecs":0}',
      'audio setOutputDir /sounds',
      'audio deleteModelFile kokoro/k.gguf',
      'audio loadModel kokoro-82m:q8_0 speech',
      'audio touchIdle',
      'audio generate speech hello',
      'audio cancelJob ajob-1',
      'audio gallery {"offset":0,"limit":20}',
      `audio deleteGalleryItem ${page.items[0]?.id}`,
      'audio unloadModel',
    ])
  })

  it('surfaces a refusal with the audio code', async () => {
    await expect(
      client.generateAudio('lullabies' as unknown as 'speech', { text: 'hello' })
    ).rejects.toMatchObject({
      code: 'INVALID_REQUEST',
      details: 'mode: expected one of speech, music, effects',
    })
    await expect(client.loadAudioModel({} as never)).rejects.toMatchObject({ code: 'INVALID_REQUEST' })
  })
})

describe('image generation', () => {
  it('drives the operations, unwrapping the lists and the lookups', async () => {
    diffusionCalls.length = 0
    expect((await client.configureDiffusion({ dataFolder: '/tmp/data', idleUnloadSecs: 0 })).configured).toBe(
      true
    )
    expect((await client.diffusionStatus()).outputDir).toBe('/tmp/data/images')
    expect((await client.setDiffusionOutputDir('/pics')).outputDir).toBe('/pics')
    expect((await client.listDiffusionModelFiles()).map((f) => f.relativePath)).toEqual(['z-image/z.gguf'])
    await client.deleteDiffusionModelFile('/m/z.gguf')
    const loaded = await client.loadDiffusionModel({
      modelId: 'z-image:q4_k_m',
      family: 'z-image',
      modality: 'image',
      displayName: 'Z-Image Turbo',
      files: { diffusionModel: '/m/z.gguf' },
      defaults: { steps: 8, cfgScale: 1, width: 1024, height: 1024 },
      ranges: { steps: [1, 50], dims: [256, 2048], dimMultiple: 16 },
      offload: 'none',
    })
    expect(loaded.pid).toBe(777)
    expect((await client.diffusionCapabilities()).maxBatch).toBe(4)
    await client.touchDiffusionIdle()
    const { jobId } = await client.generateImage({
      prompt: 'a cat',
      width: 512,
      height: 512,
      steps: 8,
      cfgScale: 1,
      batchSize: 1,
    })
    expect(jobId).toBe('job-1')
    expect((await client.diffusionJob(jobId))?.state).toBe('queued')
    expect(await client.diffusionJob('gone/with/slashes')).toBeNull()
    expect(await client.cancelImageJob(jobId)).toEqual({ cancelled: true, serverStopped: false })
    const page = await client.listGallery({ offset: 0, limit: 40 })
    expect(page.total).toBe(1)
    await client.listGallery({ offset: 40, limit: 40, includeArchived: true })
    const item = page.items[0]
    expect((await client.galleryItem(item?.id as string))?.recipe.prompt).toBe('a cat')
    expect(await client.galleryItem('nope')).toBeNull()
    expect((await client.setGalleryFlags(item?.id as string, { archived: true })).archived).toBe(true)
    await client.exportGalleryItem(item?.id as string, '/out/a.png')
    await client.deleteGalleryItems([item?.id as string])
    await client.unloadDiffusionModel()
    expect(diffusionCalls).toEqual([
      'diffusion configure {"dataFolder":"/tmp/data","idleUnloadSecs":0}',
      'diffusion setOutputDir /pics',
      'diffusion deleteModelFile /m/z.gguf',
      'diffusion loadModel z-image:q4_k_m',
      'diffusion touchIdle',
      'diffusion generate a cat 512x512',
      'diffusion cancelJob job-1',
      'diffusion listGallery {"offset":0,"limit":40}',
      'diffusion listGallery {"offset":40,"limit":40,"includeArchived":true}',
      `diffusion setGalleryFlags ${item?.id} {"archived":true}`,
      `diffusion exportGalleryItem ${item?.id} /out/a.png`,
      `diffusion deleteGalleryItems ${item?.id}`,
      'diffusion unloadModel',
    ])
  })

  it('surfaces a refusal with the diffusion code', async () => {
    await expect(client.setDiffusionOutputDir(7 as unknown as string)).rejects.toMatchObject({
      code: 'INVALID_REQUEST',
      details: 'path: expected a string',
    })
  })

  it('drives the video operations, unwrapping the lookups', async () => {
    diffusionCalls.length = 0
    expect((await client.diffusionVideoCapabilities()).fps).toBe(24)
    const { jobId } = await client.generateVideo({
      prompt: 'a cat walking',
      width: 768,
      height: 512,
      frames: 25,
      steps: 8,
      cfgScale: 1,
    })
    expect(jobId).toBe('vjob-1')
    expect(
      await client.estimateVideo({ prompt: 'a cat walking', width: 768, height: 512, steps: 8, cfgScale: 1 })
    ).toMatchObject({ memory: { verdict: 'fits', pool: 'unified' }, seconds: { low: 160, high: 640 } })
    expect((await client.videoJob(jobId))?.state).toBe('queued')
    expect(await client.videoJob('gone/with/slashes')).toBeNull()
    expect(await client.cancelVideoJob(jobId)).toEqual({ cancelled: true, serverStopped: false })
    const page = await client.listVideoGallery({ offset: 0, limit: 40, includeArchived: true })
    expect(page.total).toBe(1)
    const item = page.items[0]
    expect((await client.videoGalleryItem(item?.id as string))?.recipe.prompt).toBe('a cat walking')
    expect(await client.videoGalleryItem('nope')).toBeNull()
    expect((await client.setVideoGalleryFlags(item?.id as string, { archived: true })).archived).toBe(true)
    await client.exportVideoGalleryItem(item?.id as string, '/out/a.webm')
    expect((await client.setVideoPoster(item?.id as string, 'iVBORw0KGgo=')).posterPath).toBe(
      `/tmp/data/videos/${item?.id}.thumb.png`
    )
    await client.deleteVideoGalleryItems([item?.id as string])
    expect(diffusionCalls).toEqual([
      'diffusion generateVideo a cat walking 768x512x25',
      'diffusion estimateVideo 768x512xdefault',
      'diffusion cancelVideoJob vjob-1',
      'diffusion listVideoGallery {"offset":0,"limit":40,"includeArchived":true}',
      `diffusion setVideoGalleryFlags ${item?.id} {"archived":true}`,
      `diffusion exportVideoGalleryItem ${item?.id} /out/a.webm`,
      `diffusion setVideoPoster ${item?.id} 12`,
      `diffusion deleteVideoGalleryItems ${item?.id}`,
    ])
  })
})

describe('hardware', () => {
  it('reads the probe, refreshes it, and puts an override in front of it', async () => {
    const info = await client.hardwareInfo()
    expect(info).toEqual({
      info: HARNESS_SYSTEM_INFO,
      source: 'probe',
      probed_at: 4242,
      warnings: ['canned'],
    })
    expect((await client.refreshHardware()).source).toBe('probe')

    expect(await client.hardwareOverride()).toEqual({ override: null })
    const gpus = [
      { vendor: 'AMD', total_memory: 24_576, vulkan_info: { device_id: 0x744c, device_type: 'DiscreteGpu' } },
    ]
    const set = await client.setHardwareOverride({ gpus, cpu_extensions: ['AVX2'], source: 'client-test' })
    expect(set.override).toMatchObject({
      gpus,
      cpu_extensions: ['avx2'],
      source: 'client-test',
      received_at: 4242,
    })
    expect(await client.hardwareOverride()).toEqual({ override: set.override })
    const overridden = await client.hardwareInfo()
    expect(overridden.source).toBe('override')
    expect(overridden.info.gpus.map((g) => g.vendor)).toEqual(['AMD'])
    expect(overridden.info.cpu.extensions).toEqual(['avx2'])

    await expect(client.setHardwareOverride({ cpu_extensions: ['avx'] })).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })
    expect(await client.clearHardwareOverride()).toEqual({ cleared: true })
    expect(await client.clearHardwareOverride()).toEqual({ cleared: false })
    expect((await client.hardwareInfo()).source).toBe('probe')
  })
})

describe('backend advisor', () => {
  it('asks the three advisor questions with POST bodies', async () => {
    const catalog = await client.backendCatalog('llamacpp-upstream', { force: true })
    expect(catalog.provider).toBe('llamacpp-upstream')
    expect(catalog.recommended).toBe('b99999/win-cpu-x64')

    const rec = await client.recommendBackend('llamacpp', {
      mode: 'recheck',
      current_backend: 'b10405/windows-x64-cpu',
    })
    expect(rec.outcome).toBe('recommend')
    expect(rec.recommendation?.currentBackend).toBe('b10405/windows-x64-cpu')

    const updates = await client.checkBackendUpdates('llamacpp-upstream', { current: 'b1/win-cpu-x64' })
    expect(updates).toMatchObject({
      current: 'b1/win-cpu-x64',
      update_needed: true,
      offer: 'b99999/win-cpu-x64',
    })

    await expect(client.backendCatalog('mlx' as 'llamacpp', {})).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })
  })

  // Change close-cli-core-gaps, task 2.3: the file's requirements travel in the body as given.
  it('sends requires and min_build in the PrismML catalog body and surfaces BACKEND_BUILD_UNAVAILABLE', async () => {
    catalogBodies.length = 0
    await client.backendCatalog('atomic-prism', { requires: ['pq2_0'] })
    await expect(
      client.backendCatalog('atomic-prism', { requires: ['pq2_0'], min_build: 99_999 })
    ).rejects.toMatchObject({ code: 'BACKEND_BUILD_UNAVAILABLE' })
    expect(catalogBodies).toEqual([
      ['atomic-prism', { requires: ['pq2_0'] }],
      ['atomic-prism', { requires: ['pq2_0'], min_build: 99_999 }],
    ])
  })
})

describe('engine builds', () => {
  it('reads the catalog and the update check, installs under a task id and removes a build', async () => {
    expect(await client.engineBuildCatalog('mlx', { force: true })).toMatchObject({
      engine: 'mlx',
      host_backend_id: 'macos-arm64',
    })
    expect(await client.checkEngineBuildUpdates('sd-cpp')).toEqual({
      update_needed: false,
      current: null,
      target: null,
    })
    expect(await client.installEngineBuild('sd-cpp', { task_id: 'task-1' })).toMatchObject({
      installed: true,
    })
    expect(await client.removeEngineBuild('sd-cpp', 'master-900-aaaaaaa', 'macos-arm64')).toEqual({
      removed: true,
    })
    expect(engineBuildCalls).toEqual([
      'engine-builds catalog mlx {"force":true}',
      'engine-builds updates sd-cpp {}',
      'engine-builds install sd-cpp {"task_id":"task-1"}',
      'engine-builds remove sd-cpp master-900-aaaaaaa macos-arm64',
    ])
    await expect(client.installEngineBuild('mlx', { task_id: '' })).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })
  })
})

describe('foundry local accelerators (task 6.4)', () => {
  it('reads the last probe, probes again when forced, and prepares', async () => {
    expect(await client.foundryLocalAccelerators()).toMatchObject({
      probed_at: 1,
      build: 'v2.1.0/macos-arm64',
    })
    expect(await client.foundryLocalAccelerators({ force: true })).toMatchObject({ probed_at: 2 })
    expect(await client.prepareFoundryLocalAccelerators()).toEqual({
      accelerators: [{ name: 'WebGpuExecutionProvider', prepared: true }],
    })
    expect(await client.prepareFoundryLocalAccelerators({ accelerators: ['CUDAExecutionProvider'] })).toEqual(
      { accelerators: [{ name: 'CUDAExecutionProvider', prepared: true }] }
    )
  })
})

describe('litert-lm accelerator and check (tasks 6.4–6.5)', () => {
  it('reads what is offered, prepares through a proxy, and checks a variant', async () => {
    expect(await client.liteRtLmAccelerators()).toMatchObject({ npu: 'intel-lnl', build: '0.18.1/win-x64' })
    expect(await client.prepareLiteRtLmAccelerators()).toEqual({
      accelerators: [{ name: 'openvino', prepared: true }],
    })
    expect(
      await client.prepareLiteRtLmAccelerators({
        accelerators: ['openvino'],
        proxy: { url: 'http://p:3128' },
      })
    ).toEqual({ accelerators: [{ name: 'openvino', prepared: true }] })
    expect(await client.checkLiteRtLmModel({ backend: 'npu', npu: 'intel-lnl' })).toEqual({
      verdict: 'ok',
      reason: null,
      echo: { backend: 'npu', npu: 'intel-lnl' },
    })
  })
})

describe('engines', () => {
  it('reads the versions, updates, activates and deletes a build, a managed variant encoded', async () => {
    expect(await client.engineVersions({ force: true, app_version: '2.1.0' })).toMatchObject({
      engines: [{ engine: 'llamacpp-upstream' }],
    })
    expect(
      await client.updateEngine('llamacpp-upstream', { task_id: 'engine-update-llamacpp-upstream-b11500' })
    ).toMatchObject({ updated: true })
    expect(await client.updateEngine('vllm', { request_id: 'upd-1' })).toEqual({ operation_id: 'op-1' })
    expect(await client.activateEngineBuild('llamacpp', 'b9100-1.7.0', 'win-cuda-12-x64')).toEqual({
      activated: true,
      active: { version: 'b9100-1.7.0', variant: 'win-cuda-12-x64' },
    })
    expect(await client.deleteEngineBuild('llamacpp', 'b9000-1.6.0', 'win-cuda-12-x64')).toEqual({
      removed: true,
    })
    expect(
      await client.deleteEngineBuild('vllm', 'vllm-0.31.0-r1', 'linux/amd64', { retain_models: false })
    ).toEqual({ operation_id: 'op-2' })
    expect(engineCalls).toEqual([
      'engines versions {"force":true,"app_version":"2.1.0"}',
      'engines update llamacpp-upstream {"task_id":"engine-update-llamacpp-upstream-b11500"}',
      'engines update vllm {"request_id":"upd-1"}',
      'engines activate llamacpp b9100-1.7.0 win-cuda-12-x64',
      'engines remove llamacpp b9000-1.6.0 win-cuda-12-x64 {}',
      'engines remove vllm vllm-0.31.0-r1 linux/amd64 {"retainModels":false}',
    ])
    await expect(
      client.updateEngine('sd-cpp', { task_id: 't', target: { variant: 'x' } })
    ).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })
  })
})

describe('request', () => {
  it('reaches any control route with the same auth and error mapping as the named methods', async () => {
    const health = await client.request<{ ok: true; instance_id: string }>('GET', '/health')
    expect(health.ok).toBe(true)
    expect(health.instance_id).toBe('client-test-instance')
    await expect(client.request('GET', '/no-such-route')).rejects.toBeInstanceOf(AtomicCoreError)
  })
})

describe('model compatibility', () => {
  it('drives compatibility before and after download and the families', async () => {
    compatibilityCalls.length = 0
    expect((await client.modelCompatibility({ repo: 'o/r', file: 'f.gguf' })).outcome).toBe('engine_required')
    await client.modelCompatibility({ model_id: 'o/m', provider: 'atomic-prism' })
    expect(await client.prismFamilies()).toEqual({ rules_version: 2, families: [] })
    expect(compatibilityCalls).toEqual(['compatibility:o/r', 'compatibility:o/m', 'families'])
  })

  it('has no model setup methods, and the snapshot has typed engine downloads and no model_setups', async () => {
    for (const method of [
      'modelSetupPlan',
      'startModelSetup',
      'modelSetups',
      'modelSetup',
      'cancelModelSetup',
      'resumeModelSetup',
    ]) {
      expect(method in client).toBe(false)
    }
    const snapshot = await client.snapshot()
    expect(snapshot).not.toHaveProperty('model_setups')
    const downloads: DownloadProgress[] = snapshot.downloads
    expect(downloads).toEqual([ENGINE_DOWNLOAD])
  })
})

describe('managed environments (task 2.6)', () => {
  it('drives probe, begin, get, resume, the host-step receipt and cancel, and reads the snapshot fields', async () => {
    environmentCalls.length = 0
    const target = OPERATION.target
    expect((await client.environments())[0]?.environment_id).toBe('default')
    expect(
      (await client.probeEnvironment({ descriptor_id: 'tensorrt-llm-1.2.1-r1', target })).plan_digest
    ).toBe(OPERATION.plan_digest)
    const begun = await client.beginEnvironmentOperation('default', {
      request_id: 'req-1',
      target,
      kind: 'setup',
      descriptor_id: 'tensorrt-llm-1.2.1-r1',
    })
    expect(begun.operation_id).toBe('op-1')
    expect((await client.environmentOperation('op-1')).revision).toBe(3)
    const resumed = await client.resumeEnvironmentOperation('op-1', {
      expected_revision: 3,
      approved_plan_digest: OPERATION.plan_digest as `sha256:${string}`,
    })
    expect(resumed.phase).toBe('checking')
    const receipted = await client.reportHostStep('op-1', {
      step_id: 'step-1',
      nonce: 'nonce-1',
      expected_operation_revision: 4,
      recipe_digest: OPERATION.plan_digest as `sha256:${string}`,
      parameters_digest: OPERATION.plan_digest as `sha256:${string}`,
      outcome: 'completed',
      receipt_id: 'receipt-1',
    })
    expect(receipted.phase).toBe('preparing-environment')
    expect((await client.cancelEnvironmentOperation('op-1')).phase).toBe('cancelled')
    expect(await client.managedModelLocation()).toEqual({
      root: '/data/managed-models',
      free_bytes: 123,
    })
    // The id travels as it is: a nested id keeps its slash, nothing is percent-encoded for it.
    expect(await client.deleteManagedModel('Qwen/Qwen3.5-2B')).toEqual({
      model_id: 'Qwen/Qwen3.5-2B',
      was_loaded: false,
      freed_bytes: 7,
      engine_caches_removed: 0,
    })
    const descriptor = await client.environmentDescriptor('tensorrt-llm-1.2.1-r1')
    expect(descriptor).toMatchObject({ descriptor_id: 'tensorrt-llm-1.2.1-r1', notices: ['NVIDIA terms'] })
    expect(environmentCalls).toEqual([
      'list',
      'probe:tensorrt-llm-1.2.1-r1',
      'begin:default:req-1',
      'get:op-1',
      `resume:op-1:3:${OPERATION.plan_digest}`,
      'receipt:op-1:completed',
      'cancel:op-1',
      'descriptor:tensorrt-llm-1.2.1-r1',
    ])

    const snapshot = await client.snapshot()
    expect(snapshot.environments?.[0]?.environment_id).toBe('default')
    expect(snapshot.environment_operations?.[0]?.operation_id).toBe('op-1')
  })
})

describe('FastFlowLM client routes', () => {
  it('sends typed model checks and routes operation and maintenance IDs as single segments', async () => {
    const seen: Array<[string, string, unknown]> = []
    const control = new CoreClient({
      baseUrl: 'http://localhost',
      token: 'fixture',
      fetch: async (url, init) => {
        seen.push([
          new URL(String(url)).pathname.slice('/atomic/v1'.length),
          init?.method ?? 'GET',
          init?.body ? (JSON.parse(String(init.body)) as unknown) : null,
        ])
        return Response.json({})
      },
    })
    const id = 'a/b'
    const consent = { expected_revision: 2, approved_plan_digest: 'sha256:abc' } as const
    const receipt = {
      step_id: 'step',
      nonce: 'n',
      expected_operation_revision: 2,
      recipe_digest: 'sha256:a',
      parameters_digest: 'sha256:b',
      outcome: 'completed',
      receipt_id: 'r',
    } as const
    const maintenance = { request_id: 'request', model_id: 'model', kind: 'replace' } as const
    await control.checkFastFlowLmModel({ model_id: 'model' })
    await control.fastFlowLmAccelerators()
    await control.probeFastFlowLm()
    await control.beginFastFlowLmOperation({ request_id: 'request' })
    await control.fastFlowLmOperations()
    await control.fastFlowLmOperation(id)
    await control.consentFastFlowLmOperation(id, consent)
    await control.submitFastFlowLmHostReceipt(id, receipt)
    await control.cancelFastFlowLmOperation(id)
    await control.resumeFastFlowLmOperation(id, 2)
    await control.beginFastFlowLmMaintenance(maintenance)
    await control.listFastFlowLmMaintenance()
    await control.fastFlowLmMaintenance(id)
    await control.completeFastFlowLmMaintenance(id)
    const operations = '/runtimes/fastflowlm/operations'
    const models = '/models/fastflowlm/maintenance'
    expect(seen).toEqual([
      ['/models/fastflowlm/check', 'POST', { model_id: 'model' }],
      ['/runtimes/fastflowlm/accelerators', 'GET', null],
      ['/runtimes/fastflowlm/probe', 'POST', {}],
      [operations, 'POST', { request_id: 'request' }],
      [operations, 'GET', null],
      [operations + '/a%2Fb', 'GET', null],
      [operations + '/a%2Fb/consent', 'POST', consent],
      [operations + '/a%2Fb/host-step-receipt', 'POST', receipt],
      [operations + '/a%2Fb/cancel', 'POST', {}],
      [operations + '/a%2Fb/resume', 'POST', { expected_revision: 2 }],
      [models, 'POST', maintenance],
      [models, 'GET', null],
      [models + '/a%2Fb', 'GET', null],
      [models + '/a%2Fb/complete', 'POST', {}],
    ])
  })
})

it('encodes Splash preparation and maintenance IDs and sends the complete replacement plan', async () => {
  const calls: unknown[] = []
  const control = new CoreClient({
    baseUrl: 'http://localhost',
    token: 'fixture',
    fetch: async (url, init) => {
      calls.push([
        new URL(String(url)).pathname,
        init?.method ?? 'GET',
        init?.body ? JSON.parse(String(init.body)) : null,
      ])
      return Response.json({})
    },
  })
  const id = 'a/b'
  const stage = { candidate_operation_id: 'candidate', model_yml: 'name: Splash' }
  await control.cancelSplashOperation(id)
  await control.splashMaintenance(id)
  await control.planSplashRegistryReplacement(id, 'candidate')
  await control.stageSplashInstall(id, stage)
  const root = '/atomic/v1/models/splash'
  expect(calls).toEqual([
    [`${root}/operations/a%2Fb/cancel`, 'POST', {}],
    [`${root}/maintenance/a%2Fb`, 'GET', null],
    [
      `${root}/maintenance/a%2Fb/plan-replacement`,
      'POST',
      { candidate_operation_id: 'candidate', include_registries: true },
    ],
    [`${root}/maintenance/a%2Fb/stage`, 'POST', stage],
  ])
})

it('allows long Atomic Engine file checks without changing the model load body', async () => {
  const calls: RequestInit[] = []
  const control = new CoreClient({
    baseUrl: 'http://127.0.0.1:1234',
    token: 'test',
    fetch: async (_url, init) => {
      calls.push(init!)
      return Response.json({ session: {}, created: true })
    },
  })
  for (const provider of ['atomic-engine', 'llamacpp-upstream'])
    await control.loadModel(provider, 'Lab/Test', { timeoutSecs: 1800 })
  expect(calls[0]).toMatchObject({ timeout: false, body: '{"timeoutSecs":1800}' })
  expect(calls[1]).not.toHaveProperty('timeout')
})
