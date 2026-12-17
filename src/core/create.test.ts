import { BackendService, UpstreamReleasesCatalogService } from '../backend/index.js'
import { sparkRecipes } from '../runtime/llamacpp/rtx-spark.js'
import { HARNESS_PROBE_INFO } from '../../test/helpers/core-harness.js'

import atomicEngineFixture from '../../test/fixtures/atomic-engine/manifest.json' with { type: 'json' }
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { chmod, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { c as tarCreate } from 'tar'
import { describe, expect, it, vi } from 'vitest'
import qwen3Candidate from '../../test/fixtures/fastflowlm/qwen3-candidate.json' with { type: 'json' }
import strataCatalog from '../../test/fixtures/strata/catalog.json' with { type: 'json' }
import strataManifest from '../../test/fixtures/strata/manifest.json' with { type: 'json' }
import { parseFastFlowLmDescriptor, parseStrataDescriptor } from '../client/index.js'
import { linuxFastFlowLmPci, writeFlmInstallation } from '../../test/helpers/fastflowlm-installation.js'
import { flmRelease } from '../../test/helpers/fastflowlm-manifest.js'
import { launcherArchive } from '../../test/helpers/engine-builds-mirror.js'
import { cores, createCore, data, useCoreHarness } from '../../test/helpers/core-harness.js'
import { makeTmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import {
  CAN_INSTALL_FAKE_BACKEND,
  FAKE_LLAMA_SCRIPT,
  installFakeBackend,
} from '../../test/helpers/fake-backend-pack.js'
import { BPW, bonsaiLikeGguf, buildGguf } from '../../test/helpers/gguf-builder.js'
import { writeFakeSidecarBinary } from '../../test/helpers/fake-sidecar-server.js'
import { CoreClient } from '../client/index.js'
import { AtomicCore, CORE_VERSION } from './index.js'
import { parseStrataManifest } from '../engine-builds/index.js'
import type { BackendOutputSink } from './index.js'
import { inspectLock, readControlToken } from '../lock/index.js'
import type { ErrorReport } from '../telemetry/index.js'
import type { EngineVersionsResponse } from '../contracts/index.js'
import { ExecutionJournal } from '../runtime/container/index.js'
import { isProcessAlive } from '../runtime/index.js'
import { skipTestOnWindows } from '../../test/helpers/platform.js'

/**
 * The tests here build a whole core, several of them with real (fake-engine) child processes. Under the
 * full suite's parallel load some crossed vitest's 5 s default and failed at random (final review
 * T-282), so the whole file gets an explicit, longer per-test timeout.
 */
vi.setConfig({ testTimeout: 20_000 })

useCoreHarness()

describe('managed runtime containers at startup', () => {
  /** A `docker` that has never heard of any container, and logs what it was asked. */
  async function fakeDocker(): Promise<{ path: string; log: string }> {
    const path = join(data.root, 'fake-docker')
    const log = join(data.root, 'fake-docker.log')
    await writeFile(
      path,
      `#!/bin/sh\necho "$*" >> '${log}'\necho "Error: No such container: $5" >&2\nexit 1\n`
    )
    await chmod(path, 0o755)
    return { path, log }
  }
  const orphan = {
    container_id: 'orphan0123',
    engine_id: 'tensorrt-llm',
    image_digest: `sha256:${'d'.repeat(64)}`,
    scope: 'app',
    instance_id: 'previous-core',
    created_at: '2026-09-28T00:00:00.000Z',
  }

  it("reconciles a previous core's journalled containers on Linux before the endpoint is published", async (ctx) => {
    skipTestOnWindows(ctx, 'the fake docker is a shebang script, which Windows cannot execute')
    await (await ExecutionJournal.open(data.layout)).add(orphan)
    const docker = await fakeDocker()
    const core = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'linux',
      dockerPath: docker.path,
    })
    cores.push(core)
    expect((await ExecutionJournal.open(data.layout)).list()).toEqual([])
    expect(await readFile(docker.log, 'utf8')).toContain('container inspect orphan0123')
  })

  it('leaves the journal alone off Linux, and on Linux without a docker CLI', async () => {
    await (await ExecutionJournal.open(data.layout)).add(orphan)
    const docker = await fakeDocker()
    const mac = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'darwin',
      dockerPath: docker.path,
    })
    await mac.shutdown()
    const linux = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'linux',
      dockerPath: null,
    })
    cores.push(linux)
    expect((await ExecutionJournal.open(data.layout)).list()).toEqual([orphan])
  })
})

describe('taking ownership', () => {
  it('starts with backed-up settings and saves the damaged file byte for byte', async () => {
    const options = { ownerScope: 'app', telemetry: false } as const
    const original = await createCore(options)
    await original.settings.update('llamacpp-upstream', { parallel: 8 })
    const settingsPath = data.layout.core.settings
    const saved = await readFile(settingsPath)
    await original.shutdown()
    const damaged = Buffer.concat([Buffer.from('{"partial":'), Buffer.from([0xff])])
    await writeFile(settingsPath, damaged)

    const restored = await createCore(options)

    expect(restored.settings.get('llamacpp-upstream')['parallel']).toBe(8)
    expect(await readFile(settingsPath)).toEqual(saved)
    const archives = (await readdir(data.layout.core.dir)).filter((name) =>
      name.startsWith('settings.json.corrupt-')
    )
    expect(archives).toHaveLength(1)
    expect(await readFile(join(data.layout.core.dir, archives[0]!))).toEqual(damaged)
  })

  it('expires an app owner after its registration vanishes, without changing CLI lifetime', async () => {
    vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] })
    try {
      const app = await AtomicCore.create({ dataFolder: data.root, ownerScope: 'app' })
      cores.push(app)
      const client = new CoreClient({ baseUrl: app.control.url, token: app.controlToken })
      const registration = await client.register()
      expect((await client.handshake('app')).owner_scope).toBe('app')
      await vi.advanceTimersByTimeAsync(5_000)
      await client.unregister(registration.client.id)
      await vi.advanceTimersByTimeAsync(5_000)
      await app.stopped
      expect((await inspectLock(data.layout)).kind).toBe('free')
    } finally {
      vi.useRealTimers()
    }
  })
  it('keeps an app owner whose app went quiet while an image job runs, and retires it after', async () => {
    vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] })
    try {
      const app = await AtomicCore.create({ dataFolder: data.root, ownerScope: 'app' })
      cores.push(app)
      const client = new CoreClient({ baseUrl: app.control.url, token: app.controlToken })
      await client.register()
      await vi.advanceTimersByTimeAsync(5_000)
      // The app stops heartbeating (it is swapping, or it crashed) while the image renders.
      const job = {
        model_id: 'z-image:q3_k_m',
        cards: 'all' as const,
        auxiliary: false,
        state: 'ready' as const,
      }
      const occupancy = vi
        .spyOn(app.diffusion, 'gpuOccupancy')
        .mockReturnValue([{ ...job, busy: 'Z-Image is generating an image' }])
      await vi.advanceTimersByTimeAsync(120_000)
      expect((await inspectLock(data.layout)).kind).toBe('owned')
      expect((await client.health()).instance_id).toBe(app.instanceId)

      // The image is done and still nobody is attached: now it retires.
      occupancy.mockReturnValue([job])
      await vi.advanceTimersByTimeAsync(5_000)
      await app.stopped
      expect((await inspectLock(data.layout)).kind).toBe('free')
    } finally {
      vi.useRealTimers()
    }
  })
  it('does not count time the app owner was not running against its app', async () => {
    vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] })
    try {
      const app = await AtomicCore.create({ dataFolder: data.root, ownerScope: 'app' })
      cores.push(app)
      const client = new CoreClient({ baseUrl: app.control.url, token: app.controlToken })
      const registration = await client.register()
      await vi.advanceTimersByTimeAsync(5_000)
      // The whole process stops for two minutes (swap, sleep): no check runs, no heartbeat lands.
      vi.setSystemTime(Date.now() + 120_000)
      await vi.advanceTimersByTimeAsync(5_000)
      expect(await client.heartbeat(registration.client.id)).toEqual({ ok: true })
      expect((await inspectLock(data.layout)).kind).toBe('owned')
    } finally {
      vi.useRealTimers()
    }
  })
  it('disposes a CLI owner explicitly without an application lease', async () => {
    const core = await createCore()
    await core.dispose()
    expect((await inspectLock(data.layout)).kind).toBe('free')
  })
  it('locks the folder, mints a token, starts control and publishes where it listens', async () => {
    const core = await createCore()
    expect(core.version).toBe(CORE_VERSION)
    expect(core.control.host).toBe('127.0.0.1')
    expect(core.control.port).toBeGreaterThan(0)

    const lock = await inspectLock(data.layout)
    expect(lock).toMatchObject({ kind: 'owned' })
    if (lock.kind !== 'owned') throw new Error('expected an owned lock')
    expect(lock.record).toMatchObject({
      state: 'ready',
      control_host: '127.0.0.1',
      control_port: core.control.port,
      pid: process.pid,
      instance_id: core.instanceId,
    })

    const token = await readControlToken(data.layout)
    expect(token).toBe(core.controlToken)
    const client = new CoreClient({ baseUrl: core.control.url, token })
    expect(await client.health()).toMatchObject({ ok: true, instance_id: core.instanceId })
    expect(core.readyLine()).toMatchObject({
      event: 'core:ready',
      protocol: 2,
      version: CORE_VERSION,
      control_port: core.control.port,
    })
  })

  it('refuses a second owner for the same folder', async () => {
    await createCore()
    await expect(AtomicCore.create({ dataFolder: data.root, controlPort: 0 })).rejects.toMatchObject({
      code: 'CORE_ALREADY_RUNNING',
    })
  })

  it("consumes the tunnel journal the app's 2.0.40 left at the root, sparing what is not a tunnel", async () => {
    // A live process with the recorded start time, as under a reused pid: only the name gives it away.
    const child = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' })
    try {
      await new Promise((resolve) => child.once('spawn', resolve))
      const pid = child.pid as number
      const startedAt = Math.floor(Date.now() / 1000)
      await writeFile(
        data.layout.legacyRemoteAccessTunnel,
        JSON.stringify({ pid, started_at_secs: startedAt })
      )
      const warnings: string[] = []
      const core = await AtomicCore.create({
        dataFolder: data.root,
        controlPort: 0,
        logger: (level, message) => void (level === 'warn' && warnings.push(message)),
      })
      cores.push(core)
      expect(warnings.filter((m) => m.startsWith(`pid ${pid} is no longer our tunnel`))).toHaveLength(1)
      expect(child.exitCode).toBeNull()
      expect(child.signalCode).toBeNull()
      await expect(readFile(data.layout.legacyRemoteAccessTunnel)).rejects.toMatchObject({ code: 'ENOENT' })
    } finally {
      child.kill('SIGKILL')
    }
  }, 20_000)

  it('checks a downloaded model by its id through the owner, and refuses an id under a provider it does not have', async () => {
    const core = await createCore()
    await data.writeModel('demo')
    const check = (body: unknown) =>
      fetch(`${core.control.url}/atomic/v1/models/compatibility`, {
        method: 'POST',
        headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
        body: JSON.stringify(body),
      })
    const onDisk = await check({ model_id: 'demo', provider: 'llamacpp-upstream' })
    expect(onDisk.status).toBe(200)
    expect(await onDisk.json()).toHaveProperty('outcome')
    const unknown = await check({ model_id: 'demo', provider: 'not-a-provider' })
    expect(unknown.status).toBe(404)
    expect(await unknown.json()).toMatchObject({ error: { code: 'PROVIDER_NOT_FOUND' } })
  })

  it('removes the model setup records an older core left, resumes none and keeps the partial model files', async () => {
    const setups = join(data.layout.core.dir, 'prism-setups')
    await mkdir(setups, { recursive: true })
    await writeFile(
      join(setups, 's1.json'),
      JSON.stringify({ setup_id: 's1', stage: 'interrupted', plan: { model_id: 'o/Bonsai' } })
    )
    const modelDir = join(data.layout.provider('atomic-prism').modelsDir, 'o', 'Bonsai')
    await mkdir(modelDir, { recursive: true })
    await writeFile(join(modelDir, 'Bonsai.gguf.tmp'), 'partial')
    await writeFile(join(modelDir, 'Bonsai.gguf.url'), 'http://hub.test/o/Bonsai/resolve/main/Bonsai.gguf')
    const fetchImpl = vi.fn(
      async (_input: string | URL | Request) => new Response('not found', { status: 404 })
    ) as unknown as typeof fetch

    const core = await createCore({ fetch: fetchImpl })

    await expect(readdir(setups)).rejects.toMatchObject({ code: 'ENOENT' })
    expect(await readFile(join(modelDir, 'Bonsai.gguf.tmp'), 'utf8')).toBe('partial')
    expect(await readFile(join(modelDir, 'Bonsai.gguf.url'), 'utf8')).toContain('hub.test')
    const asked = vi
      .mocked(fetchImpl)
      .mock.calls.map(([input]) => String(input instanceof Request ? input.url : input))
    expect(asked.filter((url) => url.includes('hub.test') || url.includes('huggingface'))).toEqual([])
    const records = core.events.replayAfter(0)
    expect(records).toBeDefined()
    expect(records!.map((record) => record.name).filter((name) => name.startsWith('download:'))).toEqual([])
  })

  it('creates the settings file and reads models from the shared folder', async () => {
    const core = await createCore()
    await data.writeModel('demo')
    await data.writeModel('embed', { embedding: true })
    expect((await core.registry().listChatModels()).map((m) => m.id)).toEqual(['demo'])
    expect(
      JSON.parse(await readFile(data.layout.core.settings, 'utf8')) as { version: number }
    ).toMatchObject({
      version: 1,
    })
  })

  it('rejects an unknown provider by name', async () => {
    // A glibc 2.39 x64 host, wherever the test runs, so Foundry Local's platform rule holds.
    const core = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'linux',
      foundryLocalHost: { arch: 'x64', osRelease: '6.8.0', glibcVersion: '2.39' },
    })
    cores.push(core)
    expect(() => core.runtime('mlx')).toThrow(/Unknown provider/)
    expect(() => core.registry('mlx')).toThrow(/Unknown provider/)
    expect(core.llamacpp('llamacpp')).toBe(core.runtime('llamacpp'))
    expect(() => core.runtime('ollama' as never)).toThrow(
      expect.objectContaining({
        details:
          'available: llamacpp-upstream, llamacpp, atomic-prism, foundry-local, litert-lm, fastflowlm, atomic-engine, strata, tensorrt-llm, vllm, sglang',
      })
    )
  })

  it('offers MLX and Foundation Models on macOS only, and answers FM availability over control', async () => {
    const linux = await AtomicCore.create({ dataFolder: data.root, controlPort: 0, platform: 'linux' })
    expect(() => linux.runtime('foundation-models')).toThrow(/Unknown provider/)
    const call = (core: AtomicCore) =>
      fetch(`${core.control.url}/atomic/v1/runtimes/foundation-models/availability`, {
        headers: { authorization: `Bearer ${core.controlToken}` },
      }).then((r) => r.json())
    expect(await call(linux)).toEqual({ status: 'unavailable' })
    await linux.shutdown()

    const mac = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'darwin',
      resourcesDir: join(data.root, 'no-resources'),
    })
    cores.push(mac)
    expect(mac.runtime('foundation-models')).toBeDefined()
    expect(mac.runtime('mlx')).toBeDefined()
    expect(mac.registry('mlx').modelsDir).toBe(join(data.root, 'mlx', 'models'))
    expect(() => mac.llamacpp('foundation-models' as never)).toThrow(/Unknown provider/)
    expect(await call(mac)).toEqual({ status: 'binaryNotFound' })
  })

  it('offers tensorrt-llm on Linux only; elsewhere its routes answer PROVIDER_NOT_FOUND, not a transport error', async () => {
    const call = (core: AtomicCore, path: string, method = 'GET') =>
      fetch(`${core.control.url}/atomic/v1${path}`, {
        method,
        headers: { authorization: `Bearer ${core.controlToken}` },
      }).then(async (r) => ({ status: r.status, body: (await r.json()) as Record<string, unknown> }))

    const linux = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'linux',
      dockerPath: null,
    })
    expect(linux.runtime('tensorrt-llm')).toBeDefined()
    // vLLM is a managed engine of the same registry (change add-vllm-runtime, task 3.4).
    expect(linux.runtime('vllm')).toBeDefined()
    expect(await call(linux, '/models/vllm/m/load', 'POST')).toMatchObject({
      body: { error: { code: 'MANAGED_ADAPTER_UNAVAILABLE' } },
    })
    expect(await call(linux, '/models/vllm/m/capabilities')).toMatchObject({
      status: 200,
      body: { modelId: 'm', tools: false, vision: false },
    })
    // SGLang too (change add-sglang-runtime, task 2.4): "Загрузка без готовой установки".
    expect(linux.runtime('sglang')).toBeDefined()
    expect(await call(linux, '/models/sglang/m/load', 'POST')).toMatchObject({
      body: { error: { code: 'MANAGED_ADAPTER_UNAVAILABLE' } },
    })
    expect(await call(linux, '/models/sglang/m/capabilities')).toMatchObject({
      status: 200,
      body: { modelId: 'm', tools: false, vision: false },
    })
    // No docker CLI on this "Linux": the load is refused before anything else is asked of the machine.
    expect(await call(linux, '/models/tensorrt-llm/m/load', 'POST')).toMatchObject({
      body: { error: { code: 'MANAGED_ADAPTER_UNAVAILABLE' } },
    })
    expect(await call(linux, '/models/tensorrt-llm/m/capabilities')).toMatchObject({
      status: 200,
      body: { modelId: 'm', tools: false, embeddings: false },
    })
    expect(await call(linux, '/models/tensorrt-llm/m/logs')).toEqual({
      status: 200,
      body: { model_id: 'm', source: null, log_tail: '' },
    })
    expect(await call(linux, '/models/llamacpp-upstream/m/logs')).toMatchObject({
      status: 400,
      body: { error: { code: 'INVALID_ARGUMENT' } },
    })
    await linux.shutdown()

    const mac = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'darwin',
      resourcesDir: join(data.root, 'no-resources'),
    })
    cores.push(mac)
    expect(() => mac.runtime('tensorrt-llm')).toThrow(/Unknown provider/)
    expect(() => mac.runtime('vllm')).toThrow(/Unknown provider/)
    expect(() => mac.runtime('sglang')).toThrow(/Unknown provider/)
    for (const [path, method] of [
      ['/models/tensorrt-llm/m/load', 'POST'],
      ['/models/tensorrt-llm/m/unload', 'POST'],
      ['/models/tensorrt-llm/m/load/cancel', 'POST'],
      ['/models/tensorrt-llm/m/capabilities', 'GET'],
      ['/models/tensorrt-llm/m/logs', 'GET'],
      // The model store's routes (change add-vllm-runtime): no managed provider, no store.
      ['/managed-models/m', 'DELETE'],
      ['/managed-models/location', 'GET'],
    ] as const) {
      expect(await call(mac, path, method)).toMatchObject({
        status: 404,
        body: { error: { code: 'PROVIDER_NOT_FOUND' } },
      })
    }
  })

  it("exposes the tensorrt-llm model registry through core.registry('tensorrt-llm') on Linux only, a fresh scan on every list() (task 2.16w round 1, finding 2), and deletes through core (task 2.24)", async () => {
    const linux = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'linux',
      dockerPath: null,
    })

    // The managed model store (change add-vllm-runtime): the provider's models are the store's.
    const modelsDir = linux.layout.managedModelsDir
    expect(linux.layout.provider('tensorrt-llm').modelsDir).toBe(modelsDir)
    // A directory with files but no model.yml is not shown at all (spec "Недокачанный каталог").
    await mkdir(join(modelsDir, 'downloading'), { recursive: true })
    await writeFile(join(modelsDir, 'downloading', 'model.safetensors'), 'partial')
    expect((await linux.registry('tensorrt-llm').list()).map((m) => m.id)).toEqual([])

    // The app finishes the download and writes model.yml last: the very next list() finds it, no restart.
    await writeFile(
      join(modelsDir, 'downloading', 'model.yml'),
      'repository: acme/model\nrevision: deadbeef\narchitectures:\n  - LlamaForCausalLM\nquantization: bf16\nfiles: []\n'
    )
    expect((await linux.registry('tensorrt-llm').list()).map((m) => m.id)).toEqual(['downloading'])

    // Deleted through core only (task 2.24): an id the registry does not list is an error, a listed
    // one that never loaded goes with its folder, and an unload of an unknown id is not a stop.
    const del = (id: string) =>
      fetch(`${linux.control.url}/atomic/v1/managed-models/${id}`, {
        method: 'DELETE',
        headers: { authorization: `Bearer ${linux.controlToken}` },
      }).then(async (r) => ({ status: r.status, body: (await r.json()) as Record<string, unknown> }))
    expect(await del('missing')).toMatchObject({ status: 404, body: { error: { code: 'MODEL_NOT_FOUND' } } })
    expect(await linux.unload('tensorrt-llm', 'missing')).toEqual({ success: true, was_loaded: false })
    expect(await del('downloading')).toMatchObject({
      status: 200,
      body: { model_id: 'downloading', was_loaded: false, engine_caches_removed: 0 },
    })
    expect((await linux.registry('tensorrt-llm').list()).map((m) => m.id)).toEqual([])
    await linux.shutdown()

    const mac = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'darwin',
      resourcesDir: join(data.root, 'no-resources'),
    })
    cores.push(mac)
    expect(() => mac.registry('tensorrt-llm')).toThrow(/Unknown provider/)
  })

  it('wires settings, context and public-server control routes to the facade', async () => {
    const core = await createCore()
    const call = (path: string, method = 'GET', body?: unknown) =>
      fetch(`${core.control.url}/atomic/v1${path}`, {
        method,
        headers: {
          authorization: `Bearer ${core.controlToken}`,
          ...(body === undefined ? {} : { 'content-type': 'application/json' }),
        },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      })

    const settings = await call('/settings/llamacpp-upstream')
    expect(settings.status).toBe(200)
    expect(await settings.json()).toMatchObject({
      provider: 'llamacpp-upstream',
      migration: null,
    })

    const changed = new Promise<{ provider: string; key: string; value: unknown }>((resolve) =>
      core.events.once('settings:changed', resolve)
    )
    const patched = await call('/settings/llamacpp-upstream', 'PATCH', {
      values: { timeout: 601 },
    })
    expect(patched.status).toBe(200)
    expect(await changed).toEqual({
      provider: 'llamacpp-upstream',
      key: 'timeout',
      value: 601,
    })

    const eventSeqBeforeMigrationBookkeeping = core.events.lastSeq
    const imported = await call('/settings/llamacpp-upstream/import', 'POST', { values: {} })
    expect(imported.status).toBe(200)
    const importResult = (await imported.json()) as { revision: number }

    const acknowledged = await call('/settings/llamacpp-upstream/acknowledge', 'POST', {
      revision: importResult.revision,
    })
    expect(acknowledged.status).toBe(200)
    expect(core.events.lastSeq).toBe(eventSeqBeforeMigrationBookkeeping)

    const increased = await call('/models/llamacpp-upstream/not-loaded/ctx/increase', 'POST', {})
    expect(await increased.json()).toEqual({ ok: false, reason: 'not-loaded' })

    const stopped = await call('/server/stop', 'POST', {})
    expect(stopped.status).toBe(200)
    expect(await stopped.json()).toMatchObject({ running: false })
  })

  it('wires free disk space to its own data folder and the LAN addresses to this machine', async () => {
    const core = await createCore()
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })

    expect(await client.availableDiskSpace()).toBeGreaterThan(0)
    expect(await client.availableDiskSpace(join(data.root, 'diffusion', 'models'))).toBeGreaterThan(0)
    // The data folder is the owner's own: another folder is refused, however real it is.
    await expect(client.availableDiskSpace(join(data.root, '..'))).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })

    const addresses = await client.lanAddresses()
    expect(Array.isArray(addresses)).toBe(true)
    for (const address of addresses) expect(address).toMatch(/^\d{1,3}(\.\d{1,3}){3}$/)
  })

  it('wires revisioned optimal state, snapshots and backend controls to the owner', async () => {
    const core = await createCore()
    const call = (path: string, method = 'GET', body?: unknown) =>
      fetch(`${core.control.url}/atomic/v1${path}`, {
        method,
        headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      })
    const record = {
      schemaVersion: 1,
      provider: 'llamacpp-upstream',
      detectedAt: 1,
      detectionKind: 'cpu-optimal',
      currentBackend: 'b1/macos-arm64',
      recommendedCategory: 'CPU',
    }
    const changed = new Promise((resolve) => core.events.once('backend:optimal-changed', resolve))
    const updated = await call('/backends/llamacpp-upstream/optimal', 'PUT', {
      optimal: record,
      expected_revision: 0,
    })
    expect(updated.status).toBe(200)
    expect(await changed).toMatchObject({ provider: 'llamacpp-upstream', revision: 1 })
    expect(await (await call('/backends/llamacpp-upstream/optimal')).json()).toEqual({
      revision: 1,
      optimal: record,
    })
    const snapshot = (await (await call('/snapshot')).json()) as {
      cursor: string
      optimal_backends: Record<string, unknown>
    }
    expect(snapshot.optimal_backends['llamacpp-upstream']).toEqual({ revision: 1, optimal: record })
    expect(snapshot.cursor).toBe(core.events.cursor())
    expect(await (await call('/backends/llamacpp-upstream')).json()).toEqual({ backends: [] })
    expect(await (await call('/backends/llamacpp-upstream/b1/macos-arm64', 'DELETE')).json()).toEqual({
      removed: false,
    })
    expect(await (await call('/downloads/absent/cancel', 'POST')).json()).toEqual({ cancelled: false })
    expect(await (await call('/hardware/devices')).json()).toEqual({ devices: [] })
    expect(await (await call('/models/llamacpp-upstream/absent/capabilities')).json()).toMatchObject({
      modelId: 'absent',
      mmprojExists: false,
    })
    expect(await (await call('/gguf/validate', 'POST', { path: '/missing.gguf' })).json()).toMatchObject({
      isValid: false,
    })
    const embedding = await call('/models/llamacpp-upstream/absent/embed', 'POST', {
      input: ['a'],
      ubatch_size: 64,
    })
    expect(embedding.status).not.toBe(200)
  })

  it('wires the context plan into capabilities and measure / compact into the control API', async () => {
    await data.writeModel(
      'planned',
      {},
      {
        ggufBytes: bonsaiLikeGguf({
          weightType: 1,
          bitsPerWeight: BPW.f16,
          metadata: {
            'qwen3.context_length': 32768,
            'qwen3.block_count': 4,
            'qwen3.embedding_length': 256,
            'qwen3.attention.head_count': 4,
            'qwen3.attention.head_count_kv': 2,
          },
        }),
      }
    )
    const core = await createCore()
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
    const capabilities = (await (
      await fetch(`${core.control.url}/atomic/v1/models/llamacpp-upstream/planned/capabilities`, {
        headers: { authorization: `Bearer ${core.controlToken}` },
      })
    ).json()) as { modelId: string; maxCtxTrain?: number; contextPlan?: { maxCtx: number } }
    expect(capabilities).toMatchObject({ modelId: 'planned', maxCtxTrain: 32768 })
    // Whatever this machine holds, a plan never exceeds the trained window.
    if (capabilities.contextPlan) expect(capabilities.contextPlan.maxCtx).toBeLessThanOrEqual(32768)

    const request = { messages: [{ role: 'user', content: 'hello' }] }
    await expect(client.measureContext('llamacpp-upstream', 'planned', request)).rejects.toMatchObject({
      code: 'MODEL_NOT_LOADED',
    })
    await expect(client.compactHistory('llamacpp-upstream', 'planned', request)).rejects.toMatchObject({
      code: 'MODEL_NOT_LOADED',
    })
  })

  it('installs a listed tag from the signed mirror against the release list hash', async () => {
    const seen: string[] = []
    const fetchImpl = vi.fn(async (input: string | URL | Request) => {
      const url = String(input)
      seen.push(url)
      if (url.endsWith('/backends/llamacpp-upstream-releases.json'))
        return new Response(
          JSON.stringify({
            schema_version: 1,
            download_base: 'https://mirror.example/releases',
            releases: [
              {
                tag: 'b2',
                min_core_version: '0.0.0',
                assets: [
                  {
                    name: 'llama-b2-bin-macos-arm64.tar.gz',
                    sha256: 'b'.repeat(64),
                    size: 12,
                    validation: 'approved',
                  },
                ],
              },
              // Not the newest and only a candidate: still downloaded from the mirror against its hash.
              {
                tag: 'b1',
                min_core_version: '0.0.0',
                assets: [
                  {
                    name: 'llama-b1-bin-macos-arm64.tar.gz',
                    sha256: 'a'.repeat(64),
                    size: 12,
                    validation: 'candidate',
                  },
                ],
              },
            ],
          }),
          { status: 200 }
        )
      return new Response('unavailable', { status: 404 })
    }) as typeof fetch
    const core = await AtomicCore.create({ dataFolder: data.root, controlPort: 0, fetch: fetchImpl })
    cores.push(core)
    const res = await fetch(`${core.control.url}/atomic/v1/backends/llamacpp-upstream/install`, {
      method: 'POST',
      headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
      body: JSON.stringify({ version: 'b1', backend: 'macos-arm64', task_id: 'task-1' }),
    })
    expect(res.status).not.toBe(200)
    expect(seen).toContain('https://mirror.example/releases/b1/llama-b1-bin-macos-arm64.tar.gz')
    expect(seen.some((url) => url.endsWith('/backends/manifest.json'))).toBe(false)
  })

  it('falls back to the legacy signed manifest while conf has no release list', async () => {
    const seen: string[] = []
    const fetchImpl = vi.fn(async (input: string | URL | Request) => {
      const url = String(input)
      seen.push(url)
      if (url.endsWith('/backends/manifest.json'))
        return new Response(
          JSON.stringify({
            tag_name: 'b1',
            download_base: 'https://mirror.example/releases',
            assets: [{ name: 'llama-b1-bin-macos-arm64.tar.gz', sha256: 'a'.repeat(64), size: 12 }],
          }),
          { status: 200 }
        )
      return new Response('unavailable', { status: 404 })
    }) as typeof fetch
    const core = await AtomicCore.create({ dataFolder: data.root, controlPort: 0, fetch: fetchImpl })
    cores.push(core)
    const res = await fetch(`${core.control.url}/atomic/v1/backends/llamacpp-upstream/install`, {
      method: 'POST',
      headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
      body: JSON.stringify({ version: 'b1', backend: 'macos-arm64', task_id: 'task-1' }),
    })
    expect(res.status).not.toBe(200)
    expect(seen).toContain('https://mirror.example/releases/b1/llama-b1-bin-macos-arm64.tar.gz')
    expect(seen.filter((url) => url.endsWith('/backends/manifest.json'))).toHaveLength(1)
  })

  it('logs a failed manifest fetch and tries the unmirrored fallback', async () => {
    const seen: string[] = []
    const warnings: string[] = []
    const fetchImpl = vi.fn(async (input: string | URL | Request) => {
      seen.push(String(input))
      return new Response('missing', { status: 404 })
    }) as typeof fetch
    const core = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      fetch: fetchImpl,
      logger: (level, message) => {
        if (level === 'warn') warnings.push(message)
      },
    })
    cores.push(core)
    const res = await fetch(`${core.control.url}/atomic/v1/backends/llamacpp-upstream/install`, {
      method: 'POST',
      headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
      body: JSON.stringify({ version: 'b1', backend: 'macos-arm64', task_id: 'task-1' }),
    })
    expect(res.status).not.toBe(200)
    expect(seen).toContain(
      'https://github.com/ggml-org/llama.cpp/releases/download/b1/llama-b1-bin-macos-arm64.tar.gz'
    )
    expect(
      warnings.some((message) => /legacy manifest unavailable: .*manifest\.json returned 404/.test(message))
    ).toBe(true)
  })
})

describe('POST /engines/versions on the owner (change unify-engine-lifecycle, 4.1)', () => {
  it('answers every engine of this host without the network, from what is on disk', async () => {
    await data.writeBackend('llamacpp-upstream', 'b6100', 'macos-arm64')
    const offline = (async () => {
      throw new Error('offline')
    }) as unknown as typeof fetch
    const core = await createCore({ fetch: offline })
    await core.settings.update('llamacpp-upstream', { version_backend: 'b6100/macos-arm64' })
    const res = await fetch(`${core.control.url}/atomic/v1/engines/versions`, {
      method: 'POST',
      headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
      body: JSON.stringify({ app_version: '2.1.0' }),
    })
    expect(res.status).toBe(200)
    const { engines } = (await res.json()) as EngineVersionsResponse
    const names = engines.map((entry) => entry.engine)
    expect(names.slice(0, 4)).toEqual(['llamacpp-upstream', 'llamacpp', 'atomic-prism', 'sd-cpp'])
    expect(names.includes('mlx')).toBe(process.platform === 'darwin')
    expect(engines[0]).toMatchObject({
      kind: 'llamacpp',
      active_choice: 'client',
      active: { version: 'b6100', variant: 'macos-arm64' },
      builds: [
        { version: 'b6100', variant: 'macos-arm64', origin: 'downloaded', active: true, removable: false },
      ],
    })
    expect(engines.find((entry) => entry.engine === 'sd-cpp')).toMatchObject({
      kind: 'engine-build',
      active_choice: 'core',
    })
  })
})

describe.skipIf(!CAN_INSTALL_FAKE_BACKEND)(
  '/engines commands on the owner (change unify-engine-lifecycle, 4.1)',
  () => {
    it('activates another pack while a model runs, updates to a pack on disk and refuses the active one', async () => {
      await installFakeBackend(data.layout, { version: 'b6325', backend: 'macos-arm64' })
      await installFakeBackend(data.layout, { version: 'b6300', backend: 'macos-arm64' })
      await data.writeModel('demo')
      const core = await createCore()
      await core.settings.update('llamacpp-upstream', { version_backend: 'b6325/macos-arm64', fit: false })
      await core.load('llamacpp-upstream', 'demo')
      const reasons: string[] = []
      core.events.on('engine:changed', (payload) => reasons.push(payload.reason))
      const call = (method: string, path: string, body?: unknown) =>
        fetch(`${core.control.url}/atomic/v1/engines/${path}`, {
          method,
          headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
          ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        })

      const activated = await call('POST', 'llamacpp-upstream/builds/b6300/macos-arm64/activate')
      expect(await activated.json()).toEqual({
        activated: true,
        active: { version: 'b6300', variant: 'macos-arm64' },
      })
      expect(core.sessions()).toEqual([])
      expect(core.settings.get('llamacpp-upstream')['version_backend']).toBe('b6300/macos-arm64')

      // A target already on disk installs nothing, then switches; the other version stays.
      const updated = await call('POST', 'llamacpp-upstream/update', {
        task_id: 'engine-update-llamacpp-upstream-b6325',
        target: { version: 'b6325', variant: 'macos-arm64' },
      })
      expect(await updated.json()).toEqual({
        updated: true,
        active: { version: 'b6325', variant: 'macos-arm64' },
        retired: [],
        kept_in_use: [],
      })

      const active = await call('DELETE', 'llamacpp-upstream/builds/b6325/macos-arm64')
      expect(active.status).toBe(400)
      expect(await active.json()).toMatchObject({ error: { code: 'INVALID_REQUEST', details: 'active' } })
      expect(reasons).toEqual(['activate', 'update'])
    })
  }
)

describe('the managed engines in /engines/versions on a Linux owner (change unify-engine-lifecycle, 4.1)', () => {
  it('answers the installed release, the newer one conf publishes, and no-update for an engine not installed', async () => {
    const managedRoot = join(data.root, 'managed-root')
    const record = join(managedRoot, 'installations', 'vllm', 'installation.json')
    await mkdir(join(record, '..'), { recursive: true })
    await writeFile(
      record,
      JSON.stringify({
        schema_version: 1,
        installation: {
          installation_id: 'vllm',
          engine_id: 'vllm',
          environment_id: 'default',
          active_descriptor_id: 'vllm-0.30.0-r1',
          candidate_descriptor_id: null,
          availability: 'supported',
          status: 'ready',
        },
        image: { repository: 'vllm/vllm-openai', digest: `sha256:${'b'.repeat(64)}` },
        platform: 'linux/amd64',
        installed_at: '2026-10-01T00:00:00Z',
      })
    )
    const vllm = join(data.root, 'vllm-0.31.0-r1.json')
    const published = JSON.parse(
      await readFile(new URL('../../test/fixtures/runtimes/vllm.json', import.meta.url), 'utf8')
    ) as Record<string, unknown>
    await writeFile(vllm, JSON.stringify({ ...published, descriptor_id: 'vllm-0.31.0-r1' }))
    const offline = (async () => {
      throw new Error('offline')
    }) as unknown as typeof fetch
    const linux = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      platform: 'linux',
      dockerPath: null,
      fetch: offline,
      env: {
        ...process.env,
        ATOMIC_CORE_MANAGED_ROOT: managedRoot,
        ATOMIC_RUNTIME_DESCRIPTOR_URL_VLLM: pathToFileURL(vllm).href,
        ATOMIC_RUNTIME_DESCRIPTOR_URL: pathToFileURL(join(managedRoot, 'no-descriptor.json')).href,
      },
    })
    cores.push(linux)
    const call = (path: string, body: unknown) =>
      fetch(`${linux.control.url}/atomic/v1/engines/${path}`, {
        method: 'POST',
        headers: { 'authorization': `Bearer ${linux.controlToken}`, 'content-type': 'application/json' },
        body: JSON.stringify(body),
      }).then(async (r) => ({ status: r.status, body: (await r.json()) as unknown }))

    const { engines } = (await call('versions', { app_version: '99.0.0' })).body as EngineVersionsResponse
    expect(engines.find((entry) => entry.engine === 'vllm')).toMatchObject({
      kind: 'managed',
      builds: [{ version: 'vllm-0.30.0-r1', variant: 'linux/amd64', origin: 'managed', in_use: false }],
      update: {
        needed: true,
        target: { version: 'vllm-0.31.0-r1', variant: 'linux/amd64' },
        apply: 'reinstall',
      },
      source: 'remote',
    })
    expect(engines.find((entry) => entry.engine === 'tensorrt-llm')).toMatchObject({
      kind: 'managed',
      builds: [],
      error: { code: 'MANAGED_METADATA_INVALID' },
    })
    expect(await call('tensorrt-llm/update', { request_id: 'upd-1' })).toEqual({
      status: 200,
      body: { updated: false, reason: 'no-update', active: null, retired: [], kept_in_use: [] },
    })
  })
})

describe('engine:changed from the llama.cpp backend routes (change unify-engine-lifecycle, 3.7)', () => {
  it('is published when DELETE /backends removes a pack, and refused packs publish nothing', async () => {
    await data.writeBackend('llamacpp-upstream', 'b6100', 'macos-arm64')
    const core = await createCore()
    const seen: unknown[] = []
    core.events.on('engine:changed', (payload) => seen.push(payload))
    const remove = (version: string) =>
      fetch(`${core.control.url}/atomic/v1/backends/llamacpp-upstream/${version}/macos-arm64`, {
        method: 'DELETE',
        headers: { authorization: `Bearer ${core.controlToken}` },
      })
    expect(await (await remove('b6100')).json()).toEqual({ removed: true })
    expect(await (await remove('b6100')).json()).toEqual({ removed: false })
    expect(seen).toEqual([{ engine: 'llamacpp-upstream', reason: 'uninstall' }])
  })
})

describe.skipIf(!CAN_INSTALL_FAKE_BACKEND)('engine output', () => {
  it('reaches backendOutput from llama.cpp, tagged with the provider and model', async () => {
    await data.writeModel('demo')
    await installFakeBackend(data.layout)
    const received: Array<{ provider: string; model: string; stream: string; line: string }> = []
    const backendOutput: BackendOutputSink = (line) => received.push(line)
    const core = await createCore({ backendOutput })
    await core.load('llamacpp-upstream', 'demo')

    expect(received.every((l) => l.provider === 'llamacpp-upstream' && l.model === 'demo')).toBe(true)
    expect(received).toContainEqual({
      provider: 'llamacpp-upstream',
      model: 'demo',
      stream: 'stderr',
      line: expect.stringContaining('llama_server: initializing'),
    })
  })

  it('reaches backendOutput from MLX and Foundation Models, tagged with the provider and model', async () => {
    const resources = join(data.root, 'resources')
    await writeFakeSidecarBinary(resources, 'mlx-server', { kind: 'mlx' })
    await writeFakeSidecarBinary(resources, 'foundation-models-server', { kind: 'fm' })
    const modelDir = join(data.root, 'mlx', 'models', 'qwen-mlx')
    await mkdir(modelDir, { recursive: true })
    await writeFile(join(modelDir, 'model.safetensors'), 'w')
    await writeFile(join(modelDir, 'config.json'), JSON.stringify({ max_position_embeddings: 32768 }))
    const received: Array<{ provider: string; model: string; stream: string; line: string }> = []
    const core = await createCore({
      platform: 'darwin',
      resourcesDir: resources,
      backendOutput: (line) => received.push(line),
    })
    await core.registry('mlx').write('qwen-mlx', {
      model_path: 'mlx/models/qwen-mlx/model.safetensors',
      name: 'qwen-mlx',
      size_bytes: 1,
    })

    await core.load('mlx', 'qwen-mlx')
    await core.load('foundation-models', 'apple/on-device')

    expect(received).toContainEqual({
      provider: 'mlx',
      model: 'qwen-mlx',
      stream: 'stderr',
      line: expect.stringContaining('Uvicorn running on'),
    })
    expect(received).toContainEqual({
      provider: 'foundation-models',
      model: 'apple/on-device',
      stream: 'stdout',
      line: expect.stringContaining('http server listening on'),
    })
  })

  it('without backendOutput, engine lines never reach the logger', async () => {
    await data.writeModel('demo')
    await installFakeBackend(data.layout)
    const logs: string[] = []
    const verbose: string[] = []
    const core = await createCore({ logger: (level, message) => logs.push(`${level}: ${message}`) })
    core.events.on('core:log', ({ msg }) => verbose.push(msg))
    await core.load('llamacpp-upstream', 'demo', { verbose: true })

    // The engine did print them, and `verbose` still relays them as events...
    expect(verbose.some((line) => line.includes('llama_server: initializing'))).toBe(true)
    // ...but the host's logger never sees one.
    expect(logs.some((line) => line.includes('listening on'))).toBe(false)
    expect(logs.some((line) => line.includes('llama_server: initializing'))).toBe(false)
  })
})

describe.skipIf(process.platform === 'win32')('image generation through the owner', () => {
  it('wires the diffusion service to the control API, the journal, the events and the shutdown order', async () => {
    const { dataLayout } = await import('../config/index.js')
    const { installFakeSdEngine, writeFakeSdModel } = await import('../../test/helpers/fake-sd-server.js')
    const { isProcessAlive } = await import('../runtime/shared/index.js')
    const layout = dataLayout(data.root)
    const logs: string[] = []
    const backendLines: Array<{ provider: string; model: string; stream: string; line: string }> = []
    const core = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      logger: (level, message) => logs.push(`${level}: ${message}`),
      backendOutput: (line) => backendLines.push(line),
      diffusion: { timings: { pollIntervalMs: 30, cancelGraceMs: 300, cancelPollMs: 30 } },
    })
    cores.push(core)
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
    const events: string[] = []
    for (const name of ['diffusion:state', 'diffusion:job', 'diffusion:progress', 'diffusion:error'] as const)
      core.events.on(name, () => events.push(name))

    // The data folder must be the owner's own.
    await expect(client.configureDiffusion({ dataFolder: join(data.root, '..') })).rejects.toMatchObject({
      code: 'NOT_CONFIGURED',
    })
    expect((await client.configureDiffusion({ dataFolder: data.root })).configured).toBe(true)

    // An engine build as the core's engine-builds install leaves it (marker and record).
    await installFakeSdEngine(layout, { tag: 'master-849-d04e895', backendId: 'fake-cpu', stepMs: 5 })

    const diffusionModel = await writeFakeSdModel(layout)
    const loaded = await client.loadDiffusionModel({
      modelId: 'z-image:q4_k_m',
      family: 'z-image',
      modality: 'image',
      displayName: 'Z-Image Turbo',
      files: { diffusionModel },
      defaults: { steps: 2, cfgScale: 1, width: 512, height: 512 },
      ranges: { steps: [1, 50], dims: [16, 2048], dimMultiple: 16 },
      offload: 'none',
    })
    expect(isProcessAlive(loaded.pid)).toBe(true)
    // Journalled under its own provider, and not a chat session.
    const journal = JSON.parse(await readFile(layout.core.processes, 'utf8')) as {
      processes: Array<{ pid: number; provider: string; model_id: string }>
    }
    expect(journal.processes).toEqual([
      expect.objectContaining({ pid: loaded.pid, provider: 'diffusion', model_id: 'z-image:q4_k_m' }),
    ])
    expect(core.sessions()).toEqual([])
    // The server's own output is not the core's log.
    expect(logs.some((line) => line.includes('[sd-server'))).toBe(false)
    // ...but it does reach backendOutput, tagged with the engine and the loaded model.
    expect(backendLines.every((l) => l.provider === 'sd-cpp' && l.model === 'z-image:q4_k_m')).toBe(true)
    expect(backendLines).toContainEqual({
      provider: 'sd-cpp',
      model: 'z-image:q4_k_m',
      stream: 'stdout',
      line: expect.stringContaining('listening on 127.0.0.1:'),
    })

    const { jobId } = await client.generateImage({
      prompt: 'a cat',
      width: 32,
      height: 32,
      steps: 2,
      cfgScale: 1,
      batchSize: 1,
    })
    const deadline = Date.now() + 10_000
    while ((await client.diffusionJob(jobId))?.state !== 'completed') {
      if (Date.now() > deadline) throw new Error('the job did not complete')
      await new Promise((resolve) => setTimeout(resolve, 30))
    }
    const page = await client.listGallery({ offset: 0, limit: 10 })
    expect(page.total).toBe(1)

    // The OpenAI facade on the public listener runs the same jobs, and the image model is not a chat model.
    const served = await core.startPublicServer({ port: 0 })
    const base = `http://127.0.0.1:${served.port}/v1`
    const generated = await fetch(`${base}/images/generations`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ prompt: 'a cat', size: '256x256', n: 1, seed: 5 }),
    })
    expect(generated.status).toBe(200)
    const answer = (await generated.json()) as {
      data: Array<{ b64_json: string }>
      atomic: { seed: number; paths: string[] }
    }
    expect(Buffer.from(answer.data[0]?.b64_json ?? '', 'base64').subarray(0, 4)).toEqual(
      Buffer.from([0x89, 0x50, 0x4e, 0x47])
    )
    expect(answer.atomic.seed).toBe(5)
    expect((await client.listGallery({ offset: 0, limit: 10 })).total).toBe(2)
    const models = (await (await fetch(`${base}/models`)).json()) as { data: Array<{ id: string }> }
    expect(models.data.map((m) => m.id)).not.toContain('z-image:q4_k_m')
    // A client that leaves cancels its job.
    const controller = new AbortController()
    const abandoned = fetch(`${base}/images/generations`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ prompt: 'a cat', size: '256x256', n: 4 }),
      signal: controller.signal,
    })
    while ((await client.diffusionStatus()).activeJob === null)
      await new Promise((resolve) => setTimeout(resolve, 10))
    const activeId = (await client.diffusionStatus()).activeJob?.id as string
    controller.abort()
    await expect(abandoned).rejects.toThrow()
    const cancelDeadline = Date.now() + 10_000
    while ((await client.diffusionJob(activeId))?.state !== 'cancelled') {
      if (Date.now() > cancelDeadline) throw new Error('the abandoned job was not cancelled')
      await new Promise((resolve) => setTimeout(resolve, 30))
    }
    expect(page.items[0]?.path.startsWith(join(data.root, 'images'))).toBe(true)
    expect(events).toContain('diffusion:state')
    expect(events).toContain('diffusion:job')
    expect(events).toContain('diffusion:progress')
    expect(events).not.toContain('diffusion:error')

    await core.shutdown()
    expect(isProcessAlive(loaded.pid)).toBe(false)
  })
})

describe.skipIf(process.platform === 'win32')('video generation through the owner', () => {
  it('serves /v1/videos from the same session: queue, poll, download, list, delete', async () => {
    const { dataLayout } = await import('../config/index.js')
    const { installFakeSdEngine, writeFakeSdModel } = await import('../../test/helpers/fake-sd-server.js')
    const { fileURLToPath } = await import('node:url')
    const layout = dataLayout(data.root)
    const core = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      diffusion: { timings: { pollIntervalMs: 30, cancelGraceMs: 300, cancelPollMs: 30 } },
      // The video estimate reads the owner's hardware facts: 32 GiB of RAM, sixteen cores.
      hardware: {
        probe: async () => ({
          info: {
            cpu: {
              name: 'Probe CPU',
              core_count: 16,
              arch: 'x86_64',
              extensions: [],
              extensions_known: true,
            },
            os_type: 'linux',
            os_name: 'Probe OS',
            total_memory: 32 * 1024,
            gpus: [],
          },
          warnings: [],
        }),
      },
    })
    cores.push(core)
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
    const events: string[] = []
    for (const name of [
      'diffusion:job',
      'diffusion:progress',
      'diffusion:video-job',
      'diffusion:video-progress',
    ] as const)
      core.events.on(name, () => events.push(name))
    await client.configureDiffusion({ dataFolder: data.root })
    await installFakeSdEngine(layout, {
      tag: 'master-883-137f740',
      backendId: 'fake-cpu',
      stepMs: 5,
      modes: ['img_gen', 'vid_gen'],
    })
    const diffusionModel = await writeFakeSdModel(layout, 'ltx-2/ltx.gguf')
    await client.loadDiffusionModel({
      modelId: 'ltx-2:q4_k_m',
      family: 'ltx-2',
      modality: 'video',
      displayName: 'LTX-2.3 Distilled',
      files: { diffusionModel },
      defaults: {
        steps: 2,
        cfgScale: 1,
        width: 64,
        height: 32,
        video: { fps: 24, frames: 9, frameStep: 8, frameOffset: 1, resolutionPresets: [[64, 32]] },
      },
      ranges: { steps: [1, 50], dims: [16, 2048], dimMultiple: 16, frames: [9, 257] },
      offload: 'none',
    })
    expect((await client.diffusionVideoCapabilities()).webmSupported).toBe(true)
    const estimate = await client.estimateVideo({
      prompt: 'a cat',
      width: 64,
      height: 32,
      steps: 2,
      cfgScale: 1,
    })
    expect(estimate.memory).toMatchObject({
      pool: 'system',
      budgetBytes: 32 * 1024 * 1024 * 1024 - 2_288_490_189,
      verdict: 'fits',
    })
    expect(estimate.basis).toBe('heuristic')

    const served = await core.startPublicServer({ port: 0 })
    const base = `http://127.0.0.1:${served.port}/v1`
    const queued = await fetch(`${base}/videos`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ prompt: 'a cat', seconds: 0.5, size: '64x32', seed: 5 }),
    })
    expect(queued.status).toBe(200)
    const video = (await queued.json()) as { id: string; status: string; seconds: string }
    expect([video.status, video.seconds]).toEqual(['queued', '0.38'])
    const deadline = Date.now() + 10_000
    let polled: { status: string; atomic: { path: string | null; seed: number | null } }
    for (;;) {
      polled = (await (await fetch(`${base}/videos/${video.id}`)).json()) as typeof polled
      if (polled.status === 'completed' || polled.status === 'failed') break
      if (Date.now() > deadline) throw new Error('the clip did not complete')
      await new Promise((resolve) => setTimeout(resolve, 30))
    }
    expect(polled.status).toBe('completed')
    expect(polled.atomic.seed).toBe(5)
    expect(polled.atomic.path?.startsWith(join(data.root, 'videos'))).toBe(true)
    const content = await fetch(`${base}/videos/${video.id}/content`)
    expect(content.headers.get('content-type')).toBe('video/webm')
    const fixture = await readFile(
      fileURLToPath(new URL('../../test/fixtures/webm/tiny.webm', import.meta.url))
    )
    expect(Buffer.from(await content.arrayBuffer()).equals(fixture)).toBe(true)
    expect((await client.listVideoGallery({ offset: 0, limit: 10 })).total).toBe(1)
    const listed = (await (await fetch(`${base}/videos`)).json()) as { data: Array<{ id: string }> }
    expect(listed.data.map((v) => v.id)).toEqual([video.id])
    const models = (await (await fetch(`${base}/models`)).json()) as { data: Array<{ id: string }> }
    expect(models.data.map((m) => m.id)).not.toContain('ltx-2:q4_k_m')
    // The image facade refuses the video model, in the OpenAI envelope.
    const image = await fetch(`${base}/images/generations`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ prompt: 'a cat' }),
    })
    expect(image.status).toBe(500)
    expect(((await image.json()) as { error: { code: string } }).error.code).toBe('server_error')
    const deleted = await fetch(`${base}/videos/${video.id}`, { method: 'DELETE' })
    expect(await deleted.json()).toEqual({ id: video.id, object: 'video', deleted: true })
    expect((await client.listVideoGallery({ offset: 0, limit: 10 })).total).toBe(0)
    expect((await fetch(`${base}/videos/${video.id}/content`)).status).toBe(404)
    expect(events).toContain('diffusion:video-job')
    expect(events).toContain('diffusion:video-progress')
    expect(events).not.toContain('diffusion:job')
    expect(events).not.toContain('diffusion:progress')
    await core.shutdown()
  })
})

describe('the decision model through the owner', () => {
  const control = (core: AtomicCore, method: string, path: string, body?: unknown) =>
    fetch(`${core.control.url}/atomic/v1/decision/${path}`, {
      method,
      headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    })

  it('runs it outside the sessions, journals it, serves it on /v1 and stops it with the core', async () => {
    const { fakeDecisionSpawn } = await import('../../test/helpers/fake-llama-server.js')
    const { isProcessAlive } = await import('../runtime/shared/index.js')
    await data.writeBackend('llamacpp', 'b10269-1.7.0', 'macos-arm64')
    await writeFile(join(data.root, 'router.gguf'), 'GGUF')
    const core = await createCore({ decision: { probe: async () => true, spawn: fakeDecisionSpawn() } })
    const events: string[] = []
    for (const name of ['decision:state', 'decision:error', 'settings:changed'] as const)
      core.events.on(name, () => events.push(name))
    expect(await (await control(core, 'GET', 'status')).json()).toMatchObject({ state: 'disabled' })

    const configured = await control(core, 'PUT', 'config', { enabled: true, model_path: 'router.gguf' })
    expect(await configured.json()).toMatchObject({ config: { enabled: true, model_path: 'router.gguf' } })
    const ready = (await (await control(core, 'POST', 'load')).json()) as { state: string; pid: number }
    expect(ready.state).toBe('ready')
    expect(events).toContain('settings:changed')
    expect(events).toContain('decision:state')
    expect(core.sessions()).toEqual([])
    const journal = JSON.parse(await readFile(data.layout.core.processes, 'utf8')) as {
      processes: Array<{ provider: string; pid: number }>
    }
    expect(journal.processes).toContainEqual(
      expect.objectContaining({ provider: 'decision', pid: ready.pid })
    )

    const candidates = [{ id: 'local/qwen', card: { name: 'Qwen', kind: 'local' } }]
    const scored = await control(core, 'POST', 'score', { task: 't', criterion: 'c', candidates })
    expect(await scored.json()).toMatchObject({
      unavailable: false,
      result: { scores: [{ id: 'local/qwen' }] },
    })
    const decided = await control(core, 'POST', 'decide', {
      state: 'Billed twice, refund please',
      questions: { refund: { type: 'noul', instructions: 'Asks for money back?' } },
      timeout_ms: 5_000,
    })
    expect(await decided.json()).toMatchObject({ unavailable: false, result: { answers: { refund: {} } } })
    // The optional request fields reach the model on both routes, with or without a timeout.
    const scoredWithOptions = await control(core, 'POST', 'score', {
      task: 't',
      criterion: 'c',
      candidates,
      timeout_ms: 5_000,
      truncation: 'allow',
    })
    expect(await scoredWithOptions.json()).toMatchObject({ unavailable: false })
    const decidedTruncated = await control(core, 'POST', 'decide', {
      state: 'Billed twice, refund please',
      questions: { refund: { type: 'noul', instructions: 'Asks for money back?' } },
      truncation: 'allow',
    })
    expect(await decidedTruncated.json()).toMatchObject({ unavailable: false })

    const served = await core.startPublicServer({ port: 0 })
    const base = `http://127.0.0.1:${served.port}/v1`
    const routed = await fetch(`${base}/router/score`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ task: 't', criterion: 'c', candidates }),
    })
    expect(routed.status).toBe(200)
    const models = (await (await fetch(`${base}/models`)).json()) as { data: unknown[] }
    expect(models.data).toEqual([])

    await core.shutdown()
    expect(isProcessAlive(ready.pid)).toBe(false)
  })

  it('starts an enabled model when the owner comes up', async () => {
    const { fakeDecisionSpawn } = await import('../../test/helpers/fake-llama-server.js')
    await data.writeBackend('llamacpp', 'b10269-1.7.0', 'macos-arm64')
    await writeFile(join(data.root, 'router.gguf'), 'GGUF')
    await mkdir(data.layout.core.dir, { recursive: true })
    await writeFile(
      data.layout.core.settings,
      JSON.stringify({ version: 1, revision: 1, decision: { enabled: true, model_path: 'router.gguf' } })
    )
    const core = await createCore({ decision: { probe: async () => true, spawn: fakeDecisionSpawn() } })
    for (let i = 0; i < 200 && core.decision.getStatus().state !== 'ready'; i++)
      await new Promise((resolve) => setTimeout(resolve, 20))
    expect(core.decision.getStatus()).toMatchObject({ state: 'ready', enabled: true })
  })
})

describe('the embedding model through the owner', () => {
  const control = (core: AtomicCore, method: string, path: string, body?: unknown) =>
    fetch(`${core.control.url}/atomic/v1/embedding/${path}`, {
      method,
      headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    })
  const gemma2 = () =>
    buildGguf({
      metadata: { 'general.architecture': 'gemma-embedding2', 'gemma-embedding2.pooling_type': 1 },
      tensors: [],
    })

  it('runs it outside the sessions, journals it, serves it by name on /v1 and stops it with the core', async () => {
    const { fakeEmbeddingSpawn } = await import('../../test/helpers/fake-llama-server.js')
    await data.writeBackend('llamacpp-upstream', 'b11463', 'macos-arm64')
    await writeFile(join(data.root, 'gemma.gguf'), gemma2())
    const core = await createCore({ embedding: { spawn: fakeEmbeddingSpawn() } })
    const events: string[] = []
    for (const name of ['embedding:state', 'embedding:error', 'settings:changed'] as const)
      core.events.on(name, () => events.push(name))
    expect(await (await control(core, 'GET', 'status')).json()).toMatchObject({ state: 'disabled' })
    expect(await (await control(core, 'GET', 'config')).json()).toMatchObject({ config: { enabled: false } })

    const configured = await control(core, 'PUT', 'config', {
      enabled: true,
      model_path: 'gemma.gguf',
      model_id: 'embeddinggemma-2',
    })
    expect(await configured.json()).toMatchObject({ config: { enabled: true, model_path: 'gemma.gguf' } })
    const ready = (await (await control(core, 'POST', 'load')).json()) as {
      state: string
      pid: number
      dims: number
    }
    expect(ready).toMatchObject({ state: 'ready', dims: 3 })
    expect(events).toContain('settings:changed')
    expect(events).toContain('embedding:state')
    expect(core.sessions()).toEqual([])
    const journal = JSON.parse(await readFile(data.layout.core.processes, 'utf8')) as {
      processes: Array<{ provider: string; pid: number }>
    }
    expect(journal.processes).toContainEqual(
      expect.objectContaining({ provider: 'embedding', pid: ready.pid })
    )

    const embedded = await control(core, 'POST', 'embed', { input: ['hello'] })
    expect(await embedded.json()).toMatchObject({
      status: 200,
      body: { data: [{ embedding: [5, 0.2, 0.3] }] },
    })

    const served = await core.startPublicServer({ port: 0 })
    const base = `http://127.0.0.1:${served.port}/v1`
    const viaApi = await fetch(`${base}/embeddings`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: 'embeddinggemma-2', input: 'hi' }),
    })
    expect(await viaApi.json()).toMatchObject({ data: [{ embedding: [2, 0.2, 0.3] }] })
    const models = (await (await fetch(`${base}/models`)).json()) as { data: Array<{ id: string }> }
    expect(models.data.map((m) => m.id)).toEqual(['embeddinggemma-2'])

    expect(await (await control(core, 'POST', 'unload')).json()).toMatchObject({ state: 'idle' })
    expect(isProcessAlive(ready.pid)).toBe(false)
    await core.shutdown()
  })

  it('starts an enabled model when the owner comes up, and stops it on shutdown', async () => {
    const { fakeEmbeddingSpawn } = await import('../../test/helpers/fake-llama-server.js')
    await data.writeBackend('llamacpp-upstream', 'b11463', 'macos-arm64')
    await writeFile(join(data.root, 'gemma.gguf'), gemma2())
    await mkdir(data.layout.core.dir, { recursive: true })
    await writeFile(
      data.layout.core.settings,
      JSON.stringify({ version: 1, revision: 1, embedding: { enabled: true, model_path: 'gemma.gguf' } })
    )
    const core = await createCore({ embedding: { spawn: fakeEmbeddingSpawn() } })
    for (let i = 0; i < 200 && core.embedding.getStatus().state !== 'ready'; i++)
      await new Promise((resolve) => setTimeout(resolve, 20))
    const status = core.embedding.getStatus()
    expect(status).toMatchObject({ state: 'ready', enabled: true, model_id: 'gemma' })
    await core.shutdown()
    expect(isProcessAlive(status.pid as number)).toBe(false)
  })
})

describe('LoRA checkpoint discovery through the owner', () => {
  it('returns the source adapter before global search and retains it when the feed is offline', async () => {
    const source = 'publisher/flux-GGUF'
    const target = 'black-forest-labs/FLUX.2-klein-4B'
    const revision = 'a'.repeat(40)
    const adapter = buildGguf({
      metadata: { 'general.type': 'adapter', 'adapter.type': 'lora' },
      tensors: [],
    })
    let feeds = 0
    let probes = 0
    const core = await createCore({
      fetch: async (input) => {
        const url = String(input)
        if (url.includes('/api/models/' + source + '?'))
          return Response.json({
            id: source,
            sha: revision,
            tags: ['base_model:quantized:' + target],
            cardData: { base_model: target },
            siblings: [
              { rfilename: 'bundle/adapter.gguf', lfs: { sha256: '9'.repeat(64), size: adapter.length } },
            ],
          })
        if (url.includes('/resolve/' + revision)) {
          probes++
          return new Response(new Uint8Array(adapter))
        }
        if (url.includes('/api/models?')) feeds++
        throw new Error('offline')
      },
    })
    const url = core.control.url + '/atomic/v1/loras/search?live=1&source=' + source
    const headers = { authorization: 'Bearer ' + core.controlToken }
    const search = async (suffix: string) =>
      (await (await fetch(url + suffix, { headers })).json()) as {
        results: { repo: string }[]
        target: string
        partial: boolean
      }
    const direct = await search('&scope=repo')
    expect(direct.results[0]?.repo).toBe(source)
    expect(direct.target).toBe(target)
    expect(feeds).toBe(0)
    const full = await search('')
    expect(full.results[0]?.repo).toBe(source)
    expect(full.results.some((r) => r.repo !== source)).toBe(true)
    expect(full.partial).toBe(true)
    expect(feeds).toBe(1)
    expect(probes).toBe(1)
  })

  it('resolves an unlisted conversion before returning patches for its declared base model', async () => {
    const target = 'black-forest-labs/FLUX.2-klein-4B'
    const core = await createCore({
      fetch: async (url) => {
        if (String(url).includes('/api/models/author/converted?'))
          return Response.json({ id: 'author/converted', tags: ['base_model:quantized:' + target] })
        return Response.json([])
      },
    })
    const path = core.control.url + '/atomic/v1/loras/search?source='
    const options = { headers: { authorization: 'Bearer ' + core.controlToken } }
    expect((await fetch(path + '../invalid', options)).status).toBe(400)
    const first = await fetch(path + 'author/converted', options)
    expect(await first.json()).toMatchObject({ target: 'author/converted', results: [] })
    const live = await fetch(path + 'author/converted&live=1', options)
    const result = (await live.json()) as { target: string; results: { target: string }[] }
    expect(result.target).toBe(target)
    expect(result.results.length).toBeGreaterThan(0)
    expect(new Set(result.results.map((row) => row.target))).toEqual(new Set([target]))
    const cached = await fetch(path + 'author/converted', options)
    expect(await cached.json()).toMatchObject({ target, results: result.results })
  })

  it('offers only installed chat and media bases to the LoRA import dialog', async () => {
    await data.writeModel('my-chat')
    await data.writeModel('embed', { embedding: true })
    const incomplete = await data.writeModel('partial')
    await rm(join(incomplete, 'model.gguf'))
    const core = await createCore()
    const bases = (format: string) =>
      fetch(core.control.url + '/atomic/v1/loras/import-models?format=' + format, {
        headers: { authorization: 'Bearer ' + core.controlToken },
      })
    expect(await (await bases('gguf')).json()).toEqual([{ model: 'my-chat', mode: 'chat' }])
    expect(await (await bases('safetensors')).json()).toEqual([])
    expect((await bases('zip')).status).toBe(400)
  })

  it('derives the base of a quantized media model from its declared provenance and respects the mode', async () => {
    const core = await createCore({
      fetch: async () => Response.json({ tags: ['base_model:quantized:black-forest-labs/FLUX.1-schnell'] }),
    })
    const choices = (mode: string) =>
      fetch(core.control.url + '/atomic/v1/loras/choices/' + mode + '/flux.1:q4_k_m', {
        headers: { authorization: 'Bearer ' + core.controlToken },
      }).then((r) => r.json())
    expect(await choices('image')).toEqual({
      source: 'unsloth/FLUX.1-schnell-GGUF',
      target: 'black-forest-labs/FLUX.1-schnell',
      adapterId: null,
      files: [],
    })
    expect(await choices('video')).toEqual({ adapterId: null, files: [] })
  })
})

describe('remote media through the owner', () => {
  it('answers the catalog and a registered provider’s models over control', async () => {
    const fake = (async (input: string | URL | Request) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
      if (url.endsWith('/images/models')) return new Response('{}', { status: 404 })
      if (url === 'https://api.openai.example/v1/models')
        return new Response(JSON.stringify({ data: [{ id: 'gpt-image-9' }, { id: 'gpt-5' }] }))
      throw new Error('offline')
    }) as typeof fetch
    const core = await createCore({ fetch: fake })
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
    const catalog = await client.mediaCatalog()
    expect(catalog.origin).toBe('baseline')
    expect(catalog.providers['openai']?.image?.api).toBe('openai-images')
    await client.setCloudProvider('openai', {
      api_key: 'sk',
      base_url: 'https://api.openai.example/v1',
      models: [],
      media: { models: [{ id: 'gpt-image-2', kind: 'image' }] },
    })
    const models = await client.mediaProviderModels('openai', 'image')
    expect(models.live).toBe(true)
    expect(models.models.map((m) => m.id)).toContain('gpt-image-9')
  })
})

describe('the served model selection through the owner', () => {
  it('keeps what the app selected and routes the public server by it', async () => {
    const core = await createCore()
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
    // A cloud provider that lists `demo` at an address nothing answers.
    await client.setCloudProvider('custom', {
      base_url: 'http://127.0.0.1:9/v1',
      custom_headers: [],
      models: ['demo'],
    })
    const { port } = await client.startServer({ port: 0 })
    const chat = () =>
      fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: 'demo', messages: [{ role: 'user', content: 'hi' }] }),
      })

    // Unselected: the cloud provider that lists the id gets it, and cannot be reached.
    expect((await chat()).status).toBe(502)

    const selected = [{ model: 'demo', provider: 'llamacpp-upstream' }]
    expect(await client.setServerSelection(selected)).toEqual({ models: selected })
    expect(await client.serverSelection()).toEqual({ models: selected })
    // Selected on a local engine and loaded nowhere: refused, never sent to the cloud provider.
    const refused = await chat()
    expect(refused.status).toBe(503)
    expect(((await refused.json()) as { error: { code: string } }).error.code).toBe(
      'selected_provider_unavailable'
    )

    // The selection outlives a restart of the public server.
    await client.stopServer()
    const restarted = await client.startServer({ port })
    expect(restarted.port).toBe(port)
    expect((await chat()).status).toBe(503)

    expect(await client.setServerSelection([])).toEqual({ models: [] })
    expect((await chat()).status).toBe(502)
  })
})

describe('error reporting', () => {
  it('wires the reporter to the emitter, the engine events and the telemetry route', async () => {
    const captured: ErrorReport[] = []
    const telemetry = {
      capture: (report: ErrorReport) => captured.push(report),
      state: () => ({
        enabled: true,
        reporting: true,
        has_user: true,
        tags: { os: 'macOS' },
        source: 'host' as const,
        host: 'test',
      }),
      update: () => {},
    }
    const core = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      errorReporter: telemetry,
      platform: 'linux',
    })
    cores.push(core)
    core.events.on('server:stopped', () => {
      throw new TypeError('listener bug')
    })
    core.events.emit('server:stopped', {})
    core.events.emit('session:died', {
      provider: 'llamacpp-upstream',
      pid: 1,
      model_id: 'm',
      exit_code: null,
      signal: 'SIGSEGV',
      message: 'crashed',
    })
    expect(captured.map((r) => [r.source, r.tags?.['event'] ?? r.fingerprint?.[2]])).toEqual([
      ['event_listener', 'server:stopped'],
      ['backend_crash', 'sigsegv'],
    ])
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
    const state = await fetch(`${core.control.url}/atomic/v1/telemetry`, {
      headers: { authorization: `Bearer ${core.controlToken}` },
    })
    expect(await state.json()).toEqual({
      enabled: true,
      reporting: true,
      has_user: true,
      tags: { os: 'macOS' },
      source: 'host',
      host: 'test',
    })
    expect((await client.health()).ok).toBe(true)
    expect(core.telemetry).toBe(telemetry)
  })

  it("builds its own reporter when the host brings none, as the host it names, or as 'library'", async () => {
    const library = await createCore()
    expect(library.telemetry?.state()).toEqual({
      enabled: true,
      reporting: false,
      has_user: false,
      tags: {},
      source: 'default',
      host: 'library',
    })
    await library.shutdown()
    const named = await AtomicCore.create({
      dataFolder: data.root,
      controlPort: 0,
      telemetry: { host: 'my-host', enabled: false },
    })
    cores.push(named)
    expect(named.telemetry?.state()).toMatchObject({ enabled: false, source: 'host', host: 'my-host' })
  })

  it('reports nothing when the host says telemetry: false, even when a listener throws', async () => {
    const core = await AtomicCore.create({ dataFolder: data.root, controlPort: 0, telemetry: false })
    cores.push(core)
    expect(core.telemetry).toBeUndefined()
    core.events.on('server:stopped', () => {
      throw new TypeError('listener bug')
    })
    expect(() => core.events.emit('server:stopped', {})).not.toThrow()
  })
})

describe('hardware facts', () => {
  it('serves the probe over control and feeds its CPU flags to the load preflight', async () => {
    const probes: number[] = []
    const core = await createCore({
      hardware: {
        probe: async () => {
          probes.push(Date.now())
          return {
            info: {
              cpu: {
                name: 'Probe CPU',
                core_count: 2,
                arch: 'x86_64',
                extensions: ['fpu', 'sse2'],
                extensions_known: true,
              },
              os_type: 'windows',
              os_name: 'Probe OS',
              total_memory: 8192,
              gpus: [],
            },
            warnings: ['probe: canned'],
          }
        },
      },
    })
    const call = (path: string, method = 'GET') =>
      fetch(`${core.control.url}/atomic/v1${path}`, {
        method,
        headers: { authorization: `Bearer ${core.controlToken}` },
      })
    const info = (await (await call('/hardware/info')).json()) as {
      info: { cpu: { name: string; extensions: string[] }; os_type: string }
      source: string
      warnings: string[]
    }
    expect(info).toMatchObject({
      info: { cpu: { name: 'Probe CPU', extensions: ['fpu', 'sse2'] }, os_type: 'windows' },
      source: 'probe',
      warnings: ['probe: canned'],
    })
    // The probe ran once at start-up; a refresh runs it again.
    expect(probes).toHaveLength(1)
    expect(((await (await call('/hardware/refresh', 'POST')).json()) as { source: string }).source).toBe(
      'probe'
    )
    expect(probes).toHaveLength(2)
  })

  it.skipIf(process.platform === 'win32')(
    'lets the advisor verify a GPU tier with the installed pack’s own --list-devices',
    async () => {
      const manifest = {
        tag_name: 'b7000',
        assets: ['win-cpu-x64', 'win-cuda-13.3-x64', 'win-vulkan-x64'].map((id) => ({
          name: `llama-b7000-bin-${id}.zip`,
        })),
      }
      const fakeFetch: typeof fetch = async (input) =>
        String(input instanceof Request ? input.url : input).endsWith('/backends/manifest.json')
          ? new Response(JSON.stringify(manifest), {
              status: 200,
              headers: { 'content-type': 'application/json' },
            })
          : new Response('not here', { status: 404 })
      const core = await createCore({
        fetch: fakeFetch,
        hardware: {
          probe: async () => ({
            info: {
              cpu: {
                name: 'Probe CPU',
                core_count: 16,
                arch: 'x86_64',
                extensions: ['avx2'],
                extensions_known: true,
              },
              os_type: 'windows',
              os_name: 'Probe OS',
              total_memory: 65_536,
              gpus: [
                {
                  name: 'NVIDIA GeForce RTX 4090',
                  vendor: 'NVIDIA',
                  total_memory: 24_564,
                  uuid: 'gpu-0',
                  driver_version: '581.42',
                  nvidia_info: { index: 0, compute_capability: '8.9' },
                  vulkan_info: {
                    index: 0,
                    device_type: 'DiscreteGpu',
                    api_version: '1.3.290',
                    device_id: 0x2684,
                  },
                },
              ],
            },
            warnings: [],
          }),
        },
      })
      // The installed CUDA pack answers `--list-devices` the way llama-server does.
      await data.writeBackend(
        'llamacpp-upstream',
        'b7000',
        'win-cuda-13.3-x64',
        '#!/bin/sh\necho "Available devices:"\necho "  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 24000 MiB free)"\n'
      )
      const better = new Promise((resolve) => core.events.once('backend:better-detected', resolve))
      const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })

      const verdict = await client.recommendBackend('llamacpp-upstream', {
        mode: 'recheck',
        current_backend: 'b7000/win-cpu-x64',
      })

      expect(verdict.outcome).toBe('recommend')
      expect(verdict.detection).toEqual({ kind: 'gpu', backend: 'win-cuda-13.3-x64' })
      expect(verdict.recommendation?.recommendedBackend).toBe('b7000/win-cuda-13.3-x64')
      expect(verdict.revision).toBe(1)
      await expect(better).resolves.toMatchObject({
        provider: 'llamacpp-upstream',
        backendId: 'win-cuda-13.3-x64',
      })
      expect((await client.backendCatalog('llamacpp-upstream')).recommended_installed).toBe(
        'b7000/win-cuda-13.3-x64'
      )
    }
  )

  it.skipIf(process.platform === 'win32')(
    'lists the devices of the configured pack, not of the best-ranked one (Atomic-Chat#350)',
    async () => {
      const core = await createCore({
        hardware: {
          probe: async () => ({
            info: {
              cpu: {
                name: 'AMD Ryzen 5 7500F',
                core_count: 6,
                arch: 'x86_64',
                extensions: ['avx2'],
                extensions_known: true,
              },
              os_type: 'windows',
              os_name: 'Probe OS',
              total_memory: 32_768,
              gpus: [
                {
                  name: 'AMD Radeon RX 7900 XTX',
                  vendor: 'AMD',
                  total_memory: 24_560,
                  uuid: 'gpu-0',
                  driver_version: '32.0.26008.1',
                  nvidia_info: null,
                  vulkan_info: { index: 0, device_type: 'DiscreteGpu', api_version: '', device_id: 0x744c },
                },
              ],
            },
            warnings: [],
          }),
        },
      })
      // A gfx1100 card ranks ROCm above Vulkan; this ROCm pack enumerates nothing on the host.
      await data.writeBackend(
        'llamacpp-upstream',
        'b7000',
        'win-rocm-7.1-x64',
        '#!/bin/sh\necho "Available devices:"\n'
      )
      await data.writeBackend(
        'llamacpp-upstream',
        'b7000',
        'win-vulkan-x64',
        '#!/bin/sh\necho "Available devices:"\necho "  Vulkan0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)"\n'
      )
      const devices = async () =>
        (
          (await (
            await fetch(`${core.control.url}/atomic/v1/hardware/devices?provider=llamacpp-upstream`, {
              headers: { authorization: `Bearer ${core.controlToken}` },
            })
          ).json()) as { devices: unknown[] }
        ).devices

      await core.settings.update('llamacpp-upstream', { version_backend: 'b7000/win-vulkan-x64' })
      expect(await devices()).toEqual([
        { id: 'Vulkan0', name: 'AMD Radeon RX 7900 XTX', mem: 24_560, free: 24_000 },
      ])
      // Selecting the ROCm pack lists what that pack sees.
      await core.settings.update('llamacpp-upstream', { version_backend: 'b7000/win-rocm-7.1-x64' })
      expect(await devices()).toEqual([])
      // A provider that runs no llama.cpp backend here has no devices to list.
      const other = await fetch(`${core.control.url}/atomic/v1/hardware/devices?provider=no-such-engine`, {
        headers: { authorization: `Bearer ${core.controlToken}` },
      })
      expect(other.status).toBe(200)
      expect(await other.json()).toEqual({ devices: [] })
    }
  )

  it.skipIf(process.arch !== 'x64' || process.platform === 'win32')(
    'blocks a CPU backend load on a probed CPU without AVX, and lets an override lift the block',
    async () => {
      const { installFakeBackend } = await import('../../test/helpers/fake-backend-pack.js')
      const { putHardwareOverride } = await import('../../test/helpers/core-harness.js')
      const core = await createCore({
        hardware: {
          probe: async () => ({
            info: {
              cpu: {
                name: 'Intel Core2 Quad Q9550',
                core_count: 4,
                arch: 'x86_64',
                extensions: ['fpu', 'sse2', 'sse4_1'],
                extensions_known: true,
              },
              os_type: 'windows',
              os_name: 'Probe OS',
              total_memory: 8192,
              gpus: [],
            },
            warnings: [],
          }),
        },
      })
      await data.writeModel('cpu-model')
      await installFakeBackend(data.layout, { version: 'b7000', backend: 'win-cpu-x64' })
      await core.settings.update('llamacpp-upstream', { version_backend: 'b7000/win-cpu-x64' })

      await expect(core.load('llamacpp-upstream', 'cpu-model')).rejects.toMatchObject({ code: 'CPU_NO_AVX' })

      await putHardwareOverride(core, { gpus: [], cpu_extensions: ['avx2'], os_type: 'windows' })
      await expect(core.load('llamacpp-upstream', 'cpu-model')).resolves.toMatchObject({
        model_id: 'cpu-model',
      })
    }
  )
})

describe('GPU residency', () => {
  it.skipIf(process.platform === 'win32')(
    'loading on one llama.cpp provider stops the other’s GPU session through the facade, claim and all, and leaves the voice model',
    async () => {
      const { installFakeBackend } = await import('../../test/helpers/fake-backend-pack.js')
      const core = await createCore()
      for (const id of ['a', 'b', 'ggml-org/Voxtral-Mini-3B-2507-Q4_K_M']) await data.writeModel(id)
      for (const [provider, version] of [
        ['llamacpp-upstream', 'b6325'],
        ['llamacpp', 'b10018-1.3.0'],
      ] as const) {
        const pack = await installFakeBackend(data.layout, { provider, version, backend: 'linux-vulkan-x64' })
        await core.settings.update(provider, { version_backend: pack.versionBackend, fit: false })
      }
      const claims = () => readdir(data.layout.core.modelClaims).catch(() => [] as string[])

      const voice = await core.load('llamacpp-upstream', 'ggml-org/Voxtral-Mini-3B-2507-Q4_K_M', {
        bypassAutoUnload: true,
      })
      const a = await core.load('llamacpp-upstream', 'a')
      const heldBefore = await claims()
      await core.load('llamacpp', 'b')

      expect(core.runtime('llamacpp-upstream').getLoadedModels()).toEqual([
        'ggml-org/Voxtral-Mini-3B-2507-Q4_K_M',
      ])
      expect(core.runtime('llamacpp').getLoadedModels()).toEqual(['b'])
      expect(isProcessAlive(voice.pid as number)).toBe(true)
      expect(isProcessAlive(a.pid as number)).toBe(false)
      // a's cross-process claim went with its confirmed stop; the voice model's is still held, and b's is new.
      expect(heldBefore).toHaveLength(2)
      const heldAfter = await claims()
      expect(heldAfter).toHaveLength(2)
      expect(heldAfter.filter((claim) => heldBefore.includes(claim))).toHaveLength(1)
    }
  )
})

describe('GPU residency: racing loads and other owners', () => {
  const gpuPacks = async (layout: typeof data.layout, core: AtomicCore) => {
    const { installFakeBackend } = await import('../../test/helpers/fake-backend-pack.js')
    for (const [provider, version] of [
      ['llamacpp-upstream', 'b6325'],
      ['llamacpp', 'b10018-1.3.0'],
    ] as const) {
      const pack = await installFakeBackend(layout, { provider, version, backend: 'linux-vulkan-x64' })
      await core.settings.update(provider, { version_backend: pack.versionBackend, fit: false })
    }
  }

  it.skipIf(process.platform === 'win32')(
    'two GPU loads on two engines at once: the later claim stops the earlier load, and one model ends up resident',
    async () => {
      const core = await createCore()
      for (const id of ['a', 'b']) await data.writeModel(id)
      await gpuPacks(data.layout, core)
      const outcomes = await Promise.allSettled([
        core.load('llamacpp-upstream', 'a'),
        core.load('llamacpp', 'b'),
      ])
      const loaded = [
        ...core.runtime('llamacpp-upstream').getLoadedModels(),
        ...core.runtime('llamacpp').getLoadedModels(),
      ]
      expect(loaded).toHaveLength(1)
      expect(outcomes.filter((o) => o.status === 'fulfilled')).toHaveLength(1)
      const [refused] = outcomes.filter((o) => o.status === 'rejected')
      expect((refused as PromiseRejectedResult).reason).toMatchObject({ code: 'MODEL_LOAD_CANCELLED' })
    }
  )

  it.skipIf(process.platform === 'win32')(
    'never stops what another core scope runs, nor a session another process registered here',
    async () => {
      // The CLI core, in its own data folder, holds a model on the card.
      const cliData = await makeTmpDataFolder('atomic-core-cli-scope-')
      try {
        const cli = await createCore({ dataFolder: cliData.root, ownerScope: 'cli' })
        await cliData.writeModel('cli-model')
        await gpuPacks(cliData.layout, cli)
        const held = await cli.load('llamacpp-upstream', 'cli-model')

        // The app core: the app also registered that session with it as external.
        const app = await createCore({ ownerScope: 'app' })
        await data.writeModel('app-model')
        await gpuPacks(data.layout, app)
        app.externalSessions.publish('cli', 1, [
          { provider: 'llamacpp-upstream', model_id: 'cli-model', port: held.port, api_key: held.api_key },
        ])
        await app.load('llamacpp-upstream', 'app-model')

        expect(isProcessAlive(held.pid as number)).toBe(true)
        expect(cli.runtime('llamacpp-upstream').getLoadedModels()).toEqual(['cli-model'])
        expect(app.externalSessions.list().map((s) => s.model_id)).toEqual(['cli-model'])
        expect(app.runtime('llamacpp-upstream').getLoadedModels()).toEqual(['app-model'])
      } finally {
        await Promise.all(cores.splice(0).map((c) => c.shutdown()))
        await cliData.cleanup()
      }
    }
  )
})

describe('managed runtime environment', () => {
  it('wires the environment routes, the snapshot and the event stream to one core', async () => {
    // A throwaway shared root, so this never touches the real per-user environment on the host
    // running the test — the same isolation the e2e suite gives every daemon it starts.
    const managedRoot = await mkdtemp(join(tmpdir(), 'atomic-core-managed-unit-'))
    try {
      // No descriptor anywhere, whatever the developer's own environment says: the outcome must not
      // depend on the machine (it did — CI on Linux and Windows reached the descriptor, macOS did not).
      const core = await createCore({
        env: {
          ...process.env,
          ATOMIC_CORE_MANAGED_ROOT: managedRoot,
          ATOMIC_RUNTIME_DESCRIPTOR_URL: pathToFileURL(join(managedRoot, 'no-descriptor.json')).href,
        },
      })
      const call = (path: string, init: RequestInit = {}) =>
        fetch(`${core.control.url}/atomic/v1${path}`, {
          ...init,
          headers: { authorization: `Bearer ${core.controlToken}`, ...init.headers },
        })

      const listed = (await (await call('/environments')).json()) as {
        environments: Array<{ environment_id: string; executor: string; availability: string }>
      }
      const snapshot = (await (await call('/snapshot')).json()) as {
        environments: unknown[]
        environment_operations: unknown[]
      }
      // The control snapshot and the dedicated route describe the same in-memory view.
      expect(snapshot.environments).toEqual(listed.environments)
      expect(snapshot.environment_operations).toEqual([])

      const started = await call('/environments/default/operations', {
        method: 'POST',
        body: JSON.stringify({
          request_id: 'req-1',
          target: { kind: 'environment' },
          kind: 'setup',
          descriptor_id: 'trtllm-1.3.0rc27',
        }),
      })
      // No host recipe is qualified on this platform yet: the request is still recorded and
      // dispatched (202), it just runs straight into a blocker.
      expect(started.status).toBe(202)
      const operation = (await started.json()) as { operation_id: string }

      const deadline = Date.now() + 5_000
      let current: { phase: string; error: { code: string } | null } = { phase: 'checking', error: null }
      while (current.phase !== 'failed' && Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 25))
        current = (await (
          await call(`/environments/operations/${operation.operation_id}`)
        ).json()) as typeof current
      }
      expect(current.phase).toBe('failed')
      // Where setup is real (Linux, Windows) the plan needs the descriptor, which nobody has: metadata.
      // Elsewhere (macOS) the host itself is the blocker, before any descriptor is asked for.
      expect(current.error?.code).toBe(
        process.platform === 'linux' || process.platform === 'win32'
          ? 'MANAGED_METADATA_INVALID'
          : 'MANAGED_PREREQUISITE_BLOCKED'
      )

      // A retried request with the same id gets the operation it already started, not a new one —
      // exercising the id generator's idempotency path a second time changes nothing.
      const again = await call('/environments/default/operations', {
        method: 'POST',
        body: JSON.stringify({
          request_id: 'req-1',
          target: { kind: 'environment' },
          kind: 'setup',
          descriptor_id: 'trtllm-1.3.0rc27',
        }),
      })
      expect(((await again.json()) as { operation_id: string }).operation_id).toBe(operation.operation_id)
    } finally {
      await rm(managedRoot, { recursive: true, force: true, maxRetries: 3 })
    }
  })
})

const PRISM_HOST_BACKEND =
  process.platform === 'darwin'
    ? `macos-${process.arch === 'arm64' ? 'arm64' : 'x64'}`
    : process.platform === 'linux' && process.arch === 'x64'
      ? 'linux-cpu-x64'
      : null

describe.skipIf(!CAN_INSTALL_FAKE_BACKEND || PRISM_HOST_BACKEND === null)(
  'PrismML Bonsai through the owner',
  () => {
    it('answers the verdict, installs and activates the PrismML build, and checks the file a client downloaded, without fetching it', async () => {
      const tag = 'prism-b10754-2459f68'
      const repo = 'atomic-unit/Bonsai-gguf'
      const revision = 'c'.repeat(40)
      const file = 'Bonsai-PQ2_0.gguf'
      const sha = (b: Buffer) => createHash('sha256').update(b).digest('hex')
      const gguf = bonsaiLikeGguf({
        weightType: 142,
        bitsPerWeight: BPW.pq2_0,
        metadata: { 'prism.hadamard.version': 1 },
      })

      const scratch = await mkdtemp(join(tmpdir(), 'atomic-core-prism-unit-'))
      const packDir = join(scratch, `llama-${tag}`)
      await mkdir(packDir, { recursive: true })
      await writeFile(
        join(packDir, 'llama-server'),
        `#!/bin/sh\nif [ "$1" = "--version" ]; then echo "version: 10754 (2459f68)" >&2; exit 0; fi\n` +
          `exec ${JSON.stringify(process.execPath)} ${JSON.stringify(FAKE_LLAMA_SCRIPT)} "$@"\n`
      )
      await chmod(join(packDir, 'llama-server'), 0o755)
      await tarCreate({ gzip: true, file: join(scratch, 'pack.tar.gz'), cwd: scratch }, [`llama-${tag}`])
      const pack = await readFile(join(scratch, 'pack.tar.gz'))
      await rm(scratch, { recursive: true, force: true })

      const asset = `llama-${tag}-bin-${PRISM_HOST_BACKEND}.tar.gz`
      const served: Record<string, Buffer> = {
        'http://conf.test/manifest.json': Buffer.from(
          JSON.stringify({
            schema_version: 1,
            updated_at: '2026-10-05T00:00:00Z',
            upstream_repo: 'PrismML-Eng/llama.cpp',
            download_base: 'http://packs.test',
            releases: [
              {
                tag,
                commit: '2459f68b5c0eb26261fd5a81682004b93cd645ba',
                published_at: '2026-10-02T00:00:00Z',
                min_core_version: '0.1.0',
                notes_url: `https://example.test/${tag}`,
                capabilities: ['pq2_0', 'hadamard'],
                assets: [
                  {
                    backend: PRISM_HOST_BACKEND,
                    name: asset,
                    size: pack.length,
                    sha256: sha(pack),
                    validation: 'approved',
                  },
                ],
              },
            ],
          })
        ),
        'http://conf.test/rules.json': Buffer.from(
          JSON.stringify({
            schema_version: 1,
            updated_at: '2026-10-05T00:00:00Z',
            rules_version: 3,
            tensor_types: { '142': 'pq2_0' },
            metadata_capabilities: { 'prism.hadamard.version': 'hadamard' },
            upstream_capabilities: ['q1_0'],
            families: [
              {
                id: 'unit-bonsai',
                title: 'Unit Bonsai',
                repo,
                revision,
                default_packing: 'pq2_0',
                files: [
                  {
                    file,
                    size: gguf.length,
                    sha256: sha(gguf),
                    packing: 'pq2_0',
                    treatment: 'prism_required',
                    requires: ['pq2_0', 'hadamard'],
                    min_prism_build: 10754,
                    default: true,
                  },
                ],
              },
            ],
          })
        ),
        [`http://packs.test/${tag}/${asset}`]: pack,
        [`http://hub.test/${repo}/resolve/${revision}/${file}`]: gguf,
      }
      // The pack is held back until released, so a snapshot can be read while the engine downloads.
      let releasePack!: () => void
      const packGate = new Promise<void>((resolve) => (releasePack = resolve))
      const packUrl = `http://packs.test/${tag}/${asset}`
      const fetchImpl = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
        const url = String(input instanceof Request ? input.url : input)
        if (url === packUrl && (init?.method ?? 'GET') !== 'HEAD') {
          return new Response(
            new ReadableStream<Uint8Array>({
              async start(controller) {
                await packGate
                controller.enqueue(new Uint8Array(pack))
                controller.close()
              },
            }),
            { status: 200, headers: { 'content-length': String(pack.length) } }
          )
        }
        const body = served[url]
        return body
          ? new Response(new Uint8Array(body), {
              status: 200,
              headers: { 'content-length': String(body.length) },
            })
          : new Response('not found', { status: 404 })
      }) as typeof fetch

      const core = await createCore({
        fetch: fetchImpl,
        env: {
          ...process.env,
          ATOMIC_PRISM_MANIFEST_URL: 'http://conf.test/manifest.json',
          ATOMIC_PRISM_MODEL_RULES_URL: 'http://conf.test/rules.json',
        },
      })
      const call = (path: string, body?: unknown) =>
        fetch(`${core.control.url}/atomic/v1${path}`, {
          method: body === undefined ? 'GET' : 'POST',
          headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
          ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        })

      const verdict = (await (await call('/models/compatibility', { repo, file })).json()) as {
        outcome: string
      }
      expect(verdict.outcome).toBe('engine_required')

      // The client's part (change remove-model-downloads-from-core): the engine through the core…
      const installing = call('/backends/atomic-prism/install', {
        version: tag,
        backend: PRISM_HOST_BACKEND,
        task_id: 'unit-engine',
      })
      // While it downloads, the snapshot lists the engine download and has no model setups.
      await vi.waitFor(
        async () => {
          const snapshot = (await (await call('/snapshot')).json()) as {
            downloads: Array<{ taskId: string }>
          }
          expect(snapshot.downloads.map((d) => d.taskId)).toEqual(['unit-engine'])
          expect(snapshot).not.toHaveProperty('model_setups')
        },
        { timeout: 10_000 }
      )
      releasePack()
      const installed = await installing
      expect(installed.status).toBe(200)
      expect(((await (await call('/snapshot')).json()) as { downloads: unknown[] }).downloads).toEqual([])
      const activated = await call(`/engines/atomic-prism/builds/${tag}/${PRISM_HOST_BACKEND}/activate`, {})
      expect(activated.status).toBe(200)
      expect(core.settings.get('atomic-prism')['version_backend']).toBe(`${tag}/${PRISM_HOST_BACKEND}`)

      // …and the model file downloaded and registered by the client itself.
      const modelDir = join(core.registry('atomic-prism').modelsDir, 'atomic-unit', 'Bonsai-PQ2_0')
      await mkdir(modelDir, { recursive: true })
      await writeFile(join(modelDir, file), gguf)
      await core.registry('atomic-prism').write('atomic-unit/Bonsai-PQ2_0', {
        model_path: join(modelDir, file),
        name: 'Bonsai-PQ2_0',
        size_bytes: gguf.length,
        model_sha256: sha(gguf),
        embedding: false,
      })

      const onDisk = (await (
        await call('/models/compatibility', {
          model_id: 'atomic-unit/Bonsai-PQ2_0',
          provider: 'atomic-prism',
        })
      ).json()) as { outcome: string }
      expect(onDisk.outcome).toBe('compatible')

      // A client that skipped that check is still covered: the stock engine refuses the file before
      // anything starts, and the PrismML engine loads it.
      const upstream = await call('/models/llamacpp-upstream/atomic-unit/Bonsai-PQ2_0/load', {})
      expect(upstream.status).toBe(422)
      expect(((await upstream.json()) as { error: { code: string } }).error.code).toBe(
        'MODEL_ENGINE_INCOMPATIBLE'
      )
      expect(((await (await call('/sessions')).json()) as { sessions: unknown[] }).sessions).toEqual([])
      const prism = await call('/models/atomic-prism/atomic-unit/Bonsai-PQ2_0/load', {})
      expect(prism.status, await prism.clone().text()).toBe(200)
      expect(
        ((await (await call('/sessions')).json()) as { sessions: Array<{ provider: string }> }).sessions
      ).toEqual([expect.objectContaining({ provider: 'atomic-prism' })])

      const updates = await call('/backends/atomic-prism/updates', {})
      expect(updates.status).toBe(200)
      expect(await updates.json()).toMatchObject({ provider: 'atomic-prism', update_needed: false })

      // The core never asked for the model file, from the Hub or anywhere else.
      const asked = vi
        .mocked(fetchImpl)
        .mock.calls.map(([input]) => String(input instanceof Request ? input.url : input))
      expect(asked.filter((url) => url.includes(file))).toEqual([])
    })
  }
)

describe('engine builds through the owner', () => {
  it('keeps every build at start, says nothing, and answers the catalog from the manifest it is pointed at', async () => {
    // Two sd.cpp builds a previous core left: both stay, the newer one active.
    const own = async (tag: string, installedAtMs: number) => {
      const dir = join(data.root, 'diffusion', 'backends', tag, 'macos-arm64')
      await mkdir(dir, { recursive: true })
      // The server binary the listing looks for: `sd-server.exe` on Windows.
      await writeFile(join(dir, process.platform === 'win32' ? 'sd-server.exe' : 'sd-server'), 'bin')
      await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n')
      await writeFile(
        join(dir, 'install.json'),
        JSON.stringify({
          tag,
          backendId: 'macos-arm64',
          backend: 'metal',
          engine: 'sd-cpp',
          sha256: null,
          installedAtMs,
        })
      )
    }
    await own('master-883-137f740', 1)
    await own('master-900-abcdef0', 2)
    const manifest = join(data.root, 'sdcpp-manifest.json')
    await writeFile(
      manifest,
      JSON.stringify({
        tag_name: 'master-901-abcdef0',
        download_base: 'https://mirror.atomic.invalid/releases',
        assets: [{ backend: 'macos-arm64', name: 'sd.zip', sha256: 'a'.repeat(64), size: 1 }],
      })
    )
    const core = await createCore({
      env: { ...process.env, ATOMIC_SDCPP_MANIFEST_URL: pathToFileURL(manifest).href },
    })
    // Emitted before anyone could subscribe: read back from the replay ring.
    expect(
      (core.events.replayAfter(0) ?? [])
        .filter((record) => record.name === 'engine-build:changed')
        .map((r) => r.payload)
    ).toEqual([])
    expect(
      (core.events.replayAfter(0) ?? [])
        .filter((record) => record.name === 'engine:changed')
        .map((r) => r.payload)
    ).toEqual([])
    expect((await readdir(join(data.root, 'diffusion', 'backends'))).sort()).toEqual([
      'master-883-137f740',
      'master-900-abcdef0',
    ])
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
    const catalog = await client.engineBuildCatalog('sd-cpp', { force: true })
    expect(catalog.manifest).toMatchObject({ tag: 'master-901-abcdef0', source: 'remote' })
    expect(catalog.installed.map((b) => [b.tag, b.active])).toEqual([
      ['master-900-abcdef0', true],
      ['master-883-137f740', false],
    ])
  })
})

// A macOS 15 Apple Silicon host by the seam, on every runner but Windows (the launcher is a shell script):
// the coverage runner is macOS 14, where the real rule leaves the provider out.
describe.skipIf(process.platform === 'win32')(
  'foundry-local on the owner (change add-foundry-local, task 6.6)',
  () => {
    it('wires the runtime, the accelerators, the check and the engine host where the platform rule holds', async () => {
      const fakeHost = new URL('../../test/helpers/fake-foundry-host.mjs', import.meta.url).pathname
      const launcher = join(data.root, 'fake-foundry-host')
      await writeFile(
        launcher,
        `#!/bin/sh\nexec ${JSON.stringify(process.execPath)} ${JSON.stringify(fakeHost)} "$@"\n`
      )
      await chmod(launcher, 0o755)
      const gpuEp = 'webgpu'
      const gpuName = 'WebGpuExecutionProvider'
      const core = await AtomicCore.create({
        dataFolder: data.root,
        controlPort: 0,
        platform: 'darwin',
        foundryLocalHost: { arch: 'arm64', osRelease: '24.0.0' },
        env: {
          ...process.env,
          ATOMIC_FOUNDRY_HOST_TEST_COMMAND: launcher,
          FAKE_FOUNDRY_EPS: gpuName,
        },
      })
      cores.push(core)
      const call = (path: string, init: RequestInit = {}) =>
        fetch(`${core.control.url}/atomic/v1${path}`, {
          ...init,
          headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
        }).then((r) => r.json() as Promise<Record<string, unknown>>)

      expect(await call('/runtimes/foundry-local/accelerators')).toMatchObject({ installed: false })
      expect(
        await call('/models/foundry-local/check', {
          method: 'POST',
          body: JSON.stringify({ execution_provider: gpuEp, device: 'gpu' }),
        })
      ).toMatchObject({ verdict: 'engine-not-installed' })

      // A build as the engine-builds install leaves it, and a GPU variant as the app's installer does.
      const platformId = 'macos-arm64'
      const build = join(data.root, 'foundry-local', 'backends', 'v2.1.0', platformId)
      await mkdir(join(build, 'lib'), { recursive: true })
      await writeFile(join(build, 'lib', 'libfoundry_local.dylib'), 'dylib')
      await writeFile(join(build, '.atomic-owned'), 'atomic-chat\n')
      await writeFile(
        join(build, 'install.json'),
        JSON.stringify({
          tag: 'v2.1.0',
          backendId: platformId,
          installedAtMs: 1,
          publishedAt: '2026-09-30T00:43:42Z',
          cApiVersion: 2,
        })
      )
      const model = join(data.root, 'foundry-local', 'models', 'fl-gpu')
      await mkdir(model, { recursive: true })
      await writeFile(join(model, 'genai_config.json'), '{}')
      await writeFile(
        join(model, 'model.yml'),
        `model_path: foundry-local/models/fl-gpu\nname: fl-gpu\nsize_bytes: 1\nfoundry_local:\n  model_id: m\n  variant_id: fl-gpu\n  execution_provider: ${gpuEp}\n  device: gpu\n`
      )

      expect(await call('/runtimes/foundry-local/accelerators')).toMatchObject({
        installed: true,
        accelerators: [{ name: gpuName, prepared: false }],
      })
      await expect(core.load('foundry-local', 'fl-gpu')).rejects.toMatchObject({
        code: 'FOUNDRY_LOCAL_ACCELERATOR_NOT_PREPARED',
      })
      expect(
        await call('/runtimes/foundry-local/accelerators/prepare', { method: 'POST', body: '{}' })
      ).toEqual({
        accelerators: [{ name: gpuName, prepared: true }],
      })
      expect(
        await call('/models/foundry-local/check', {
          method: 'POST',
          body: JSON.stringify({ execution_provider: gpuEp, device: 'gpu' }),
        })
      ).toMatchObject({ verdict: 'ok', accelerator: gpuName })

      const session = await core.load('foundry-local', 'fl-gpu')
      expect(session.api_key.length).toBeGreaterThan(20)
      expect(core.registry('foundry-local').modelsDir).toBe(join(data.root, 'foundry-local', 'models'))
      const versions = (await call('/engines/versions', {
        method: 'POST',
        body: '{}',
      })) as unknown as EngineVersionsResponse
      expect(versions.engines.find((entry) => entry.engine === 'foundry-local')?.builds).toEqual([
        expect.objectContaining({ version: 'v2.1.0', in_use: true }),
      ])
      expect(await core.unload('foundry-local', 'fl-gpu')).toMatchObject({ success: true })
    })
  }
)

// The same macOS 15 Apple Silicon seam for LiteRT-LM (macOS 12+), with an Intel NPU by its test seam
// so the accelerator's wiring runs too.
describe.skipIf(process.platform === 'win32')(
  'litert-lm on the owner (change add-litert-lm-runtime, task 6.6)',
  () => {
    it('wires the runtime, the accelerator, the check and the engine host where the platform rule holds', async () => {
      const fakeHost = new URL('../../test/helpers/fake-litert-host.mjs', import.meta.url).pathname
      const launcher = join(data.root, 'fake-litert-host')
      await writeFile(
        launcher,
        `#!/bin/sh\nexec ${JSON.stringify(process.execPath)} ${JSON.stringify(fakeHost)} "$@"\n`
      )
      await chmod(launcher, 0o755)
      const manifest = join(data.root, 'litert-lm-manifest.json')
      await writeFile(
        manifest,
        JSON.stringify({
          schema_version: 1,
          releases: [
            {
              version: '0.18.1',
              published_at: '2026-10-19T22:44:33Z',
              min_core_version: '0.1.0',
              abi: 1,
              assets: [
                {
                  platform: 'macos-arm64',
                  url: 'https://files.pythonhosted.org/packages/a/litert_lm_api-0.18.1-py3-none-macosx_12_0_arm64.whl',
                  name: 'litert_lm_api-0.18.1-py3-none-macosx_12_0_arm64.whl',
                  size: 1,
                  sha256: 'e'.repeat(64),
                },
              ],
              accelerators: [
                {
                  id: 'openvino',
                  platform: 'win-x64',
                  version: '2026.4.1',
                  url: 'https://files.pythonhosted.org/packages/o/openvino-2026.4.1-22982-cp312-cp312-win_amd64.whl',
                  name: 'openvino-2026.4.1-22982-cp312-cp312-win_amd64.whl',
                  size: 1,
                  sha256: 'f'.repeat(64),
                },
              ],
            },
          ],
        })
      )
      const core = await AtomicCore.create({
        dataFolder: data.root,
        controlPort: 0,
        platform: 'darwin',
        foundryLocalHost: { arch: 'arm64', osRelease: '24.0.0' },
        env: {
          ...process.env,
          ATOMIC_LITERT_HOST_TEST_COMMAND: launcher,
          ATOMIC_LITERT_LM_MANIFEST_URL: pathToFileURL(manifest).href,
          ATOMIC_LITERT_LM_TEST_NPU: 'intel-lnl',
        },
      })
      cores.push(core)
      const call = (path: string, init: RequestInit = {}) =>
        fetch(`${core.control.url}/atomic/v1${path}`, {
          ...init,
          headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
        }).then((r) => r.json() as Promise<Record<string, unknown>>)

      expect(await call('/runtimes/litert-lm/accelerators')).toMatchObject({
        installed: false,
        accelerators: [],
      })
      expect(
        await call('/models/litert-lm/check', { method: 'POST', body: JSON.stringify({ backend: 'cpu' }) })
      ).toMatchObject({ verdict: 'engine-not-installed' })

      // A build as the engine-builds install leaves it, and a CPU variant as a client does.
      const build = join(data.root, 'litert-lm', 'backends', '0.18.1', 'macos-arm64')
      await mkdir(join(build, 'lib'), { recursive: true })
      await writeFile(join(build, 'lib', 'liblitert-lm.dylib'), 'dylib')
      await writeFile(join(build, '.atomic-owned'), 'atomic-chat\n')
      await writeFile(
        join(build, 'install.json'),
        JSON.stringify({
          tag: '0.18.1',
          backendId: 'macos-arm64',
          installedAtMs: 1,
          publishedAt: '2026-10-19T22:44:33Z',
          abi: 1,
        })
      )
      const model = join(data.root, 'litert-lm', 'models', 'lr-cpu')
      await mkdir(model, { recursive: true })
      await writeFile(join(model, 'm.litertlm'), 'litertlm')
      await writeFile(
        join(model, 'model.yml'),
        `model_path: litert-lm/models/lr-cpu/m.litertlm\nname: lr-cpu\nsize_bytes: 8\nlitert_lm:\n  model_id: m\n  variant_id: lr-cpu\n  backend: cpu\n  repo: o/r\n  revision: ${'a'.repeat(40)}\n  file: m.litertlm\n  tools: true\n  reasoning: false\n  vision: false\n  source: curated\n`
      )

      expect(await call('/runtimes/litert-lm/accelerators')).toMatchObject({
        installed: true,
        npu: 'intel-lnl',
        accelerators: [{ name: 'openvino', version: '2026.4.1', prepared: false }],
      })
      // A proxy the downloader refuses before any network: the prepare fails, and says why.
      const prepared = await call('/runtimes/litert-lm/accelerators/prepare', {
        method: 'POST',
        body: JSON.stringify({ proxy: { url: 'ftp://127.0.0.1:9' } }),
      })
      expect(prepared).toMatchObject({
        accelerators: [{ name: 'openvino', prepared: false, reason: expect.any(String) }],
      })
      expect(
        await call('/models/litert-lm/check', {
          method: 'POST',
          body: JSON.stringify({ model_id: 'lr-cpu' }),
        })
      ).toMatchObject({ verdict: 'ok', metadata: { backends: ['cpu', 'gpu'] } })

      const session = await core.load('litert-lm', 'lr-cpu')
      expect(session.api_key.length).toBeGreaterThan(20)
      expect(core.registry('litert-lm').modelsDir).toBe(join(data.root, 'litert-lm', 'models'))
      const versions = (await call('/engines/versions', {
        method: 'POST',
        body: '{}',
      })) as unknown as EngineVersionsResponse
      expect(versions.engines.find((entry) => entry.engine === 'litert-lm')?.builds).toEqual([
        expect.objectContaining({ version: '0.18.1', in_use: true }),
      ])
      expect(await core.unload('litert-lm', 'lr-cpu')).toMatchObject({ success: true })
    })
  }
)

// GenieX (change add-geniex-runtime, task 6.6): the Snapdragon X seam, with the fake host in place of
// `geniex-host`, so the runtime, the devices, the check and the engine host are wired and run.
describe.skipIf(process.platform === 'win32')(
  'geniex on the owner (change add-geniex-runtime, task 6.6)',
  () => {
    it('wires the runtime, the devices, the check and the engine host where the chip rule holds', async () => {
      const fakeHost = new URL('../../test/helpers/fake-geniex-host.mjs', import.meta.url).pathname
      const launcher = join(data.root, 'fake-geniex-host')
      await writeFile(
        launcher,
        `#!/bin/sh\nexec ${JSON.stringify(process.execPath)} ${JSON.stringify(fakeHost)} "$@"\n`
      )
      await chmod(launcher, 0o755)
      const core = await AtomicCore.create({
        dataFolder: data.root,
        controlPort: 0,
        platform: 'darwin',
        env: {
          ...process.env,
          ATOMIC_GENIEX_HOST_TEST_COMMAND: launcher,
          ATOMIC_GENIEX_TEST_CHIP: 'x-elite',
        },
      })
      cores.push(core)
      const call = (path: string, init: RequestInit = {}) =>
        fetch(`${core.control.url}/atomic/v1${path}`, {
          ...init,
          headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
        }).then((r) => r.json() as Promise<Record<string, unknown>>)

      expect(await call('/runtimes/geniex/accelerators')).toEqual({
        installed: false,
        build: null,
        chip: 'x-elite',
        accelerators: [],
        error: null,
      })
      expect(
        await call('/models/geniex/check', {
          method: 'POST',
          body: JSON.stringify({ plugin: 'llama_cpp', device: 'npu' }),
        })
      ).toMatchObject({
        verdict: 'engine-not-installed',
      })
      expect(
        await call('/models/geniex/check', {
          method: 'POST',
          body: JSON.stringify({ plugin: 'qairt', device: 'npu', chip: 'x2-elite' }),
        })
      ).toMatchObject({
        verdict: 'platform-unsupported',
      })

      // A build as the engine-builds install leaves it (its probe found the NPU and the GPU), and a GGUF model as a client does.
      const build = join(data.root, 'geniex', 'backends', '0.9.3', 'win-arm64')
      await mkdir(join(build, 'lib'), { recursive: true })
      await writeFile(join(build, 'lib', 'geniex.dll'), 'dll')
      await writeFile(join(build, '.atomic-owned'), 'atomic-chat\n')
      await writeFile(
        join(build, 'install.json'),
        JSON.stringify({
          tag: '0.9.3',
          backendId: 'win-arm64',
          installedAtMs: 1,
          publishedAt: '2026-10-19T23:09:06Z',
          abi: 1,
          libraryVersion: '0.9.3',
          devices: ['HTP0', 'GPUOpenCL', 'CPU'],
        })
      )
      const model = join(data.root, 'geniex', 'models', 'qwen3-4b')
      await mkdir(model, { recursive: true })
      await writeFile(join(model, 'Qwen3-4B-Q4_0.gguf'), 'gguf')
      await writeFile(
        join(model, 'model.yml'),
        `model_path: geniex/models/qwen3-4b/Qwen3-4B-Q4_0.gguf\nname: qwen3-4b\nsize_bytes: 4\ngeniex:\n  model_id: qwen3-4b\n  variant_id: qwen3-4b\n  plugin: llama_cpp\n  backend: npu\n  repo: unsloth/Qwen3-4B-GGUF\n  revision: ${'a'.repeat(40)}\n  file: Qwen3-4B-Q4_0.gguf\n  context_length: 40960\n  tools: true\n  reasoning: true\n  vision: false\n  source: curated\n`
      )

      expect(await call('/runtimes/geniex/accelerators')).toMatchObject({
        installed: true,
        build: '0.9.3/win-arm64',
        accelerators: [
          { name: 'npu', device: 'npu', prepared: true },
          { name: 'gpu', device: 'gpu', prepared: true },
        ],
      })
      expect(
        await call('/runtimes/geniex/accelerators/prepare', { method: 'POST', body: '{}' })
      ).toMatchObject({
        accelerators: [
          { name: 'npu', prepared: true },
          { name: 'gpu', prepared: true },
        ],
      })
      expect(
        await call('/models/geniex/check', { method: 'POST', body: JSON.stringify({ model_id: 'qwen3-4b' }) })
      ).toMatchObject({
        verdict: 'ok',
        metadata: { kind: 'gguf', quantization: 'Q4_0' },
      })
      expect(
        await call('/models/geniex/check', {
          method: 'POST',
          body: JSON.stringify({
            path: join(data.root, 'elsewhere.gguf'),
            plugin: 'llama_cpp',
            device: 'cpu',
          }),
        })
      ).toMatchObject({
        error: { code: 'INVALID_ARGUMENT' },
      })

      const session = await core.load('geniex', 'qwen3-4b')
      expect(session.api_key.length).toBeGreaterThan(20)
      expect(core.registry('geniex').modelsDir).toBe(join(data.root, 'geniex', 'models'))
      const versions = (await call('/engines/versions', {
        method: 'POST',
        body: '{}',
      })) as unknown as EngineVersionsResponse
      expect(versions.engines.find((entry) => entry.engine === 'geniex')?.builds).toEqual([
        expect.objectContaining({ version: '0.9.3', in_use: true }),
      ])
      expect(await core.unload('geniex', 'qwen3-4b')).toMatchObject({ success: true })
    })

    it('registers nothing without the chip: no runtime, no engine, routes answer PROVIDER_NOT_FOUND', async () => {
      const core = await AtomicCore.create({
        dataFolder: data.root,
        controlPort: 0,
        platform: 'darwin',
        env: { ...process.env },
      })
      cores.push(core)
      expect(() => core.runtime('geniex')).toThrow(/Unknown provider/)
      const response = await fetch(`${core.control.url}/atomic/v1/runtimes/geniex/accelerators`, {
        headers: { authorization: `Bearer ${core.controlToken}` },
      })
      expect(response.status).toBe(404)
      const versions = (await (
        await fetch(`${core.control.url}/atomic/v1/engines/versions`, {
          method: 'POST',
          headers: { 'authorization': `Bearer ${core.controlToken}`, 'content-type': 'application/json' },
          body: '{}',
        })
      ).json()) as EngineVersionsResponse
      expect(versions.engines.map((entry) => entry.engine)).not.toContain('geniex')
    })
  }
)

it.skipIf(process.platform === 'win32')(
  'installs the FLM engine through the control API before driver preparation, without fetching model files',
  async () => {
    const r = flmRelease()
    const asset = r.assets[1]!
    const identity = JSON.stringify({
      local_only_protocol: 1,
      atomic_revision: 1,
      upstream_commit: r.upstream_commit,
    })
    const pack = await launcherArchive(data.root, 'flm.tar.gz', {
      flm: `[ "$*" = 'atomic-capabilities --json' ] || exit 2\necho '${identity}'`,
    })
    Object.assign(asset, { sha256: pack.sha256, size: pack.size })
    const manifest = join(data.root, 'flm.json')
    await writeFile(manifest, JSON.stringify({ schema_version: 1, releases: [r] }))
    const downloads: string[] = []
    const core = await createCore({
      platform: 'linux',
      foundryLocalHost: { arch: 'x64', glibcVersion: '2.39' },
      env: { ATOMIC_FASTFLOWLM_MANIFEST_URL: pathToFileURL(manifest).href },
      hardware: { fastFlowLm: { fs: linuxFastFlowLmPci() } },
      fetch: async (input) => {
        if (String(input) !== asset.url) return new Response(null, { status: 404 })
        downloads.push(String(input))
        return new Response(new Uint8Array(pack.body), { headers: { 'Content-Length': String(pack.size) } })
      },
    })
    const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
    const models = data.layout.provider('fastflowlm').modelsDir
    await mkdir(models, { recursive: true })
    await writeFile(join(models, 'client-owned'), 'keep')
    expect(await client.updateEngine('fastflowlm', { task_id: 'engine-only' })).toMatchObject({
      updated: true,
      active: { version: r.version, variant: asset.platform },
    })
    expect((await client.engineBuildCatalog('fastflowlm')).active?.tag).toBe(r.version)
    expect(
      await client.checkFastFlowLmModel({ descriptor: parseFastFlowLmDescriptor(qwen3Candidate.definition) })
    ).toMatchObject({ verdict: 'environment-not-ready' })
    expect(downloads).toEqual([asset.url])
    expect(await readdir(models)).toEqual(['client-owned'])
    expect(await readFile(join(models, 'client-owned'), 'utf8')).toBe('keep')
  }
)

it('discovers an installer commit immediately and checks it by ID or directory through the authenticated client', async () => {
  const core = await createCore({
    platform: 'linux',
    hardware: { fastFlowLm: { fs: linuxFastFlowLmPci() } },
    foundryLocalHost: { arch: 'x64', glibcVersion: '2.39' },
  })
  const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
  const registry = core.registry('fastflowlm')
  expect(await registry.list()).toEqual([])
  const { dir, metadata } = await writeFlmInstallation(data.root)
  expect((await registry.list()).map((m) => m.id)).toEqual([metadata.variant_id])
  const caps = await fetch(
    core.control.url + '/atomic/v1/models/fastflowlm/' + metadata.variant_id + '/capabilities',
    {
      headers: { authorization: 'Bearer ' + core.controlToken },
    }
  )
  expect(caps.status).toBe(200)
  expect(await caps.json()).toEqual({
    modelId: metadata.variant_id,
    maxCtxTrain: 32768,
    // FastFlowLM runs a model at the window its model.yml declares.
    contextPlan: { recommendedCtx: 32768, maxCtx: 32768, trainedCtx: 32768, basis: 'model' },
    mmprojExists: false,
    isEmbedding: false,
    isDecision: false,
    vision: false,
    audio: false,
    gemmaMtp: false,
    dflash: false,
    dflashDrafts: [],
  })
  for (const request of [{ model_id: metadata.variant_id }, { path: dir }]) {
    expect(await client.checkFastFlowLmModel(request)).toMatchObject({
      verdict: 'engine-not-installed',
      metadata,
    })
  }
  await rm(join(dir, 'tokenizer.json'))
  expect(await client.checkFastFlowLmModel({ model_id: metadata.variant_id })).toMatchObject({
    verdict: 'invalid-installation',
    metadata: null,
  })
  expect(await registry.list()).toEqual([])
})

it('uses the registered hardware probe and saved GPU selection for a Strata check', async () => {
  const release = parseStrataManifest(strataManifest, CORE_VERSION).releases[0]!
  const variant = release.variants[0]!
  const dir = join(data.layout.provider('strata').backendsDir, release.release_id, variant.id)
  const inventory = '{}'
  if (variant.bundle.source === 'upstream') throw new Error('Expected hosted Strata fixture')
  variant.bundle.bundle_manifest_sha256 = createHash('sha256').update(inventory).digest('hex')
  await mkdir(join(dir, 'control/python/bin'), { recursive: true })
  await writeFile(join(dir, variant.bundle.python), '')
  await writeFile(join(dir, 'bundle.json'), inventory)
  await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n')
  await writeFile(
    join(dir, 'install.json'),
    JSON.stringify({ release, variant_id: variant.id, installed_at_ms: 1 })
  )

  const core = await createCore({
    platform: 'darwin',
    hardware: {
      probe: async () => ({
        info: {
          cpu: { name: 'Apple M4', core_count: 4, arch: 'aarch64', extensions: [], extensions_known: true },
          os_type: 'macos',
          os_name: 'macOS 15.4',
          total_memory: 64 * 1024,
          gpus: [],
        },
        warnings: [],
      }),
    },
  })
  const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
  const descriptor = parseStrataDescriptor(strataCatalog.models['strata-qwen38-iq3-xxs'].definition)
  const check = () => client.checkStrataModel({ descriptor })
  expect((await check()).compatible_devices).toEqual([
    { gpu_id: 'apple:0', backend: 'metal', variant_id: variant.id },
  ])
  const response = await fetch(core.control.url + '/atomic/v1/settings/strata', {
    method: 'PATCH',
    headers: { 'authorization': 'Bearer ' + core.controlToken, 'content-type': 'application/json' },
    body: JSON.stringify({ values: { gpu_id: 'another-gpu' } }),
  })
  expect(response.ok).toBe(true)
  expect(await check()).toMatchObject({ verdict: 'platform-unsupported', compatible_devices: [] })
})

it('retains an unresolved Strata GPU and build across core restart', async () => {
  const { StrataProcessJournal } = await import('../runtime/strata/index.js')
  const journal = await StrataProcessJournal.open(join(data.layout.core.dir, 'strata'), 'strata-v1')
  const generation = 'a'.repeat(32)
  await journal.begin({
    generation,
    profile: 'atomic-' + generation,
    modelId: 'previous-model',
    cards: ['test-gpu'],
    build: join(data.root, 'missing-build'),
    core: { pid: process.pid, startId: 'unknown', instanceId: 'previous-core' },
  })
  const core = await createCore()
  const runtime = core.runtime('strata')
  expect(runtime.list()).toEqual([])
  expect(runtime.gpuOccupancy?.()).toMatchObject([
    { model_id: 'previous-model', cards: ['test-gpu'], state: 'stop-unconfirmed' },
  ])
  await expect(runtime.load('previous-model')).rejects.toMatchObject({ code: 'GPU_BUSY' })
  expect((await runtime.unload('previous-model')).success).toBe(false)
})

it('exposes Atomic Engine build, compatible shared model and capability routes through the core', async () => {
  const core = await createCore({
    platform: 'darwin',
    hardware: {
      probe: async () => ({
        info: {
          os_type: 'macos',
          os_name: 'macOS 15.4',
          total_memory: 32768,
          cpu: { name: 'Apple M3', arch: 'arm64', core_count: 8, extensions: [], extensions_known: true },
          gpus: [],
        },
        warnings: [],
      }),
    },
  })
  const { tag, variants } = atomicEngineFixture.releases[0]!
  const variant = variants[0]!,
    id = variant.quants[0]!.model_id
  const headers = { 'authorization': 'Bearer ' + core.controlToken, 'content-type': 'application/json' }
  const call = (path: string, method = 'GET', body?: unknown) =>
    fetch(core.control.url + '/atomic/v1' + path, {
      method,
      headers,
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    })
  const check = () => call('/models/atomic-engine/check', 'POST', { model_id: id })
  const capabilities = () => call('/models/atomic-engine/' + id + '/capabilities')
  expect(await (await check()).json()).toEqual({ supported_host: true, quants: [], models: [] })
  expect((await capabilities()).ok).toBe(false)
  const dir = join(data.layout.provider('atomic-engine').backendsDir, tag, variant.target)
  await mkdir(dir, { recursive: true })
  await writeFile(
    join(dir, 'install.json'),
    JSON.stringify({ release: atomicEngineFixture.releases[0], installed_at: 1 })
  )
  await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n')
  await data.writeModel(id, {}, { ggufBytes: Buffer.from('weights') })
  expect(await (await check()).json()).toMatchObject({
    models: [{ id, capabilities: { vision: false, tools: true } }],
  })
  expect(await (await capabilities()).json()).toMatchObject({
    modelId: id,
    maxCtxTrain: 8192,
    tools: true,
    vision: false,
  })
  await expect(
    core.runtime('atomic-engine').load(id, { overrides: { context_length: 100000 } })
  ).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' })
})
describe('RTX Spark core load', () => {
  it('ignores candidates and old releases, reuses approved ARM64 CUDA and refuses incomplete weights', async () => {
    const p = sparkRecipes[1]!
    const release = (tag: string, validation: 'approved' | 'candidate' = 'approved') => ({
      tag,
      min_core_version: '0.0.0',
      assets: [
        {
          name: 'llama-' + tag + '-bin-win-cuda-13.5-arm64.zip',
          validation,
          sha256: 'a'.repeat(64),
          size: 10,
        },
      ],
    })
    const releases = [release('b12947'), release('b13500', 'candidate')]
    const catalog = vi
      .spyOn(UpstreamReleasesCatalogService.prototype, 'catalog')
      .mockResolvedValue({ source: 'session-cache', catalog: { schema_version: 1, releases } })
    const installed = vi.spyOn(BackendService.prototype, 'isInstalled').mockResolvedValue(true)
    try {
      const core = await createCore({
        hardware: {
          probe: async () => ({
            info: {
              ...HARNESS_PROBE_INFO,
              cpu: { ...HARNESS_PROBE_INFO.cpu, arch: 'aarch64' },
              os_type: 'windows',
              total_memory: 32955,
              installed_memory: 65536,
              gpus: [
                {
                  name: 'NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)',
                  vendor: 'NVIDIA',
                  total_memory: 31232,
                  uuid: 'fixture',
                  driver_version: '620.91',
                  nvidia_info: { index: 0, compute_capability: '12.1' },
                  vulkan_info: null,
                },
              ],
            },
            warnings: [],
          }),
        },
      })
      const load = () => core.load('llamacpp-upstream', p.id)
      await data.writeModel(p.id, { rtx_spark_recipe: p.recipe, mmproj_path: 'mmproj.gguf' })
      const caps = () =>
        fetch(core.control.url + '/atomic/v1/models/llamacpp-upstream/' + p.id + '/capabilities', {
          headers: { authorization: 'Bearer ' + core.controlToken },
        }).then((r) => r.json())
      expect(await caps()).toMatchObject({
        rtxSparkRecipe: p.recipe,
        contextPlan: { recommendedCtx: 138240 },
      })
      await expect(load()).rejects.toThrow(/b12948/)
      releases.push(release('b13171'), release('b12948'))
      await expect(load()).rejects.toThrow(/incomplete RTX Spark/)
      expect(installed).toHaveBeenCalledWith('b13171', 'win-cuda-13.5-arm64')
    } finally {
      catalog.mockRestore()
      installed.mockRestore()
    }
  })
})
