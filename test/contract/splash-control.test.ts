import { createHash, randomUUID } from 'node:crypto'
import { mkdir, readFile, realpath, symlink, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { expect, it, vi } from 'vitest'
import { CoreClient } from '../../src/client/index.js'
import baseline from '../../src/client/model-catalog-baseline.json' with { type: 'json' }
import type { SessionInfo, SplashPrepareRequest } from '../../src/contracts/index.js'
import { SplashOperations, SplashRuntime } from '../../src/runtime/splash/index.js'
import collection from '../fixtures/splash/catalog-collection.json' with { type: 'json' }
import { createCore, HARNESS_PROBE_INFO, useCoreHarness } from '../helpers/core-harness.js'

useCoreHarness()

it('projects Splash profiles and live capabilities, and stops a reader before owner maintenance', async () => {
  const catalogUrl = 'https://catalog.example/splash.json'
  const fetchCatalog = vi.fn<typeof fetch>(async (url) => {
    expect(String(url)).toBe(catalogUrl)
    return Response.json({
      ...baseline,
      collections: { ...baseline.collections, 'splash-models': collection },
    })
  })
  const core = await createCore({
    platform: 'darwin',
    hardware: {
      probe: async () => ({
        info: {
          ...HARNESS_PROBE_INFO,
          os_type: 'macos',
          os_name: 'macOS 26.4',
          cpu: { ...HARNESS_PROBE_INFO.cpu, arch: 'arm64', name: 'Apple M3' },
        },
        warnings: [],
      }),
    },
    fetch: fetchCatalog,
    env: { ATOMIC_MODEL_CATALOG_URL: catalogUrl },
  })
  const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
  const owner = { provider: 'llamacpp-upstream', model_id: 'source', variant_id: 'q8' } as const
  const descriptor: SplashPrepareRequest['descriptor'] = {
    owner,
    model_id: 'splash-reader',
    variant_id: 'q8',
    family: 'Qwen4-35B-A3B',
    format: 'gguf',
    quant: 'Q8_0',
    profile_id: 'qwen4-shared-ple-q8',
    language_only: true,
    files: [],
  }
  const registry = core.registry('llamacpp-upstream')
  const modelPath = join(registry.modelsDir, owner.model_id, 'model.gguf')
  await registry.write(owner.model_id, { model_path: modelPath })
  await writeFile(modelPath, 'GGUF')
  const checked = await client.checkSplashModel({ descriptor })
  expect(checked.choices?.map(({ profile_id }) => profile_id)).toEqual([
    'qwen4-shared-ple-bf16',
    'qwen4-shared-ple-q8',
  ])
  expect(fetchCatalog).toHaveBeenCalledOnce()

  const modelId = descriptor.model_id
  const capabilityRoute = '/models/splash/' + modelId + '/capabilities'
  await expect(client.request('GET', capabilityRoute)).rejects.toMatchObject({ code: 'MODEL_NOT_FOUND' })
  const binding = vi.spyOn(SplashOperations.prototype, 'launchBinding').mockReturnValue({
    model_id: modelId,
    variant_id: descriptor.variant_id,
    owner,
    fingerprint: 'a'.repeat(64),
    release_id: 'splash-1.8.0-r1',
    descriptor,
    preparedPath: modelPath,
  })
  const capabilities = vi.spyOn(SplashRuntime.prototype, 'capabilities')
  const session: SessionInfo = {
    model_id: modelId,
    model_path: modelPath,
    pid: process.pid,
    port: 4321,
    api_key: 'fixture-key',
    is_embedding: false,
  }
  const list = vi.spyOn(SplashRuntime.prototype, 'list').mockReturnValue([session])
  const unload = vi.spyOn(SplashRuntime.prototype, 'unload').mockImplementation(async () => {
    list.mockReturnValue([])
    return { success: true }
  })
  try {
    expect(await client.request('GET', capabilityRoute)).toMatchObject({
      modelId,
      dflash: true,
      vision: false,
      tools: false,
    })
    capabilities.mockReturnValue({
      instanceId: 'a'.repeat(24),
      contextLength: 4096,
      trainedContext: 8192,
      vision: true,
      tools: true,
      reasoning: true,
      structuredOutput: true,
      variant: descriptor.variant_id,
      owner,
    })
    expect(await client.request('GET', capabilityRoute)).toMatchObject({
      contextPlan: { maxCtx: 4096, recommendedCtx: 4096, basis: 'engine' },
      maxCtxTrain: 8192,
      vision: true,
      tools: true,
      reasoning: true,
      structured_output: true,
    })

    const preview = await client.beginSplashMaintenance({
      action: 'remove',
      expected_version: checked.owner_version!,
      request_id: 'stop-reader',
      owner,
    })
    const permit = randomUUID()
    await client.confirmSplashMaintenance(preview.operation_id, {
      revision: preview.revision,
      dependencies: preview.dependencies,
      executor_pid: process.pid,
      permit,
    })
    expect(unload).toHaveBeenCalledExactlyOnceWith(modelId)
    await client.decideSplashMaintenance(preview.operation_id, { permit, ready: false })
    await client.finishSplashMaintenance(preview.operation_id, { permit, executor_pid: process.pid })
  } finally {
    unload.mockRestore()
    list.mockRestore()
    capabilities.mockRestore()
    binding.mockRestore()
  }
})

it('authenticates the Splash control API and recovers durable operations in the regular snapshot', async () => {
  const hardware = {
    probe: async () => ({
      info: {
        ...HARNESS_PROBE_INFO,
        os_type: 'macos' as const,
        os_name: 'macOS 26.4',
        cpu: { ...HARNESS_PROBE_INFO.cpu, arch: 'arm64', name: 'Apple M3' },
      },
      warnings: [],
    }),
  }
  const offline = vi.fn<typeof fetch>().mockRejectedValue(new Error('Network access forbidden by fixture'))
  const core = await createCore({ hardware, platform: 'darwin', fetch: offline })
  const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
  const unauthenticated = new CoreClient({ baseUrl: core.control.url, token: 'wrong-token' })
  const request: SplashPrepareRequest = {
    request_id: 'p1',
    expected_fingerprint: 'a'.repeat(64),
    descriptor: {
      owner: { provider: 'external', model_id: 'source', variant_id: 'q4' },
      model_id: 'splash-qwen',
      variant_id: 'q4',
      family: 'Qwen4-35B-A3B',
      format: 'gguf',
      quant: 'Q4_K_M',
      language_only: true,
      files: [],
    },
  }
  await expect(
    unauthenticated.request('POST', '/models/splash/check', { descriptor: request.descriptor })
  ).rejects.toMatchObject({ code: 'UNAUTHORIZED' })
  expect(await client.checkSplashModel({ descriptor: request.descriptor })).toMatchObject({
    compatibility: 'needs-local-check',
    missing_roles: ['weight', 'config'],
    fingerprint: null,
  })
  await expect(client.request('POST', '/models/splash/download', {})).rejects.toMatchObject({
    message: expect.stringMatching(/No such control route/),
  })
  const operation = await client.prepareSplashModel(request)
  expect((await client.prepareSplashModel(request)).operation_id).toBe(operation.operation_id)
  await expect(
    client.prepareSplashModel({ ...request, expected_fingerprint: 'b'.repeat(64) })
  ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
  await vi.waitFor(async () =>
    expect(await client.splashOperation(operation.operation_id)).toMatchObject({
      phase: 'failed',
      error: { code: 'UNSUPPORTED_BACKEND' },
      revision: 2,
    })
  )
  expect((await client.snapshot()).splash_operations?.[0]).toMatchObject({
    operation_id: operation.operation_id,
    revision: 2,
  })
  await core.shutdown()
  const restarted = await createCore({ hardware, platform: 'darwin', fetch: offline })
  const next = new CoreClient({ baseUrl: restarted.control.url, token: restarted.controlToken })
  expect(await next.cancelSplashOperation(operation.operation_id)).toMatchObject({
    phase: 'failed',
    revision: 2,
  })
})

it('blocks registry mutation during an authorized owner operation and releases it after rollback is verified', async () => {
  const hardware = {
    probe: async () => ({
      info: {
        ...HARNESS_PROBE_INFO,
        os_type: 'macos' as const,
        os_name: 'macOS 26.4',
        cpu: { ...HARNESS_PROBE_INFO.cpu, arch: 'arm64', name: 'Apple M3' },
      },
      warnings: [],
    }),
  }
  const offline = vi.fn<typeof fetch>().mockRejectedValue(new Error('Network access forbidden by fixture'))
  const core = await createCore({ hardware, platform: 'darwin', fetch: offline })
  const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
  const registry = core.registry('mlx')
  await registry.write('mlx-owner', { model_path: 'mlx/models/mlx-owner/config.json' })
  const descriptor: SplashPrepareRequest['descriptor'] = {
    owner: { provider: 'mlx', model_id: 'mlx-owner', variant_id: 'q4' },
    model_id: 'splash-qwen',
    variant_id: 'q4',
    family: 'Qwen4-35B-A3B',
    format: 'mlx',
    quant: '4bit',
    language_only: true,
    files: [],
  }
  const check = await client.checkSplashModel({ descriptor })
  expect(check.owner_version).toMatch(/^[a-f0-9]{64}$/)
  const preview = await client.beginSplashMaintenance({
    request_id: 'remove',
    owner: descriptor.owner,
    expected_version: check.owner_version!,
    action: 'remove',
  })
  const held = await client.confirmSplashMaintenance(preview.operation_id, {
    revision: preview.revision,
    dependencies: preview.dependencies,
    executor_pid: process.pid,
  })
  expect(held).toMatchObject({ phase: 'authorized', permit: expect.any(String) })
  await expect(registry.remove('mlx-owner')).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
  expect(
    await client.decideSplashMaintenance(preview.operation_id, { permit: held.permit!, ready: false })
  ).toMatchObject({ decision: 'rollback', phase: 'decided' })
  expect(
    await client.finishSplashMaintenance(preview.operation_id, {
      permit: held.permit!,
      executor_pid: process.pid,
    })
  ).toMatchObject({
    decision: 'rollback',
    phase: 'finished',
  })
  await expect(registry.remove('mlx-owner')).resolves.toBeUndefined()
})

it('reserves the first Splash generation before publishing model.yml', async () => {
  const hardware = {
    probe: async () => ({
      info: {
        ...HARNESS_PROBE_INFO,
        os_type: 'macos' as const,
        os_name: 'macOS 26.4',
        cpu: { ...HARNESS_PROBE_INFO.cpu, arch: 'arm64', name: 'Apple M3' },
      },
      warnings: [],
    }),
  }
  const offline = vi.fn<typeof fetch>().mockRejectedValue(new Error('Network access forbidden by fixture'))
  const core = await createCore({ hardware, platform: 'darwin', fetch: offline })
  const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
  const registry = core.registry('llamacpp-upstream')
  const owner = { provider: 'llamacpp-upstream', model_id: 'first-generation', variant_id: 'q4' } as const
  const request = { request_id: 'first-generation', action: 'install', owner } as const
  const reserved = await client.beginSplashMaintenance(request)
  expect(reserved).toMatchObject({ phase: 'reserved', generation_path: expect.any(String) })
  expect(await client.beginSplashMaintenance(request)).toEqual(reserved)
  await expect(
    client.beginSplashMaintenance({
      ...request,
      request_id: 'same-path-other-provider',
      owner: { ...owner, provider: 'llamacpp' },
    })
  ).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })

  const generation = reserved.generation_path!
  await mkdir(generation, { recursive: true })
  const local = join(generation, 'model.gguf')
  await writeFile(local, 'GGUF')
  const marker = join(dirname(generation), 'model.yml')
  await expect(readFile(marker)).rejects.toMatchObject({ code: 'ENOENT' })
  expect(await registry.list()).toEqual([])
  await expect(registry.write(owner.model_id, { model_path: local })).rejects.toMatchObject({
    code: 'BACKEND_IN_USE',
  })

  const descriptor: SplashPrepareRequest['descriptor'] = {
    owner,
    reservation_id: reserved.operation_id,
    model_id: 'atomic/splash-fixture',
    variant_id: 'q4',
    family: 'Qwen4-35B-A3B',
    format: 'gguf',
    quant: 'Q4_K_M',
    language_only: true,
    files: [
      {
        group: 'target',
        role: 'weight',
        relative_path: 'model.gguf',
        local_path: local,
        size: 4,
        sha256: createHash('sha256').update('GGUF').digest('hex'),
      },
    ],
  }
  expect(await client.checkSplashModel({ descriptor })).toMatchObject({
    owner_version: null,
    disk: { transfer_bytes: 0, verification_required_bytes: 4 },
  })
  const other = join(dirname(generation), 'out-of-generation.gguf')
  await writeFile(other, 'GGUF')
  const aliased = join(generation, 'alias.gguf')
  await symlink(other, aliased)
  await expect(
    client.checkSplashModel({
      descriptor: {
        ...descriptor,
        files: [{ ...descriptor.files[0]!, relative_path: 'alias.gguf', local_path: aliased }],
      },
    })
  ).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' })
  await expect(
    client.checkSplashModel({
      descriptor: { ...descriptor, owner: { ...owner, variant_id: 'q8' } },
    })
  ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
  await expect(
    client.prepareSplashModel({
      request_id: 'skip-commit',
      descriptor,
      expected_fingerprint: 'a'.repeat(64),
    })
  ).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' })

  await core.shutdown()
  const restarted = await createCore({ hardware, platform: 'darwin', fetch: offline })
  const next = new CoreClient({ baseUrl: restarted.control.url, token: restarted.controlToken })
  expect(await next.splashMaintenance(reserved.operation_id)).toEqual(reserved)
  expect(await next.cancelSplashReservation(reserved.operation_id)).toMatchObject({
    phase: 'finished',
    decision: 'rollback',
  })
  await expect(next.checkSplashModel({ descriptor })).rejects.toMatchObject({
    code: 'SPLASH_OPERATION_CONFLICT',
  })
  await restarted.registry('llamacpp-upstream').write(owner.model_id, { model_path: local })
  expect((await restarted.registry('llamacpp-upstream').list()).map(({ id }) => id)).toEqual([owner.model_id])
  expect(offline).not.toHaveBeenCalled()
})

// It opens two real Core owners, which can take more than five seconds on Windows ARM runners.
it(
  'holds legacy model writes across core restart and refuses overlapping Splash reservations',
  async () => {
    const hardware = {
      probe: async () => ({
        info: {
          ...HARNESS_PROBE_INFO,
          os_type: 'macos' as const,
          os_name: 'macOS 26.4',
          cpu: { ...HARNESS_PROBE_INFO.cpu, arch: 'arm64', name: 'Apple M3' },
        },
        warnings: [],
      }),
    }
    const offline = vi.fn<typeof fetch>().mockRejectedValue(new Error('Network access forbidden by fixture'))
    const core = await createCore({ hardware, platform: 'darwin', fetch: offline })
    const post = (current: typeof core, suffix: string, value: unknown) =>
      fetch(current.control.url + '/atomic/v1/models/splash/legacy-write' + suffix, {
        method: 'POST',
        headers: { 'authorization': 'Bearer ' + current.controlToken, 'content-type': 'application/json' },
        body: JSON.stringify(value),
      })
    const owner = { provider: 'llamacpp-upstream', model_id: 'leased', variant_id: 'q4' } as const
    const destination = join(core.registry(owner.provider).modelsDir, owner.model_id, 'model.yml')
    const lease = { id: randomUUID(), pid: process.pid, paths: [destination] }
    expect((await post(core, '', lease)).status).toBe(200)
    expect((await post(core, '', lease)).status).toBe(200)
    await core.shutdown()
    const restarted = await createCore({ hardware, platform: 'darwin', fetch: offline })
    const client = new CoreClient({ baseUrl: restarted.control.url, token: restarted.controlToken })
    const reserve = { request_id: 'legacy-write-collision', action: 'install', owner } as const
    await expect(client.beginSplashMaintenance(reserve)).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
    await expect(
      client.checkSplashModel({
        descriptor: {
          owner,
          model_id: owner.model_id,
          variant_id: owner.variant_id,
          family: 'Qwen4-35B-A3B',
          format: 'gguf',
          quant: 'Q4_K_M',
          language_only: true,
          files: [],
        },
      })
    ).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
    expect((await post(restarted, '/finish', { id: lease.id, pid: process.pid })).status).toBe(200)
    expect(await client.beginSplashMaintenance(reserve)).toMatchObject({ phase: 'reserved' })
    const competing = { ...lease, id: randomUUID(), paths: [dirname(destination)] }
    expect(await (await post(restarted, '', competing)).json()).toMatchObject({
      error: { code: 'BACKEND_IN_USE' },
    })
    expect(offline).not.toHaveBeenCalled()
  },
  process.platform === 'win32' ? 20_000 : 5_000
)

it('reserves a replacement while the existing registry entry is readable', async () => {
  const hardware = {
    probe: async () => ({
      info: {
        ...HARNESS_PROBE_INFO,
        os_type: 'macos' as const,
        os_name: 'macOS 26.4',
        cpu: { ...HARNESS_PROBE_INFO.cpu, arch: 'arm64', name: 'Apple M3' },
      },
      warnings: [],
    }),
  }
  const offline = vi.fn<typeof fetch>().mockRejectedValue(new Error('Network access forbidden by fixture'))
  const core = await createCore({ hardware, platform: 'darwin', fetch: offline })
  const client = new CoreClient({ baseUrl: core.control.url, token: core.controlToken })
  const registry = core.registry('llamacpp-upstream')
  const owner = { provider: 'llamacpp-upstream', model_id: 'replacement', variant_id: 'q4' } as const
  const path = join(registry.modelsDir, owner.model_id, 'model.gguf')
  await registry.write(owner.model_id, { model_path: path })
  await writeFile(path, 'GGUF')
  const marker = join(dirname(path), 'model.yml')
  const expected_version = createHash('sha256')
    .update(await readFile(marker))
    .digest('hex')
  const reserved = await client.beginSplashMaintenance({
    action: 'replace',
    request_id: 'replace-owner',
    owner,
    expected_version,
  })
  expect(reserved).toMatchObject({ phase: 'reserved', generation_path: expect.any(String) })
  expect(dirname(reserved.generation_path!)).toBe(await realpath(dirname(path)))
  await expect(
    client.planSplashReplacement(reserved.operation_id, 'missing-candidate')
  ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })

  const descriptor = {
    owner,
    model_id: 'atomic/replacement',
    variant_id: 'q4',
    family: 'Qwen4-35B-A3B',
    format: 'gguf',
    quant: 'Q4_K_M',
    language_only: true,
    files: [],
  } as const
  await expect(client.checkSplashModel({ descriptor: { ...descriptor, files: [] } })).resolves.toMatchObject({
    owner_version: expected_version,
  })
  expect((await registry.get(owner.model_id)).yml.model_path).toBe(path)
  await expect(registry.remove(owner.model_id)).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
  expect(await client.cancelSplashReservation(reserved.operation_id)).toMatchObject({
    phase: 'finished',
    decision: 'rollback',
  })
  expect(await readFile(path, 'utf8')).toBe('GGUF')
  expect(offline).not.toHaveBeenCalled()
})
