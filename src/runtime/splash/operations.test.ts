import { join } from 'node:path'
import { expect, it, vi } from 'vitest'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import type { SplashPrepareRequest } from '../../contracts/index.js'
import { SplashOperations } from './operations.js'

const descriptor: SplashPrepareRequest['descriptor'] = {
  owner: { provider: 'external', model_id: 'external-qwen', variant_id: 'q4' },
  model_id: 'qwen',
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
      size: 12,
      sha256: 'a'.repeat(64),
      local_path: '/test/model.gguf',
    },
    {
      group: 'draft',
      role: 'config',
      relative_path: 'config.json',
      size: 32,
      sha256: 'b'.repeat(64),
      local_path: '/test/config.json',
    },
    {
      group: 'draft',
      role: 'weight',
      relative_path: 'model.safetensors',
      size: 42,
      sha256: 'c'.repeat(64),
      local_path: '/test/model.safetensors',
    },
  ],
}
const fingerprint = 'd'.repeat(64)
const request = { request_id: 'prepare-1', expected_fingerprint: fingerprint, descriptor }
const binding = {
  model_id: descriptor.model_id,
  variant_id: descriptor.variant_id,
  owner: descriptor.owner,
  fingerprint,
  release_id: 'splash-1.8.0-r1',
  preparedPath: '/private/prepared',
  descriptor,
}

it('replays the same request, retains the result after reconnect and treats a post-commit cancel as a read', async () => {
  const folder = await makeTmpDataFolder('atomic-splash-ops-')
  try {
    const run = vi.fn(async (_req, preparing: () => Promise<void>) => {
      await preparing()
      return binding
    })
    const events = vi.fn()
    const open = () => SplashOperations.open(join(folder.root, 'journal'), { run, emit: events })
    const service = await open()
    const [first, repeat] = await Promise.all([
      service.begin(request),
      service.begin(structuredClone(request)),
    ])
    expect(repeat).toEqual(first)
    await expect(service.begin({ ...request, expected_fingerprint: 'e'.repeat(64) })).rejects.toMatchObject({
      code: 'SPLASH_OPERATION_CONFLICT',
    })
    await vi.waitFor(() =>
      expect(service.get(first.operation_id)).toMatchObject({ phase: 'installed', revision: 3 })
    )
    expect(run).toHaveBeenCalledOnce()
    const restarted = await open()
    expect(restarted.list()).toEqual([service.get(first.operation_id)])
    expect(await restarted.cancel(first.operation_id)).toMatchObject({ phase: 'installed', revision: 3 })
    expect(restarted.binding('qwen')?.preparedPath).toBe(binding.preparedPath)
    expect(events.mock.calls.map((args) => args[1].revision)).toEqual([1, 2, 3])
  } finally {
    await folder.cleanup()
  }
})

it('publishes neither a binding nor success when cancellation wins before the commit', async () => {
  const folder = await makeTmpDataFolder('atomic-splash-ops-')
  try {
    let finish!: () => void
    const blocked = new Promise<void>((resolve) => {
      finish = resolve
    })
    const service = await SplashOperations.open(join(folder.root, 'journal'), {
      run: async (_req, preparing) => {
        await preparing()
        await blocked
        return binding
      },
      emit: () => {},
    })
    const { operation_id } = await service.begin(request)
    await vi.waitFor(() => expect(service.get(operation_id).phase).toBe('preparing'))
    const cancelled = service.cancel(operation_id)
    finish()
    await expect(cancelled).resolves.toMatchObject({ phase: 'cancelled' })
    expect(service.binding('qwen')).toBeUndefined()
  } finally {
    await folder.cleanup()
  }
})

it('selects an exact owner even when libraries reuse both the model and variant IDs', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-owner-key-')
  try {
    const open = () =>
      SplashOperations.open(join(temp.root, 'journal'), {
        run: async ({ descriptor, expected_fingerprint }) => ({
          ...binding,
          descriptor,
          owner: descriptor.owner,
          fingerprint: expected_fingerprint,
        }),
        emit: () => {},
      })
    const service = await open()
    const otherOwner = { provider: 'mlx', model_id: 'external-qwen', variant_id: 'q4' } as const
    const first = await service.begin(request)
    const second = await service.begin({
      ...request,
      request_id: 'prepare-2',
      expected_fingerprint: 'c'.repeat(64),
      descriptor: { ...descriptor, owner: otherOwner },
    })
    await vi.waitFor(() => {
      expect(service.get(first.operation_id).phase).toBe('installed')
      expect(service.get(second.operation_id).phase).toBe('installed')
    })
    expect(service.binding('qwen', 'q4', descriptor.owner)?.fingerprint).toBe(fingerprint)
    expect(service.binding('qwen', 'q4', otherOwner)?.fingerprint).toBe('c'.repeat(64))
    expect(() => service.binding('qwen', 'q4')).toThrow(/owner/)
    const addresses = service.launchBindings()
    expect(new Set(addresses.map(({ launch_id }) => launch_id)).size).toBe(2)
    const recovered = await open()
    expect(recovered.launchBindings()).toEqual(addresses)
    for (const { launch_id, owner, fingerprint } of addresses) {
      expect(recovered.launchBinding(launch_id!)).toMatchObject({ owner, fingerprint })
      expect(recovered.launchBinding(launch_id!, 'other-variant')).toBeUndefined()
    }
  } finally {
    await temp.cleanup()
  }
})

it('rebinds a moved external source without accepting different bytes as the same variant', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-rebind-')
  try {
    const service = await SplashOperations.open(join(temp.root, 'journal'), {
      run: async ({ descriptor, expected_fingerprint }) => ({
        ...binding,
        descriptor,
        fingerprint: expected_fingerprint,
      }),
      emit: () => {},
    })
    async function prepare(input: unknown) {
      const row = await service.begin(input)
      await vi.waitFor(() => expect(['installed', 'failed']).toContain(service.get(row.operation_id).phase))
      return service.get(row.operation_id)
    }
    await prepare(request)
    const relocated = {
      ...descriptor,
      files: descriptor.files.map((file) => ({ ...file, local_path: '/moved/' + file.relative_path })),
    }
    expect(
      await prepare({
        ...request,
        request_id: 'moved',
        rebind_from: fingerprint,
        expected_fingerprint: 'c'.repeat(64),
        descriptor: relocated,
      })
    ).toMatchObject({ phase: 'installed' })
    expect(service.binding(descriptor.model_id)?.descriptor.files[0]?.local_path).toBe('/moved/model.gguf')
    const substitution = {
      ...relocated,
      files: relocated.files.map((file, i) => (i === 0 ? { ...file, sha256: 'e'.repeat(64) } : file)),
    }
    expect(
      await prepare({
        ...request,
        request_id: 'changed-bytes',
        rebind_from: 'c'.repeat(64),
        expected_fingerprint: 'd'.repeat(64),
        descriptor: substitution,
      })
    ).toMatchObject({
      phase: 'failed',
      error: { code: 'SPLASH_OPERATION_CONFLICT' },
    })
    expect(service.binding(descriptor.model_id)?.fingerprint).toBe('c'.repeat(64))
  } finally {
    await temp.cleanup()
  }
})

it('consumes a replacement candidate once and releases its cache reference after detaching', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-consume-candidate-')
  try {
    const owner = { ...descriptor.owner, provider: 'strata' } as const
    const service = await SplashOperations.open(join(temp.root, 'journal'), {
      run: async ({ descriptor }) => ({ ...binding, owner, descriptor }),
      emit: () => {},
    })
    const candidate = await service.begin({
      ...request,
      descriptor: { ...descriptor, owner },
      disposition: 'candidate',
    })
    await vi.waitFor(() => expect(service.get(candidate.operation_id).phase).toBe('prepared-candidate'))
    const replacement = {
      action: 'replace',
      request_id: 'replace',
      owner,
      expected_version: 'previous',
      candidate_version: 'next',
      candidate_operation_id: candidate.operation_id,
    } as const
    expect(await service.applyMaintenance('replace', replacement, [])).toEqual([])
    expect(await service.applyMaintenance('replace', replacement, [])).toEqual([])
    expect(service.candidate(candidate.operation_id)).toBeUndefined()
    const installed = service.bindings()[0]!
    const removed = await service.applyMaintenance(
      'detach',
      { action: 'detach', request_id: 'detach', owner, expected_version: fingerprint, binding: installed },
      [installed]
    )
    expect(removed).toHaveLength(1)
    expect(service.references(fingerprint)).toBe(false)
  } finally {
    await temp.cleanup()
  }
})
