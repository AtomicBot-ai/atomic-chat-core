import { randomUUID } from 'node:crypto'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'
import type { SplashMaintenanceRequest } from '../../contracts/index.js'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { SplashMaintenanceService } from './maintenance.js'

const owner = { provider: 'mlx', model_id: 'same-name', variant_id: 'mlx-q4' } as const
const request: SplashMaintenanceRequest = {
  request_id: 'delete',
  owner,
  expected_version: 'previous',
  action: 'remove',
}
const binding = {
  model_id: 'splash-q4',
  variant_id: 'q4',
  owner,
  fingerprint: 'a'.repeat(64),
  release_id: 'splash-1.8.0-r1',
}
const source = { path: '/models/owner/weights', identity: '1:2' }

it('fixes the decision before replying and keeps the write barrier until the owner finishes', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-maintenance-')
  try {
    let ownerVersion: string | null = 'previous'
    const stop = vi.fn(async () => true)
    const apply = vi.fn(async () => {})
    const open = () =>
      SplashMaintenanceService.open(join(temp.root, 'maintenance.json'), {
        inspect: async () => ({ version: ownerVersion, resources: [source], dependencies: [binding] }),
        stop,
        apply,
      })
    const barrier = await open()
    const first = await barrier.begin(request)
    expect(await barrier.begin(request)).toEqual(first)
    const confirmed = await barrier.confirm(first.operation_id, {
      revision: first.revision,
      dependencies: first.dependencies,
    })
    expect(confirmed.phase).toBe('authorized')
    expect(stop).toHaveBeenCalledOnce()
    expect(() => barrier.assertAvailable([{ path: '/other/alias', identity: source.identity }])).toThrow()
    const commit = await barrier.decide(first.operation_id, { permit: confirmed.permit!, ready: true })
    expect(commit).toMatchObject({ decision: 'commit', phase: 'decided' })
    const restarted = await open()
    expect(restarted.get(first.operation_id)).toEqual(commit)
    await expect(restarted.finish(first.operation_id, { permit: confirmed.permit! })).rejects.toMatchObject({
      code: 'SPLASH_OPERATION_CONFLICT',
    })
    ownerVersion = null
    const finished = await restarted.finish(first.operation_id, { permit: confirmed.permit! })
    expect(await restarted.finish(first.operation_id, { permit: confirmed.permit! })).toEqual(finished)
    expect(apply).toHaveBeenCalledOnce()
    expect(() => restarted.assertAvailable([source])).not.toThrow()
  } finally {
    await temp.cleanup()
  }
})

it('recovers without a decision as a durable rollback and rejects a late commit', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-maintenance-restart-')
  try {
    let executorState: 'match' | 'dead' = 'match'
    const open = () =>
      SplashMaintenanceService.open(join(temp.root, 'maintenance.json'), {
        inspect: async () => ({ version: 'previous', resources: [source], dependencies: [binding] }),
        stop: async () => true,
        apply: async () => {},
        executorStart: async () => 'original-process',
        executorState: async () => executorState,
      })
    const before = await open()
    const cancelled = await before.begin({ ...request, request_id: 'cancel-before-confirm' })
    await before.cancelInstall(cancelled.operation_id, {})
    await expect(
      before.confirm(cancelled.operation_id, {
        revision: cancelled.revision,
        dependencies: cancelled.dependencies,
        executor_pid: 1234,
        permit: randomUUID(),
      })
    ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
    const preview = await before.begin(request)
    const permit = randomUUID()
    await before.confirm(preview.operation_id, {
      revision: preview.revision,
      dependencies: preview.dependencies,
      executor_pid: 1234,
      permit,
    })
    const recovered = await open()
    expect(recovered.get(preview.operation_id)).toMatchObject({ phase: 'decided', decision: 'rollback' })
    await expect(recovered.decide(preview.operation_id, { permit, ready: true })).rejects.toMatchObject({
      code: 'SPLASH_OPERATION_CONFLICT',
    })
    expect(() => recovered.assertAvailable([{ path: '/models/owner' }])).toThrow()
    await expect(
      recovered.finish(preview.operation_id, { permit, executor_pid: 1235 })
    ).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
    executorState = 'dead'
    expect(await recovered.finish(preview.operation_id, { permit, executor_pid: 1235 })).toMatchObject({
      phase: 'finished',
      decision: 'rollback',
    })
  } finally {
    await temp.cleanup()
  }
})

it('holds aliases while a reader is stopping and grants no permit if it fails to stop', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-stopping-reader-')
  try {
    let finish!: (ok: boolean) => void
    const stop = vi.fn(
      () =>
        new Promise<boolean>((resolve) => {
          finish = resolve
        })
    )
    const maintenance = await SplashMaintenanceService.open(join(temp.root, 'maintenance.json'), {
      inspect: async () => ({ version: 'previous', resources: [source], dependencies: [binding] }),
      stop,
      apply: async () => {},
    })
    const preview = await maintenance.begin(request)
    const result = maintenance.confirm(preview.operation_id, {
      revision: preview.revision,
      dependencies: preview.dependencies,
    })
    await vi.waitFor(() => expect(stop).toHaveBeenCalledOnce())
    expect(() => maintenance.assertAvailable([{ path: '/models/owner' }])).toThrow()
    expect(() => maintenance.assertAvailable([{ path: '/alias/file', identity: '1:2' }])).toThrow()
    expect(() => maintenance.assertAvailable([{ path: '/models/unrelated' }])).not.toThrow()
    await expect(maintenance.begin({ ...request, request_id: 'concurrent' })).rejects.toMatchObject({
      code: 'BACKEND_IN_USE',
    })
    finish(false)
    await expect(result).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
    expect(maintenance.get(preview.operation_id)).toMatchObject({
      phase: 'awaiting-confirmation',
      decision: null,
    })
  } finally {
    await temp.cleanup()
  }
})

it('keeps rollback blocked if the old owner record points at a substituted file', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-rollback-alias-')
  try {
    let actual = source
    const maintenance = await SplashMaintenanceService.open(join(temp.root, 'maintenance.json'), {
      inspect: async () => ({ version: 'previous', resources: [actual], dependencies: [binding] }),
      stop: async () => true,
      apply: async () => {},
    })
    const preview = await maintenance.begin(request)
    const { permit } = await maintenance.confirm(preview.operation_id, {
      revision: preview.revision,
      dependencies: preview.dependencies,
    })
    await maintenance.decide(preview.operation_id, { permit, ready: false })
    actual = { ...source, identity: '1:3' }
    await expect(maintenance.finish(preview.operation_id, { permit })).rejects.toMatchObject({
      code: 'SPLASH_OPERATION_CONFLICT',
    })
    expect(() => maintenance.assertAvailable([source])).toThrow()
    actual = source
    expect((await maintenance.finish(preview.operation_id, { permit })).phase).toBe('finished')
  } finally {
    await temp.cleanup()
  }
})

it('can finish replacing on rollback after the abandoned candidate has gone away', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-rollback-candidate-')
  try {
    const maintenance = await SplashMaintenanceService.open(join(temp.root, 'maintenance.json'), {
      inspect: async () => ({ version: 'previous', resources: [source], dependencies: [binding] }),
      stop: async () => true,
      candidate: async () => [{ path: '/models/candidate/weights', identity: '1:8' }],
      apply: async () => {},
    })
    const preview = await maintenance.begin({
      ...request,
      action: 'replace',
      candidate_operation_id: 'candidate',
      candidate_version: 'replacement',
    })
    const { permit } = await maintenance.confirm(preview.operation_id, {
      revision: preview.revision,
      dependencies: preview.dependencies,
    })
    await maintenance.decide(preview.operation_id, { permit, ready: false })
    expect(await maintenance.finish(preview.operation_id, { permit })).toMatchObject({
      phase: 'finished',
      decision: 'rollback',
    })
  } finally {
    await temp.cleanup()
  }
})

it('releases all staged replacement candidates when recovery rolls the group back', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-group-rollback-')
  try {
    const discardInstall = vi.fn(async () => {})
    const apply = vi.fn(async () => {})
    const open = () =>
      SplashMaintenanceService.open(join(temp.root, 'maintenance.json'), {
        inspect: async () => ({ version: 'previous', resources: [source], dependencies: [binding] }),
        reserveGeneration: async () => join(temp.root, 'next'),
        stop: async () => true,
        candidate: async () => [{ path: '/models/candidate/weights', identity: '1:8' }],
        discardInstall,
        apply,
      })
    const maintenance = await open()
    const preview = await maintenance.begin({ ...request, action: 'replace' })
    const stage = await maintenance.stageInstall(preview.operation_id, {
      candidate_operation_id: 'primary',
      additional_candidate_operation_ids: ['dependent'],
      model_yml: 'model_path: candidate',
    })
    const { permit } = await maintenance.confirm(stage.operation_id, {
      revision: stage.revision,
      dependencies: stage.dependencies,
    })
    const restarted = await open()
    expect(restarted.heldCandidateOperations()).toEqual(['primary', 'dependent'])
    expect(await restarted.finish(stage.operation_id, { permit })).toMatchObject({
      decision: 'rollback',
      phase: 'finished',
    })
    expect(discardInstall).toHaveBeenCalledExactlyOnceWith(stage.operation_id)
    expect(apply).toHaveBeenCalledExactlyOnceWith(
      stage.operation_id,
      { ...request, action: 'replace' },
      'rollback',
      [binding],
      ['primary', 'dependent']
    )
    expect(restarted.heldCandidateOperations()).toEqual([])
  } finally {
    await temp.cleanup()
  }
})

it('rejects a reserved replacement with an external dependent before acquiring any files', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-external-dependency-')
  try {
    const reserveGeneration = vi.fn(async () => join(temp.root, 'next'))
    const maintenance = await SplashMaintenanceService.open(join(temp.root, 'maintenance.json'), {
      inspect: async () => ({
        version: 'previous',
        resources: [source],
        dependencies: [binding, { ...binding, owner: { ...owner, provider: 'external' } }],
      }),
      reserveGeneration,
      stop: async () => true,
      apply: async () => {},
    })
    await expect(maintenance.begin({ ...request, action: 'replace' })).rejects.toMatchObject({
      code: 'SPLASH_OPERATION_CONFLICT',
    })
    expect(reserveGeneration).not.toHaveBeenCalled()
  } finally {
    await temp.cleanup()
  }
})
