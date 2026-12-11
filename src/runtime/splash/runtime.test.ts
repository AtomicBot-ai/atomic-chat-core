import { writeFileSync } from 'node:fs'
import { mkdir, readFile, realpath } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import fixture from '../../../test/fixtures/splash/manifest.json' with { type: 'json' }
import { parseSplashManifest, type Build } from '../../engine-builds/index.js'
import { GpuResidency } from '../../core/gpu/index.js'
import type { ManagedProcess, SpawnSpec } from '../shared/index.js'
import type { SplashLocalBinding } from './operations.js'
import { SplashProcessJournal } from './process.js'
import { SplashRuntime } from './runtime.js'
import { splashLaunchId } from './launch.js'

it('evicts MLX, switches Splash models and keeps Metal reserved until the Splash group exits', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-runtime-')
  try {
    const folder = await realpath(temp.root)
    const release = parseSplashManifest(fixture, '0.25.0').releases[0]!
    const build: Build = {
      dir: join(folder, 'build'),
      tag: release.release_id,
      backend_id: 'macos-arm64',
      origin: 'downloaded',
      installed_at_ms: 0,
      published_at: null,
      splashRelease: release,
    }
    const prepared = join(folder, 'prepared')
    await mkdir(prepared)
    const descriptor: SplashLocalBinding['descriptor'] = {
      owner: { provider: 'external', model_id: 'external', variant_id: 'q4' },
      model_id: 'public-atomic-model',
      variant_id: 'q4',
      family: 'Qwen4-35B-A3B',
      format: 'gguf',
      quant: 'Q4_K_M',
      language_only: true,
      files: [],
    }
    const binding = {
      model_id: descriptor.model_id,
      variant_id: descriptor.variant_id,
      owner: descriptor.owner,
      fingerprint: 'a'.repeat(64),
      release_id: release.release_id,
      descriptor,
      preparedPath: prepared,
    }
    const otherOwner = { ...binding.owner, model_id: 'other-external' }
    const sibling = {
      ...binding,
      fingerprint: 'd'.repeat(64),
      owner: otherOwner,
      descriptor: { ...descriptor, owner: otherOwner },
    }
    const firstId = splashLaunchId(binding)
    const siblingId = splashLaunchId(sibling)
    const groups = new Set<number>()
    let mlxActive = true
    let identifiedLeader = true
    const processJournal = await SplashProcessJournal.open(join(folder, 'journal'), {
      groupAlive: (pid) => groups.has(pid),
      startId: async () => 'fixture-start',
      identity: async () => (identifiedLeader ? 'match' : 'mismatch'),
      delay: async () => {},
      signal: (pid) => void groups.delete(pid),
    })
    const residency = new GpuResidency({
      occupants: () => [
        ...(mlxActive
          ? [
              {
                provider: 'mlx',
                model_id: 'mlx-model',
                cards: 'all' as const,
                auxiliary: false,
                state: 'ready' as const,
                evict: async () => {
                  mlxActive = false
                },
              },
            ]
          : []),
        ...runtime.gpuOccupancy().map((occupancy) => ({
          ...occupancy,
          provider: 'splash',
          evict: async () => {
            await runtime.unload(occupancy.model_id)
          },
        })),
      ],
    })
    let privateKey = ''
    let pid = 1234
    let model: string
    let progressFile: string
    let serving = false
    let earlyExit = false
    let instanceId = 'b'.repeat(24)
    let contextLength = 8192
    const emit = vi.fn()
    const spawn = vi.fn((spec: SpawnSpec) => {
      expect(mlxActive).toBe(false)
      expect(runtime.gpuOccupancy()).toEqual([expect.objectContaining({ state: 'loading' })])
      expect(spec.env.SPLASH_APP_PID).toBe(String(process.pid))
      expect(spec.args).toContain('--no-webui')
      expect(spec.args.join(' ')).not.toContain(spec.env.SPLASH_API_KEY)
      groups.add(++pid)
      privateKey = spec.env.SPLASH_API_KEY!
      model = spec.args[spec.args.indexOf('--model') + 1]!
      progressFile = spec.args[spec.args.indexOf('--serve-record') + 1]!
      writeFileSync(
        progressFile,
        JSON.stringify({ pid, phase: 'warming', warmup: { steps_done: 1, steps: 2 } })
      )
      return {
        pid,
        exited: earlyExit ? Promise.resolve({ code: 1, signal: null }) : new Promise(() => {}),
        spawnFailure: () => undefined,
      } as ManagedProcess
    })
    const fetcher = vi.fn<typeof fetch>(async (url, opts) => {
      expect(new Headers(opts?.headers).get('authorization')).toBe('Bearer ' + privateKey)
      if (String(url).endsWith('/ready')) return new Response(null, { status: serving ? 200 : 503 })
      return Response.json({
        instance: { id: instanceId, model, pid, port: 4321, host: '127.0.0.1' },
        capabilities: { max_context_tokens: contextLength },
      })
    })
    const runtime: SplashRuntime = new SplashRuntime({
      build: async () => build,
      binding: (model_id, variant_id = 'q4') => {
        if (model_id === firstId) return binding
        if (model_id === siblingId) return sibling
        return { ...binding, model_id, variant_id, descriptor: { ...descriptor, model_id, variant_id } }
      },
      validate: async () => ({ cache: folder, prepared }),
      stopPreparations: async () => {},
      settings: () => ({}),
      allowedHosts: [],
      processJournal,
      claimGpu: residency.hook('splash'),
      emit,
      spawn,
      fetch: fetcher,
      port: async () => 4321,
      gateway: async () => ({ port: 5678, apiKey: 'public-session-key', close: async () => {} }),
    })
    const loading = runtime.load(binding.model_id, { overrides: { variant_id: 'q4' } })
    const different = expect(
      runtime.load(binding.model_id, { overrides: { variant_id: 'q8' } })
    ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
    await different
    await vi.waitFor(() => {
      expect(emit).toHaveBeenCalledWith(
        'splash:session',
        expect.objectContaining({ phase: 'warming', completed: 1, total: 2 })
      )
    })
    expect(runtime.findSession(binding.model_id)).toBeUndefined()
    serving = true
    const first = await loading
    expect(first).toMatchObject({
      model_id: binding.model_id,
      api_key: 'public-session-key',
      port: 5678,
    })
    expect(JSON.parse(await readFile(progressFile!, 'utf8'))).toMatchObject({ phase: 'warming' })
    expect(runtime.routePolicy(binding.model_id)?.contextLength).toBe(8192)
    instanceId = 'c'.repeat(24)
    await vi.waitFor(() => expect(runtime.findSession(binding.model_id)).toBeUndefined(), { timeout: 1600 })
    expect(runtime.routePolicy(binding.model_id)).toBeUndefined()
    instanceId = 'b'.repeat(24)
    contextLength = 4096
    await vi.waitFor(() => expect(runtime.routePolicy(binding.model_id)?.contextLength).toBe(4096), {
      timeout: 1600,
    })
    expect(runtime.findSession(binding.model_id)?.generation).toBe(first.generation)
    const switched = await runtime.load(binding.model_id, { overrides: { variant_id: 'q8' } })
    expect(switched.generation).not.toBe(first.generation)
    expect(runtime.capabilities(binding.model_id)?.variant).toBe('q8')
    const addressedFirst = await runtime.load(firstId)
    expect(addressedFirst.model_id).toBe(firstId)
    expect(runtime.capabilities(firstId)?.owner).toEqual(binding.owner)
    expect(runtime.findSession(siblingId)).toBeUndefined()
    const addressedSibling = await runtime.load(siblingId)
    expect(addressedSibling.model_id).toBe(siblingId)
    expect(runtime.capabilities(siblingId)?.owner).toEqual(sibling.owner)
    expect(runtime.sessionIdForBinding(binding)).toBe(firstId)
    expect(await runtime.unload(firstId)).toEqual({ success: true })
    expect(runtime.findSession(siblingId)?.generation).toBe(addressedSibling.generation)
    expect(runtime.findSession(binding.model_id)?.generation).toBe(addressedSibling.generation)
    expect(groups).toEqual(new Set([addressedSibling.pid]))
    const next = await runtime.load('next')
    expect(next.generation).not.toBe(switched.generation)
    expect(runtime.findSession(binding.model_id)).toBeUndefined()
    expect(groups).toEqual(new Set([next.pid]))
    identifiedLeader = false
    const claimMlx = () =>
      residency.claim(
        { provider: 'mlx', model_id: 'mlx-model', cards: 'all', auxiliary: false },
        undefined,
        () => {
          mlxActive = true
        }
      )
    await expect(claimMlx()).rejects.toMatchObject({ code: 'GPU_BUSY' })
    expect(runtime.gpuOccupancy()).toEqual([expect.objectContaining({ state: 'stop-unconfirmed' })])
    expect(await runtime.engineHost().inUse()).toEqual([build.dir])
    expect(processJournal.holds()).toEqual([expect.objectContaining({ port: 4321 })])
    groups.clear()
    await claimMlx()
    expect(runtime.gpuOccupancy()).toEqual([])
    expect(mlxActive).toBe(true)
    identifiedLeader = true
    serving = false
    earlyExit = true
    await expect(runtime.load('early-exit')).rejects.toMatchObject({ code: 'MODEL_LOAD_FAILED' })
    earlyExit = false
    await expect(runtime.load('timed-out', { timeoutSecs: 1 })).rejects.toMatchObject({
      code: 'MODEL_LOAD_TIMED_OUT',
    })
    const cancelled = new AbortController()
    const abort = expect(runtime.load('cancel-warmup', { signal: cancelled.signal })).rejects.toMatchObject({
      code: 'MODEL_LOAD_CANCELLED',
    })
    await vi.waitFor(() => {
      expect(emit).toHaveBeenCalledWith(
        'splash:session',
        expect.objectContaining({ phase: 'warming', model_id: 'cancel-warmup' })
      )
    })
    cancelled.abort()
    await abort
    expect(processJournal.holds()).toEqual([])
    await runtime.shutdown()
  } finally {
    await temp.cleanup()
  }
}, 10_000)
