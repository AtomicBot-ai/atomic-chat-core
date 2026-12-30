import { expect, it, vi } from 'vitest'
import { DeepSeekAuto } from './deepseek-auto.js'
import type { StrataControlStatus } from '../strata/index.js'

const prompt = [0, 128803, 17, 128804, 128821]
function native(pid: number, contextLength = 8192) {
  const status = vi.fn(async (): Promise<StrataControlStatus> => ({
    state: 'ready',
    instanceId: String(pid),
    hostPid: pid,
  }))
  return {
    contextLength,
    status,
    start: vi.fn(status),
    stop: vi.fn(async () => true),
    generate: vi.fn(async () => ({ count: 0, reason: 'stop' })),
  }
}
function session(context = 8192) {
  const r2 = native(11, context)
  const auto = new DeepSeekAuto(r2)
  return { auto, r2 }
}

it('fails R2 readiness without replacing the process', async () => {
  const { auto, r2 } = session()
  r2.status.mockResolvedValue({ state: 'failed' })
  await expect(auto.start(3000)).rejects.toMatchObject({ code: 'MODEL_LOAD_FAILED' })
  expect(auto.runtime).toBe('ds41-r2')
  expect(r2.start).toHaveBeenCalledOnce()
})

it('respects load cancellation even when the worker reports ready concurrently', async () => {
  const { auto, r2 } = session()
  const cancel = new AbortController()
  r2.status.mockImplementation(async () => {
    cancel.abort()
    return { state: 'ready', hostPid: 11 }
  })
  await expect(auto.start(3000, cancel.signal)).rejects.toMatchObject({ name: 'AbortError' })
  expect(auto.runtime).toBe('ds41-r2')
})

it('retains the R2 session across context overflow with eight reserved positions', async () => {
  const { auto, r2 } = session(65536)
  await auto.start(3000)
  expect(auto.capacity).toBe(65536)
  const ids = [0, ...Array<number>(65536 - 12).fill(17), 128804, 128821]
  expect(await auto.select({}, ids, 0)).toBeUndefined()
  await expect(auto.select({}, [0, ...ids], 0)).rejects.toMatchObject({
    status: 400,
    body: { error: { code: 'context_length_exceeded' } },
  })
  expect(await auto.select({}, prompt, 0)).toBeUndefined()
  expect(r2.stop).not.toHaveBeenCalled()
})

it.each([
  { temperature: 0.7 },
  { top_p: 0.8 },
  { top_k: 20 },
  { min_p: 0.2 },
  { frequency_penalty: 0.1 },
  { presence_penalty: 0.1 },
  { repeat_penalty: 1.12 },
  { repetition_penalty: 1.2 },
  { penalty_last_n: 64 },
  { atomic_r2_defaults: true, temperature: 0.3 },
  { atomic_r2_defaults: true, tools: [{}], tool_choice: 'none' },
])('rejects incompatible R2 requests without switching for %j', async (raw) => {
  const { auto, r2 } = session()
  await auto.start(3000)
  await expect(auto.select(raw, prompt, 0)).rejects.toThrow('R2')
  expect(r2.generate).not.toHaveBeenCalled()
  expect(r2.stop).not.toHaveBeenCalled()
})

it('rejects images and invalid R2 markers without retiring the worker', async () => {
  const { auto, r2 } = session()
  await auto.start(3000)
  await expect(auto.select({}, prompt, 1)).rejects.toThrow('text only')
  await expect(auto.select({}, prompt.slice(1), 0)).rejects.toThrow('template')
  expect(r2.stop).not.toHaveBeenCalled()
})

const worker = { exe: 'maya', cwd: '.', env: {}, vision: true, dspark: false }
it('grows a Maya session through 9K and 64K up to the training limit', async () => {
  const first = native(11, 4096)
  const prepare = vi.fn(async (context: number) => ({ native: native(22, context), worker }))
  const auto = new DeepSeekAuto(first, { prepare, worker, capacity: 1048576 })
  const { instanceId } = await auto.start(3000)
  expect(auto.runtime).toBe('maya-ds4')
  expect(await auto.select({ temperature: 0.6 }, prompt, 0, 9000)).toBe(worker)
  expect(auto.contextLength).toBeGreaterThanOrEqual(9000 + prompt.length)
  await auto.select({}, Array<number>(65536).fill(17), 0)
  expect(auto.contextLength).toBeGreaterThanOrEqual(65536 + 2048)
  expect(await auto.status()).toMatchObject({ instanceId })
  await auto.select({}, prompt, 0, 1048576)
  expect(auto.contextLength).toBe(1048576)
  await expect(auto.select({}, new Array<number>(1048576), 0)).rejects.toThrow('context window')
  expect(prepare).toHaveBeenCalledTimes(3)
})

it('preserves the Maya worker if preparing a larger image request fails', async () => {
  const first = native(11, 4096)
  const prepare = vi.fn(async (context: number) => ({ native: native(22, context), worker }))
  const auto = new DeepSeekAuto(first, { prepare, worker, capacity: 1048576 })
  await auto.start(3000)
  await expect(
    auto.select({}, prompt, 1, 9000, async () => {
      throw new Error('invalid image')
    })
  ).rejects.toThrow('invalid image')
  expect(first.stop).not.toHaveBeenCalled()
  expect(await auto.select({}, prompt, 0, 1)).toBe(worker)
})

it('cancels Maya growth on shutdown before starting a replacement', async () => {
  const first = native(11, 4096)
  const second = native(22)
  const auto = new DeepSeekAuto(first, {
    worker,
    capacity: 1048576,
    prepare: async () => ({ native: second, worker }),
  })
  await auto.start(3000)
  const resizing = auto.select({}, prompt, 0, 9000)
  const closing = auto.stop()
  await expect(resizing).rejects.toMatchObject({ name: 'AbortError' })
  await closing
  expect(second.start).not.toHaveBeenCalled()
  expect(second.generate).not.toHaveBeenCalled()
})
