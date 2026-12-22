import { setTimeout as delay } from 'node:timers/promises'
import { resolve } from 'node:path'
import { it, expect } from 'vitest'
import { AtomicProcess } from './process.js'
it.each(['cancel', 'crash'])('ends pending stdio generation on %s and reaps the child', async (mode) => {
  const native = new AtomicProcess(
    process.execPath,
    [resolve('test/fixtures/atomic-engine/native.cjs'), '--serve', '--max-context', '64'],
    64,
    process.platform,
    { ...process.env, ...(mode === 'crash' ? { FIXTURE_CRASH: '1' } : { FIXTURE_HANG: '1' }) }
  )
  try {
    await native.start(2000)
    const deadline = AbortSignal.timeout(3000)
    while ((await native.status()).state === 'starting') await delay(10, undefined, { signal: deadline })
    expect((await native.status()).state).toBe('ready')
    const abort = new AbortController()
    const result = native.generate([1, 2], 5, {}, abort.signal, () => {})
    if (mode === 'crash') await expect(result).rejects.toThrow('exited')
    else {
      await delay(20)
      abort.abort()
      await expect(result).resolves.toEqual({ count: 0, reason: 'cancel' })
    }
  } finally {
    expect(await native.stop()).toBe(true)
  }
})

it.each([1, 262145])('refuses Nano READY outside its negotiated bounds (%i)', async (ready) => {
  const native = new AtomicProcess(
    process.execPath,
    [resolve('test/fixtures/atomic-engine/native.cjs'), '--serve', '--context-cap', '262144'],
    { cap: 262144 },
    process.platform,
    { ...process.env, FIXTURE_NANO_CONTEXT: String(ready) }
  )
  try {
    await native.start(2000)
    const deadline = AbortSignal.timeout(3000)
    while ((await native.status()).state === 'starting') await delay(10, undefined, { signal: deadline })
    expect(['failed', 'stopped']).toContain((await native.status()).state)
    expect(() => native.contextLength).toThrow('not ready')
  } finally {
    await native.stop()
  }
})
