import { join } from 'node:path'
import { expect, it, vi } from 'vitest'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { SplashProcessJournal } from './process.js'

it('retains the build after an owner crash and worker PID change, and leaves a foreign group alone', async () => {
  const folder = await makeTmpDataFolder('atomic-splash-process-')
  try {
    const groups = new Map([
      [1000, [1001]],
      [2000, [2000, 2001]],
    ])
    const signal = vi.fn()
    const open = () =>
      SplashProcessJournal.open(join(folder.root, 'groups'), {
        groupAlive: (pid) => groups.has(pid),
        signal,
        identity: async () => 'dead',
        delay: async () => {},
      })
    const journal = await open()
    const launch = await journal.begin('qwen', '/fixture/build', 1338)
    await journal.started(launch.id, 1000, 'start-identity')
    expect(await journal.stop(launch.id)).toBe(false)
    expect(signal).not.toHaveBeenCalled()

    groups.set(1000, [1002])
    const afterCrash = await open()
    expect(afterCrash.holds()).toEqual([
      expect.objectContaining({ modelId: 'qwen', build: '/fixture/build', port: 1338 }),
    ])
    expect(await afterCrash.stop(launch.id)).toBe(false)
    groups.delete(1000)
    expect(await afterCrash.stop(launch.id)).toBe(true)
    expect(afterCrash.holds()).toEqual([])
    expect(groups.get(2000)).toEqual([2000, 2001])
    expect(signal).not.toHaveBeenCalled()
  } finally {
    await folder.cleanup()
  }
})

it('only signals a process group with a verified leader identity', async () => {
  const folder = await makeTmpDataFolder('atomic-splash-process-')
  try {
    let groupAlive = true
    const signal = vi.fn(() => {
      groupAlive = false
    })
    const journal = await SplashProcessJournal.open(join(folder.root, 'groups'), {
      groupAlive: () => groupAlive,
      signal,
      identity: async () => 'match',
      delay: async () => {},
    })
    const launch = await journal.begin('qwen', '/fixture/build', 1338)
    await journal.started(launch.id, 1000, 'start-identity')
    expect(await journal.stop(launch.id)).toBe(true)
    expect(signal).toHaveBeenCalledExactlyOnceWith(1000, 'SIGTERM')
    expect(journal.holds()).toEqual([])
  } finally {
    await folder.cleanup()
  }
})
