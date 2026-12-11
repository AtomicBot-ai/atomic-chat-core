import { expect, it } from 'vitest'
import { splashDiskPlan } from './resources.js'

it('projects extra bytes and peak occupancy independently on each volume and counts a reused inode once', async () => {
  const volumes = await splashDiskPlan(
    [
      { path: '/models/old.gguf', bytes: 100, kind: 'retained', identity: 'model:1' },
      { path: '/models/alias.gguf', bytes: 100, kind: 'retained', identity: 'model:1' },
      { path: '/models/new.gguf', bytes: 30, kind: 'retained' },
      { path: '/models/new.gguf', bytes: 70, kind: 'transfer' },
      { path: '/cache/next', bytes: 12, kind: 'staging' },
    ],
    async (path) =>
      path.startsWith('/models') ? { device: 'models', free: 65 } : { device: 'cache', free: 20 }
  )
  expect(volumes).toEqual([
    {
      device: 'models',
      transfer_bytes: 70,
      staging_bytes: 0,
      retained_bytes: 130,
      peak_bytes: 200,
      required_free_bytes: 70,
      available_bytes: 65,
      shortfall_bytes: 5,
    },
    {
      device: 'cache',
      transfer_bytes: 0,
      staging_bytes: 12,
      retained_bytes: 0,
      peak_bytes: 12,
      required_free_bytes: 12,
      available_bytes: 20,
      shortfall_bytes: 0,
    },
  ])
})
