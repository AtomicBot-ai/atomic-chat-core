import type { SplashCheckResult } from '../../contracts/index.js'

export interface SplashDiskAllocation {
  path: string
  bytes: number
  kind: 'retained' | 'transfer' | 'staging'
  identity?: string
}

/** Available space already excludes retained allocations. Only additional writes consume that space. */
export async function splashDiskPlan(
  allocations: SplashDiskAllocation[],
  volume: (path: string) => Promise<{ device: string; free: number | null } | undefined>
) {
  type Estimate = NonNullable<SplashCheckResult['disk']['volumes']>[number]
  const devices = new Map<string, Estimate>()
  const counted = new Set<string>()
  const paths = new Map<string, Awaited<ReturnType<typeof volume>>>()
  for (const { path, bytes, kind, identity } of allocations) {
    if (!paths.has(path)) paths.set(path, await volume(path))
    const facts = paths.get(path)
    if (!facts) continue
    let row = devices.get(facts.device)
    if (!row) {
      row = {
        device: facts.device,
        transfer_bytes: 0,
        staging_bytes: 0,
        retained_bytes: 0,
        peak_bytes: 0,
        required_free_bytes: 0,
        available_bytes: facts.free,
        shortfall_bytes: null,
      }
      devices.set(facts.device, row)
    }
    if (kind === 'retained') {
      const key = identity === undefined ? undefined : JSON.stringify([facts.device, identity])
      if (key !== undefined && counted.has(key)) continue
      if (key !== undefined) counted.add(key)
      row.retained_bytes += bytes
    } else {
      row[kind === 'transfer' ? 'transfer_bytes' : 'staging_bytes'] += bytes
    }
  }
  for (const row of devices.values()) {
    row.required_free_bytes = row.transfer_bytes + row.staging_bytes
    row.peak_bytes = row.retained_bytes + row.required_free_bytes
    row.shortfall_bytes =
      row.available_bytes === null ? null : Math.max(0, row.required_free_bytes - row.available_bytes)
  }
  return [...devices.values()]
}
