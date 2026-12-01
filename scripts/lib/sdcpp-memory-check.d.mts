import type { LiveCell, ResolveResult } from './engine-results.mjs'

export declare function liveJobs(
  engine: string,
  matrix: ResolveResult['live_matrix']
): Array<ResolveResult['live_matrix'][number] & { pin_tag?: string; pin_repo?: string }>
export declare function availableMacBytes(vmStat: string): number | null
export declare function onlyRamFailure(cell: LiveCell): boolean
export declare function pairedResult(initial: LiveCell, pin: LiveCell, retry: LiveCell): LiveCell
