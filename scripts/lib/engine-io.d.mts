import type { SurfaceContract } from './engine-surface.mjs'

export declare function engineConfig(engine: string): {
  engine: string
  contract: string
  extra_core_backends?: NonNullable<SurfaceContract['assets']>['core_backends']
}
export declare function engineContract(config: ReturnType<typeof engineConfig>): SurfaceContract
