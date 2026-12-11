import { createHash } from 'node:crypto'
import type { SplashBinding } from '../../contracts/index.js'

export const isSplashLaunchId = (id: string) => /^splash-binding:[a-f0-9]{64}$/.test(id)

export function splashLaunchId({ model_id, variant_id, owner }: SplashBinding): string {
  const identity = [model_id, variant_id, owner.provider, owner.model_id, owner.variant_id]
  return 'splash-binding:' + createHash('sha256').update(JSON.stringify(identity)).digest('hex')
}
