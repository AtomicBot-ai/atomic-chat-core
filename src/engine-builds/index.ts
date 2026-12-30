/**
 * Engine builds the core downloads, checks, activates and removes itself, from conf's manifests
 * (openspec change `move-sdcpp-mlx-install-to-core`): sd.cpp, audio.cpp, MLX, Foundry Local,
 * LiteRT-LM and GenieX.
 */
export * from './manifest.js'
export * from './order.js'
export { fastFlowLmHostPlatform } from './fastflowlm.js'
export * from './select.js'
export * from './builds.js'
export * from './install.js'
export * from './service.js'

export * from './strata-manifest.js'
export { parseSplashManifest, splashHostRequirement } from './splash-manifest.js'

export { readStrataBuilds, verifyStrataBundle } from './strata-install.js'
export type { Build } from './engines.js'

export {
  atomicDevice,
  r2AdditionalWeights,
  r2Layout,
  r2ModelId,
  r2Uncensored,
  parseAtomicManifest,
  atomicEngineDescriptor,
  QWEN_DRAFT_FILES,
} from './atomic-engine.js'
export type { AtomicVariant, AtomicQuant, AtomicFilePin } from './atomic-engine.js'
