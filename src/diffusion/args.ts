/** Translate Atomic Chat load specs and generation jobs into the sd-server CLI and JSON dialect. */
import { join } from 'node:path'
import type {
  DiffusionBackend,
  DiffusionFamilyDefaults,
  DiffusionOffloadPolicy,
  ImageGenerateRequest,
  VideoGenerateRequest,
} from '../contracts/index.js'
import { sdcppBuildOf } from './compat.js'
import type { ResolvedInputs, ServerSpec } from './types.js'
import { decodeTilingParams, type VideoDecodeTiling } from './video-tiling.js'
import { defaultStrength, usesInitImage, usesMask, usesReferences, workflowOf } from './workflow.js'

export interface ArgsHost {
  platform: NodeJS.Platform
  env: Record<string, string | undefined>
}

export const METAL_TE_GPU_ENV = 'ATOMIC_DIFFUSION_METAL_TE_GPU'
export const DIFFUSION_BACKEND_ENV = 'ATOMIC_DIFFUSION_BACKEND'
export const MODULE_ASSIGNMENT_FLAGS_BUILD = 982

export type CpuModule = 'te' | 'vae'

// Keep weight placement, compute placement and VAE memory policy together for each UI choice.
const placement: Record<DiffusionOffloadPolicy, { flags: string[]; cpu: CpuModule[] }> = {
  none: { flags: [], cpu: [] },
  group: { flags: ['--offload-to-cpu'], cpu: [] },
  model: { flags: ['--offload-to-cpu', '--vae-tiling'], cpu: ['te', 'vae'] },
}

export function offloadFlags(policy: DiffusionOffloadPolicy): string[] {
  return placement[policy].flags.slice()
}

export function offloadCpuModules(policy: DiffusionOffloadPolicy): CpuModule[] {
  return placement[policy].cpu.slice()
}

export function cpuBackendFlags(modules: readonly CpuModule[]): string[] {
  if (!modules.length) return []
  const assignments = []
  if (modules.includes('te')) assignments.push('te=cpu')
  if (modules.includes('vae')) assignments.push('vae=cpu')
  return ['--backend', assignments.join(',')]
}

export function speedFlags(build: number | undefined): string[] {
  if ((build ?? 0) < MODULE_ASSIGNMENT_FLAGS_BUILD) return ['--diffusion-fa', '--diffusion-conv-direct']
  return ['--flash-attn', 'off,diffusion=on', '--conv-direct', 'auto,diffusion=on,controlnet=on']
}

// Some Metal kernels cannot process the text encoder's tensor layout.
export function metalTextEncoderCpuModules(isMacos: boolean, envOverride: string | undefined): CpuModule[] {
  const allowGpu = /^(1|true|yes|on)$/i.test(envOverride?.trim() ?? '')
  return isMacos && !allowGpu ? ['te'] : []
}

export function isM5Brand(brand: string): boolean {
  return /(?:^|\s)M5/.test(brand)
}

export function hostEnv(
  platform: NodeJS.Platform,
  backend: DiffusionBackend,
  cpuBrand: string | undefined
): Record<string, string> {
  const disableTensor = backend === 'metal' && platform === 'darwin' && isM5Brand(cpuBrand ?? '')
  return disableTensor ? { GGML_METAL_TENSOR_DISABLE: '1' } : {}
}

// A missing operand must not consume the next switch. Negative seeds are valid operands.
function isOperand(token: string): boolean {
  return !token.startsWith('-') || /^-\d/.test(token)
}

export function withoutDeviceBackendFlags(flags: readonly string[]): string[] {
  return flags.filter((token, index) => {
    if (token === '--backend' || token.startsWith('--backend=')) return false
    return flags[index - 1] !== '--backend' || !isOperand(token)
  })
}

export function cpuBackendExtraArgs(extraArgs: readonly string[]): string[] {
  // A named module wins over the default, so clear all previous assignments first.
  return withoutDeviceBackendFlags(extraArgs).concat('--backend', 'cpu')
}

export function loadExtraArgs(envValue: string | undefined): string[] {
  return /^cpu$/i.test(envValue?.trim() ?? '') ? cpuBackendExtraArgs([]) : []
}

/** The exception and operation diagnostic can arrive on separate streams in either order. */
export function isGgmlUnsupportedOpAbort(text: string): boolean {
  return /\bggml_abort\b/i.test(text) && /\bunsupported[ \t]+op(?:eration)?s?\b/i.test(text)
}

export function buildServerArgs(
  spec: ServerSpec,
  port: number,
  scratchDir: string,
  host: ArgsHost
): string[] {
  const { files, offload } = spec
  const options = {
    '--diffusion-model': files.diffusionModel,
    '--vae': files.vae,
    '--audio-vae': files.audioVae,
    '--embeddings-connectors': files.embeddingsConnectors,
    '--clip_l': files.clipL,
    '--t5xxl': files.t5xxl,
    '--llm': files.qwen2vl || files.llm,
    '--llm_vision': files.llmVision,
    '--vae-format': files.vaeFormat,
    '--listen-ip': '127.0.0.1',
    '--listen-port': port,
    '--lora-model-dir': join(scratchDir, '..', 'loras'),
    '--hires-upscalers-dir': scratchDir,
    '--embd-dir': scratchDir,
    '--threads': spec.threads,
  }
  const modules = offloadCpuModules(offload).concat(
    metalTextEncoderCpuModules(host.platform === 'darwin', host.env[METAL_TE_GPU_ENV])
  )
  return [
    ...Object.entries(options).flatMap(([flag, value]) =>
      value === undefined || value === '' ? [] : [flag, String(value)]
    ),
    ...offloadFlags(offload),
    ...cpuBackendFlags(modules),
    ...speedFlags(sdcppBuildOf(spec.tag)),
    '-v',
    ...spec.extraArgs,
  ]
}

// Pixel budgets for a single decode. Vulkan needs room for intermediate buffers below 4 GiB.
export const VAE_TILING_AREA = 1024 ** 2
export const VULKAN_VAE_TILING_AREA = 768 ** 2
export const VIDEO_VAE_TILING_PIXEL_FRAMES = 8 * VAE_TILING_AREA

export function imageVaeTilingArea({
  backend,
  cpuFallback,
}: Pick<ServerSpec, 'backend' | 'cpuFallback'>): number {
  return !cpuFallback && backend === 'vulkan' ? VULKAN_VAE_TILING_AREA : VAE_TILING_AREA
}

type Generation = ImageGenerateRequest | VideoGenerateRequest

/** Both endpoints use the same sampler. Select only engine fields from the caller and catalog. */
function generationFields(job: Generation, family: DiffusionFamilyDefaults, seed: number) {
  const { prompt, width, height, cfgScale, steps } = job
  const method = job.samplingMethod ?? family.samplingMethod
  const shift = job.flowShift ?? family.flowShift
  const distilled = job.guidance ?? family.guidance
  const schedule = family.sigmas
  return {
    width,
    height,
    prompt,
    seed,
    negative_prompt: job.negativePrompt ?? '',
    sample_params: {
      guidance: {
        txt_cfg: cfgScale,
        ...(distilled !== undefined && { distilled_guidance: distilled }),
      },
      sample_steps: steps,
      ...(method && { sample_method: method }),
      ...(shift !== undefined && { flow_shift: shift }),
      // The final integration interval ends at zero. Catalog entries contain only the starts.
      ...(schedule?.length === steps && { custom_sigmas: schedule.concat(0) }),
    },
  }
}

function imageConditioning(job: ImageGenerateRequest, { init, mask, refs }: ResolvedInputs) {
  const mode = workflowOf(job)
  if (usesReferences(mode)) return refs.length ? { ref_images: refs.slice() } : {}
  if (!usesInitImage(mode)) return {}
  return {
    ...(init !== undefined && { init_image: init, strength: job.strength ?? defaultStrength(mode) }),
    ...(usesMask(mode) && mask !== undefined && { mask_image: mask }),
  }
}

export function buildImgGenRequest(
  request: ImageGenerateRequest,
  defaults: DiffusionFamilyDefaults,
  seed: number,
  inputs: ResolvedInputs,
  tilingArea = VAE_TILING_AREA
): Record<string, unknown> {
  return {
    ...generationFields(request, defaults, seed),
    ...imageConditioning(request, inputs),
    output_format: 'png',
    batch_count: Math.max(1, request.batchSize),
    ...(request.width * request.height > tilingArea && { vae_tiling_params: { enabled: true } }),
  }
}

export function buildVidGenRequest(
  request: VideoGenerateRequest,
  defaults: DiffusionFamilyDefaults,
  seed: number,
  inputs: ResolvedInputs,
  tiling?: VideoDecodeTiling
): Record<string, unknown> {
  const { frames = 1, fps = 24 } = defaults.video ?? {}
  const count = request.frames ?? frames
  const volume = count * request.width * request.height
  // An explicit one-tile plan also overrides the automatic threshold.
  const decode = tiling
    ? decodeTilingParams(tiling)
    : volume > VIDEO_VAE_TILING_PIXEL_FRAMES && { enabled: true }
  return {
    ...generationFields(request, defaults, seed),
    output_format: 'webm',
    fps: request.fps ?? fps,
    video_frames: count,
    ...(decode && { vae_tiling_params: decode }),
    ...(inputs.init !== undefined && { init_image: inputs.init }),
    ...(inputs.end !== undefined && { end_image: inputs.end }),
  }
}

function compact(value: string, limit: number): string {
  const points = Array.from(value)
  return points.length > limit ? points.slice(0, limit - 3).join('') + '...' : value
}

/** Diagnostics allowlist. Omit directories, prompts and other arbitrary command-line values. */
export function commandSummaryForLog(args: readonly string[]): string {
  const values = (name: string) => {
    const flag = '--' + name
    return args.flatMap((token, index) => {
      if (token.startsWith(flag + '=')) return [token.slice(flag.length + 1)]
      const next = args[index + 1]
      return token === flag && next !== undefined && isOperand(next) ? [next] : []
    })
  }
  const last = (name: string) => values(name).at(-1)
  const summary: string[] = []
  const model = last('diffusion-model')
  if (model) summary.push('model=' + compact(model.replace(/^.*[\\/]/, ''), 48))
  const width = last('width')
  const height = last('height')
  if (width && height) summary.push('size=' + compact(width, 8) + 'x' + compact(height, 8))
  for (const key of ['steps', 'seed', 'port', 'threads']) {
    const value = last(key === 'port' ? 'listen-port' : key)
    if (value) summary.push(key + '=' + compact(value, 16))
  }
  const backend = values('backend').join(',')
  if (backend) summary.push('backend=' + compact(backend, 32))
  return summary.join(' ')
}
