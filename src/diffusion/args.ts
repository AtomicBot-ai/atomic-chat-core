import { join, win32 } from 'node:path'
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

export function offloadFlags(policy: DiffusionOffloadPolicy): string[] {
  switch (policy) {
    case 'none':
      return []
    case 'group':
      return ['--offload-to-cpu']
    case 'model':
      return ['--offload-to-cpu', '--vae-tiling']
  }
}

export function offloadCpuModules(policy: DiffusionOffloadPolicy): CpuModule[] {
  return policy === 'model' ? ['te', 'vae'] : []
}

export function cpuBackendFlags(modules: readonly CpuModule[]): string[] {
  const order: CpuModule[] = ['te', 'vae']
  const assignments = order.filter((name) => modules.includes(name)).map((name) => name + '=cpu')
  return assignments.length ? ['--backend', assignments.join(',')] : []
}

export function speedFlags(build: number | undefined): string[] {
  // Unknown builds need the backward-compatible aliases.
  if (build === undefined || build < MODULE_ASSIGNMENT_FLAGS_BUILD) {
    return ['--diffusion-fa', '--diffusion-conv-direct']
  }
  return ['--flash-attn', 'off,diffusion=on', '--conv-direct', 'auto,diffusion=on,controlnet=on']
}

export function metalTextEncoderCpuModules(isMacos: boolean, envOverride: string | undefined): CpuModule[] {
  const gpu = /^(1|true|yes|on)$/i.test(envOverride?.trim() ?? '')
  return isMacos && !gpu ? ['te'] : []
}

export function isM5Brand(brand: string): boolean {
  return /^(?:Apple\s+)?M5\b/i.test(brand.trim())
}

export function hostEnv(
  platform: NodeJS.Platform,
  backend: DiffusionBackend,
  cpuBrand: string | undefined
): Record<string, string> {
  if (platform === 'darwin' && backend === 'metal' && isM5Brand(cpuBrand ?? '')) {
    return { GGML_METAL_TENSOR_DISABLE: '1' }
  }
  return {}
}

function looksLikeOption(token: string): boolean {
  return /^-(?!\d)/.test(token)
}

export function withoutDeviceBackendFlags(flags: readonly string[]): string[] {
  return flags.filter((token, index) => {
    if (token === '--backend' || token.startsWith('--backend=')) return false
    return looksLikeOption(token) || flags[index - 1] !== '--backend'
  })
}

export function cpuBackendExtraArgs(extraArgs: readonly string[]): string[] {
  // sd-server accumulates backend assignments, so adding a final default alone can leave a GPU active.
  return [...withoutDeviceBackendFlags(extraArgs), '--backend', 'cpu']
}

export function loadExtraArgs(envValue: string | undefined): string[] {
  return envValue?.trim().toLowerCase() === 'cpu' ? cpuBackendExtraArgs([]) : []
}

export function isGgmlUnsupportedOpAbort(text: string): boolean {
  return /\bggml_abort\b/i.test(text) && /\bunsupported\s+op(?:eration)?s?\b/i.test(text)
}

export function buildServerArgs(
  spec: ServerSpec,
  port: number,
  scratchDir: string,
  host: ArgsHost
): string[] {
  const { files, offload, threads } = spec
  const filesByFlag = {
    '--diffusion-model': files.diffusionModel,
    '--vae': files.vae,
    '--audio-vae': files.audioVae,
    '--embeddings-connectors': files.embeddingsConnectors,
    '--clip_l': files.clipL,
    '--t5xxl': files.t5xxl,
    // Both names map to the same slot. Older catalogs supplied qwen2vl last.
    '--llm': files.qwen2vl || files.llm,
    '--llm_vision': files.llmVision,
    '--vae-format': files.vaeFormat,
  }
  const modules = [
    ...offloadCpuModules(offload),
    ...metalTextEncoderCpuModules(host.platform === 'darwin', host.env[METAL_TE_GPU_ENV]),
  ]

  return [
    ...Object.entries(filesByFlag).flatMap(([flag, file]) => (file ? [flag, file] : [])),
    '--listen-ip',
    '127.0.0.1',
    '--listen-port',
    String(port),
    '--lora-model-dir',
    join(scratchDir, '..', 'loras'),
    '--hires-upscalers-dir',
    scratchDir,
    '--embd-dir',
    scratchDir,
    ...(threads === undefined ? [] : ['--threads', String(threads)]),
    ...offloadFlags(offload),
    ...cpuBackendFlags(modules),
    ...speedFlags(sdcppBuildOf(spec.tag)),
    '-v',
    ...spec.extraArgs,
  ]
}

export const VAE_TILING_AREA = 1024 ** 2
export const VULKAN_VAE_TILING_AREA = 768 ** 2
export const VIDEO_VAE_TILING_PIXEL_FRAMES = 8 * 1024 ** 2

export function imageVaeTilingArea(spec: Pick<ServerSpec, 'backend' | 'cpuFallback'>): number {
  return spec.backend === 'vulkan' && !spec.cpuFallback ? VULKAN_VAE_TILING_AREA : VAE_TILING_AREA
}

/** Both endpoints use the same sampler and accept only resolved request parameters. */
function generationFields(
  request: ImageGenerateRequest | VideoGenerateRequest,
  defaults: DiffusionFamilyDefaults,
  seed: number
) {
  const method = request.samplingMethod ?? defaults.samplingMethod
  const shift = request.flowShift ?? defaults.flowShift
  const distilled = request.guidance ?? defaults.guidance
  const { sigmas } = defaults

  return {
    prompt: request.prompt,
    negative_prompt: request.negativePrompt ?? '',
    width: request.width,
    height: request.height,
    seed,
    sample_params: {
      sample_steps: request.steps,
      ...(method && { sample_method: method }),
      ...(shift !== undefined && { flow_shift: shift }),
      // Each step needs two adjacent sigmas. The catalog leaves the final zero implicit.
      ...(sigmas?.length === request.steps && { custom_sigmas: [...sigmas, 0] }),
      guidance: {
        txt_cfg: request.cfgScale,
        ...(distilled !== undefined && { distilled_guidance: distilled }),
      },
    },
  }
}

export function buildImgGenRequest(
  request: ImageGenerateRequest,
  defaults: DiffusionFamilyDefaults,
  seed: number,
  inputs: ResolvedInputs,
  tilingArea = VAE_TILING_AREA
): Record<string, unknown> {
  const workflow = workflowOf(request)
  const body: Record<string, unknown> = {
    ...generationFields(request, defaults, seed),
    batch_count: Math.max(1, request.batchSize),
    output_format: 'png',
  }
  if (request.width * request.height > tilingArea) body['vae_tiling_params'] = { enabled: true }
  if (usesInitImage(workflow) && inputs.init) {
    body['init_image'] = inputs.init
    body['strength'] = request.strength ?? defaultStrength(workflow)
  }
  if (usesMask(workflow) && inputs.mask) body['mask_image'] = inputs.mask
  if (usesReferences(workflow) && inputs.refs.length) body['ref_images'] = [...inputs.refs]
  return body
}

export function buildVidGenRequest(
  request: VideoGenerateRequest,
  defaults: DiffusionFamilyDefaults,
  seed: number,
  inputs: ResolvedInputs,
  tiling?: VideoDecodeTiling
): Record<string, unknown> {
  const frames = request.frames ?? defaults.video?.frames ?? 1
  const large = request.width * request.height * frames > VIDEO_VAE_TILING_PIXEL_FRAMES
  // An explicit single-tile plan disables tiling even for large clips.
  const decode = tiling ? decodeTilingParams(tiling) : large && { enabled: true }
  return {
    ...generationFields(request, defaults, seed),
    video_frames: frames,
    fps: request.fps ?? defaults.video?.fps ?? 24,
    output_format: 'webm',
    ...(inputs.init && { init_image: inputs.init }),
    ...(inputs.end && { end_image: inputs.end }),
    ...(decode && { vae_tiling_params: decode }),
  }
}

const numericFlags = new Set(['--listen-port', '--threads', '--width', '--height', '--steps', '--seed'])

/** Read only fields safe to report. A prompt may itself look like an option. */
export function commandSummaryForLog(args: readonly string[]): string {
  let model = ''
  const numbers = new Map<string, string>()
  const devices: string[] = []
  for (let i = 0; i < args.length; i++) {
    const token = args[i]!
    if (/^(?:--(?:negative-)?prompt|-[pn])$/.test(token)) {
      i++
      continue
    }
    const eq = token.indexOf('=')
    const flag = eq < 0 ? token : token.slice(0, eq)
    if (!numericFlags.has(flag) && flag !== '--diffusion-model' && flag !== '--backend') continue
    const value = eq < 0 ? args[i + 1] : token.slice(eq + 1)
    if (!value || looksLikeOption(value)) continue
    if (eq < 0) i++
    if (flag === '--diffusion-model') model = win32.basename(value).replace(/\s+/g, ' ')
    else if (flag === '--backend') {
      if (/^[\w.,=:-]+$/.test(value)) devices.push(value)
    } else if (/^-?\d+$/.test(value)) numbers.set(flag, value)
  }

  const fields: string[] = []
  const add = (name: string, value: string | undefined) => {
    if (!value) return
    const chars = Array.from(value)
    fields.push(name + '=' + (chars.length > 48 ? chars.slice(0, 45).join('') + '...' : value))
  }
  add('model', model)
  const width = numbers.get('--width')
  const height = numbers.get('--height')
  if (width && height) add('size', width + 'x' + height)
  add('steps', numbers.get('--steps'))
  add('seed', numbers.get('--seed'))
  add('port', numbers.get('--listen-port'))
  add('threads', numbers.get('--threads'))
  add('backend', devices.join(','))
  return fields.join(' ')
}
