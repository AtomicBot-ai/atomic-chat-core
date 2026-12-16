import { dirname, join, win32 } from 'node:path'
import { AtomicCoreError, type SystemInfo } from '../../contracts/index.js'
import { ggufShardSetPaths } from '../../models/index.js'
import { STANDARD_CACHE_TYPES } from './args.js'

export interface SparkRecipe {
  id: string
  bucket: number
  recipe: string
  flags: Record<string, string | boolean>
  draft: number
  weights: number[]
  mmproj: number
}

export const SPARK_BACKEND = 'win-cuda-13.5-arm64'
export interface SparkOverrides {
  rtx_spark?: Record<string, string | boolean>
  rtx_spark_recipe?: string
}
export interface SparkLoad {
  profile: SparkRecipe
  version: string
}

export function matchesSpark(
  info: Pick<SystemInfo, 'os_type' | 'total_memory'> & {
    cpu: { arch: string }
    gpus: Array<{
      vendor?: string
      nvidia_info?: unknown
      vulkan_info?: { vendor_id?: number; device_id?: number } | null
    }>
  },
  profile: SparkRecipe
) {
  const ram = info.total_memory / 1024
  const bucket = ram >= 96 ? 128 : ram >= 56 ? 64 : 48
  return (
    info.os_type === 'windows' &&
    /^(arm64|aarch64)$/i.test(info.cpu.arch) &&
    info.gpus.some(
      (g) => g.nvidia_info || g.vendor?.toUpperCase() === 'NVIDIA' || g.vulkan_info?.vendor_id === 0x10de
    ) &&
    ram >= 40 &&
    (!profile.bucket || bucket === profile.bucket)
  )
}

const integers = new Set(['--ctx-size', '--batch-size', '--ubatch-size', '--parallel', '--spec-draft-n-max'])
const sampling = new Set([
  '--temp',
  '--top-p',
  '--top-k',
  '--min-p',
  '--presence-penalty',
  '--repeat-penalty',
  '--frequency-penalty',
  '--repeat-last-n',
])

function validValue(key: string, value: unknown, profile: SparkRecipe) {
  if (key === '--spec-draft-backend-sampling') return typeof value === 'boolean'
  if (typeof value !== 'string') return false
  if (key === '--spec-type') return value === 'none' || value === profile.flags[key]
  if (key === '-fa' || key === '--fit' || key === '-lzm') return ['on', 'off'].includes(value)
  if (key === '--cache-type-k' || key === '--cache-type-v') return STANDARD_CACHE_TYPES.includes(value)
  if (key === '--chat-template-kwargs')
    return ['{"enable_thinking":true}', '{"enable_thinking":false}'].includes(value)
  if (key === '--spec-draft-model')
    return win32.isAbsolute(value) && /\.gguf$/i.test(value) && !value.includes('\0')
  if (!/^-?\d+(?:\.\d+)?$/.test(value) || !Number.isFinite(Number(value))) return false
  if (integers.has(key)) return Number.isSafeInteger(Number(value)) && Number(value) > 0
  if (key === '-ngl' || key === '--spec-draft-ngl')
    return Number.isSafeInteger(Number(value)) && Number(value) >= 0
  return sampling.has(key)
}

// The model marker identifies a compiled template. Never splice arbitrary arguments from model.yml.
export async function sparkArguments(
  profile: SparkRecipe,
  model: string,
  projector: string | undefined,
  changes: unknown,
  size: (path: string) => Promise<number | undefined>
) {
  const flags = { ...profile.flags }
  if (changes !== undefined) {
    if (!changes || typeof changes !== 'object' || Array.isArray(changes))
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid RTX Spark settings.')
    for (const [key, value] of Object.entries(changes)) {
      if (!validValue(key, value, profile))
        throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid RTX Spark setting: ' + key)
      flags[key] = value as string | boolean
    }
  }
  const weights = ggufShardSetPaths(model)
  if (!projector || weights.length !== profile.weights.length)
    throw new AtomicCoreError(
      'INVALID_ARGUMENT',
      'Incomplete RTX Spark model or projector. Download the complete profile again.'
    )
  const check = async (path: string, expected?: number) => {
    const actual = await size(path)
    if (!actual || (expected !== undefined && actual !== expected))
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Missing or incomplete RTX Spark file: ' + path)
  }
  await Promise.all(weights.map((path, i) => check(path, profile.weights[i])))
  await check(projector, profile.mmproj)
  if (flags['--spec-type'] === 'none') {
    for (const key of Object.keys(flags)) if (key.startsWith('--spec-')) delete flags[key]
  } else {
    const standard = flags['--spec-draft-model'] === '{draft}'
    const draft = standard ? join(dirname(model), 'spark-draft.gguf') : String(flags['--spec-draft-model'])
    await check(draft, standard ? profile.draft : undefined)
    flags['--spec-draft-model'] = draft
  }
  const argv = ['-m', model, '--mmproj', projector]
  for (const [key, value] of Object.entries(flags)) {
    if (value === false) continue
    argv.push(key)
    if (value !== true) argv.push(String(value))
  }
  return {
    argv,
    ctx: Number(flags['--ctx-size']),
    layers: flags['-ngl'] === undefined ? -1 : Number(flags['-ngl']),
    fit: flags['--fit'] === 'on',
  }
}
// NVIDIA/local-ai-inference-recipes v0.77 (2897ff7), RTX Spark Windows.
export const sparkRecipes: SparkRecipe[] = [
  {
    id: 'AtomicChat/Qwen3.8-27B-AD-IQ4_XS',
    bucket: 48,
    recipe: 'qwen/qwen3.8-27b/rtx-spark/windows/llama-cpp/24gb/iq4-xs/vision-dflash',
    flags: {
      '--batch-size': '4096',
      '--ubatch-size': '512',
      '--ctx-size': '105472',
      '--parallel': '1',
      '-ngl': '999',
      '--spec-type': 'draft-dflash',
      '--spec-draft-n-max': '7',
      '--spec-draft-model': '{draft}',
      '--spec-draft-backend-sampling': true,
      '--temp': '1.0',
      '--top-p': '0.95',
      '--top-k': '20',
      '--min-p': '0.0',
      '--presence-penalty': '0.0',
      '--repeat-penalty': '1.0',
    },
    draft: 1143006816,
    weights: [16512935392],
    mmproj: 927606912,
  },
  {
    id: 'AtomicChat/Qwen3.8-27B-AD-Q4_K_M',
    bucket: 64,
    recipe: 'qwen/qwen3.8-27b/rtx-spark/windows/llama-cpp/28gb/q4-k-m/vision-dflash',
    flags: {
      '--batch-size': '4096',
      '--ubatch-size': '512',
      '--ctx-size': '138240',
      '--parallel': '1',
      '-ngl': '999',
      '--spec-type': 'draft-dflash',
      '--spec-draft-n-max': '7',
      '--spec-draft-model': '{draft}',
      '--spec-draft-backend-sampling': true,
      '--temp': '1.0',
      '--top-p': '0.95',
      '--top-k': '20',
      '--min-p': '0.0',
      '--presence-penalty': '0.0',
      '--repeat-penalty': '1.0',
    },
    draft: 1143006816,
    weights: [17120781792],
    mmproj: 927606912,
  },
  {
    id: 'AtomicChat/Qwen3.8-Flash-Next-AD-3.84bpw-IQ4_XS-M64',
    bucket: 128,
    recipe: 'qwen/qwen3.8-flash-next/rtx-spark/windows/llama-cpp/78gb/iq4-xs/vision-mtp',
    flags: {
      '--batch-size': '2048',
      '--ubatch-size': '512',
      '--ctx-size': '262144',
      '--parallel': '1',
      '-fa': 'on',
      '-lzm': 'on',
      '--temp': '1.0',
      '--top-p': '0.95',
      '--top-k': '20',
      '--min-p': '0.0',
      '--presence-penalty': '0.0',
      '--repeat-penalty': '1.0',
      '--spec-type': 'draft-mtp',
      '--spec-draft-n-max': '3',
      '--spec-draft-model': '{draft}',
    },
    draft: 4137429280,
    weights: [44889559520, 1641176992, 38400184512],
    mmproj: 907542784,
  },
  {
    id: 'AtomicChat/NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0',
    bucket: 0,
    recipe: 'nvidia/nemotron-bolt-e4b/rtx-spark/windows/llama-cpp/q8-k-xl',
    flags: {
      '-ngl': '999',
      '--ctx-size': '65536',
      '--batch-size': '1024',
      '--ubatch-size': '512',
      '-fa': 'on',
      '--parallel': '1',
      '--spec-type': 'draft-dflash',
      '--spec-draft-n-max': '7',
      '--spec-draft-model': '{draft}',
      '--chat-template-kwargs': '{"enable_thinking":true}',
      '--spec-draft-backend-sampling': true,
      '--fit': 'off',
      '--spec-draft-ngl': '999',
    },
    draft: 736812096,
    weights: [8031245312],
    mmproj: 990373664,
  },
]
