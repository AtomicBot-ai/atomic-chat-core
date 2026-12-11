import { AtomicCoreError } from '../contracts/index.js'
import type { SplashFamily } from '../contracts/index.js'

export interface SplashSettings {
  context_length: number
  max_memory_mib: number
  parallel_requests: number
  cache_disk_mib: number
  kv_format: 'auto' | 'int8' | 'bf16' | 'nvfp4'
  vision: 'auto' | 'off'
  persistent_cache: boolean
  ane: boolean
  timeout: number
}

const defaults: SplashSettings = {
  context_length: 0,
  max_memory_mib: 0,
  parallel_requests: 0,
  cache_disk_mib: -1,
  kv_format: 'auto',
  vision: 'auto',
  persistent_cache: false,
  ane: true,
  timeout: 1800,
}

export function parseSplashSettings(raw: Record<string, unknown>): SplashSettings {
  const values = { ...defaults, ...raw }
  const int = (key: keyof SplashSettings, min: number, max: number) => {
    const value = values[key]
    return typeof value === 'number' && Number.isSafeInteger(value) && value >= min && value <= max
  }
  if (
    Object.keys(raw).some((key) => !Object.hasOwn(defaults, key)) ||
    !int('context_length', 0, 1_048_576) ||
    !int('max_memory_mib', 0, 1_048_576) ||
    !int('parallel_requests', 0, 8) ||
    !int('cache_disk_mib', -1, 1_048_576) ||
    !int('timeout', 1, 86_400) ||
    !['auto', 'int8', 'bf16', 'nvfp4'].includes(values.kv_format) ||
    !['auto', 'off'].includes(values.vision) ||
    typeof values.persistent_cache !== 'boolean' ||
    typeof values.ane !== 'boolean' ||
    (values.persistent_cache && values.cache_disk_mib === 0)
  )
    throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid Splash settings or incompatible cache settings.')
  return values
}

export function splashSettingArgs(settings: SplashSettings, family: SplashFamily): string[] {
  if (settings.kv_format === 'nvfp4' && family !== 'Qwen4-35B-A3B')
    throw new AtomicCoreError('MODEL_ENGINE_INCOMPATIBLE', 'NVFP4 KV requires Splash Qwen4-35B-A3B.')
  const args = ['--idle-release', 'off']
  if (settings.context_length) args.push('--max-context', String(settings.context_length))
  if (settings.max_memory_mib) args.push('--max-memory', `${settings.max_memory_mib}M`)
  if (settings.parallel_requests) args.push('--max-concurrent-requests', String(settings.parallel_requests))
  if (settings.kv_format !== 'auto') args.push('--kv-format', settings.kv_format)
  if (settings.cache_disk_mib >= 0)
    args.push('--max-cache-disk', settings.cache_disk_mib === 0 ? '0' : `${settings.cache_disk_mib}M`)
  if (!settings.ane) args.push('--disable-ane')
  if (settings.persistent_cache) args.push('--persistent-cache')
  return args
}
