import { AtomicCoreError } from '../contracts/index.js'

export const mayaSettingKeys = [
  'ssd_cache',
  'ssd_policy',
  'ssd_preload',
  'cpu_threads',
  'prefill_chunk',
  'dspark_vram',
  'dspark_conf',
  'disk_skip_w',
  'disk_skip_auto',
  'ram_skip_w',
  'experts',
] as const

type Key = (typeof mayaSettingKeys)[number]

// Blank persisted fields defer to the worker or its inherited environment.
export function parseMayaSettings(raw: Record<string, unknown>, explicit = false) {
  const values: Partial<Record<Key, string>> = {}
  for (const key of mayaSettingKeys) {
    const value = raw[key]
    if (value === undefined || (value === '' && !explicit)) continue
    const invalid = (): never => {
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid Maya setting: ' + key)
    }
    const s = typeof value === 'string' || typeof value === 'number' ? String(value) : invalid()
    const integer = (n: string) => /^\d+$/.test(n) && Number(n) <= 2147483647
    const decimal = /^\d+(?:\.\d+)?$/.test(s)
    switch (key) {
      case 'ssd_cache':
        if (s !== 'auto' && s !== 'off' && !(decimal && Number(s) <= 1e6)) invalid()
        break
      case 'ssd_policy':
        if (s !== 'lru' && s !== 'lfu') invalid()
        break
      case 'ssd_preload':
      case 'disk_skip_auto':
        if (s !== 'on' && s !== 'off') invalid()
        break
      case 'dspark_conf':
      case 'disk_skip_w':
      case 'ram_skip_w':
        if (!decimal || Number(s) > 1) invalid()
        break
      case 'dspark_vram':
        // Maya checks the block count and the expert limit against the loaded draft.
        if (!s.split(',').every(integer)) invalid()
        break
      case 'experts':
      case 'cpu_threads':
      case 'prefill_chunk':
        if (!integer(s) || (key === 'experts' && Number(s) === 0)) invalid()
    }
    values[key] = s
  }
  return values
}

export function mayaLaunchOptions(settings: ReturnType<typeof parseMayaSettings>, dspark: boolean) {
  const args: string[] = []
  const env: Record<string, string> = {}
  for (const key of mayaSettingKeys) {
    const value = settings[key]
    if (value === undefined || (!dspark && key.startsWith('dspark_'))) continue
    switch (key) {
      case 'ssd_preload':
        env.MAYA_DS4_STORE_PRELOAD = value === 'on' ? '1' : '0'
        break
      case 'dspark_vram':
        env.MAYA_DS4_DRAFT_VRAM = value
        break
      case 'disk_skip_auto':
        env.MAYA_DS4_DISK_SKIP_AUTO = value === 'on' ? '1' : '0'
        break
      case 'disk_skip_w':
      case 'ram_skip_w':
        env['MAYA_DS4_' + key.toUpperCase()] = value
        break
      default:
        // Maya consults STORE_GB even for an explicit --ssd-cache off.
        if (key === 'ssd_cache' && (value === 'off' || Number(value) === 0)) env.MAYA_DS4_STORE_GB = '0'
        args.push('--' + key.replaceAll('_', '-'), value)
    }
  }
  return { args, env }
}
