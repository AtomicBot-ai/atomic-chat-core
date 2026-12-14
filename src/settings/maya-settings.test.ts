import { expect, it } from 'vitest'
import { mayaLaunchOptions, parseMayaSettings } from './maya-settings.js'
import { canonicalProviderDefaults } from './store.js'

it('leaves Maya defaults untouched and maps only known tuning keys', () => {
  const defaults = canonicalProviderDefaults('atomic-engine')
  expect(mayaLaunchOptions(parseMayaSettings(defaults), true)).toEqual({ args: [], env: {} })
  const settings = parseMayaSettings({
    ssd_cache: 'auto',
    ssd_policy: 'lfu',
    ssd_preload: 'off',
    cpu_threads: 8,
    prefill_chunk: 512,
    dspark_vram: '96,48,32',
    dspark_conf: 0.4,
    untrusted: '--pack /tmp',
    args: ['--foo'],
  })
  expect(mayaLaunchOptions(settings, true)).toEqual({
    args: [
      '--ssd-cache',
      'auto',
      '--ssd-policy',
      'lfu',
      '--cpu-threads',
      '8',
      '--prefill-chunk',
      '512',
      '--dspark-conf',
      '0.4',
    ],
    env: { MAYA_DS4_STORE_PRELOAD: '0', MAYA_DS4_DRAFT_VRAM: '96,48,32' },
  })
  const noDraft = mayaLaunchOptions(settings, false)
  expect(noDraft.env).not.toHaveProperty('MAYA_DS4_DRAFT_VRAM')
  expect(noDraft.args).not.toContain('--dspark-conf')
})

it('opts into lossy options explicitly and allows forcing an inherited cache off', () => {
  expect(
    mayaLaunchOptions(
      parseMayaSettings({
        ssd_cache: 'off',
        disk_skip_w: 0.1,
        ram_skip_w: 0.03,
        disk_skip_auto: 'on',
        experts: 4,
      }),
      false
    )
  ).toEqual({
    args: ['--ssd-cache', 'off', '--experts', '4'],
    env: {
      MAYA_DS4_STORE_GB: '0',
      MAYA_DS4_DISK_SKIP_W: '0.1',
      MAYA_DS4_RAM_SKIP_W: '0.03',
      MAYA_DS4_DISK_SKIP_AUTO: '1',
    },
  })
  expect(mayaLaunchOptions(parseMayaSettings({ ssd_cache: 12.5 }), false).args).toEqual([
    '--ssd-cache',
    '12.5',
  ])
})
it.each([
  { ssd_cache: '--serve' },
  { ssd_cache: 1e7 },
  { ssd_cache: '' },
  { ssd_policy: 'other' },
  { ssd_preload: 'never' },
  { cpu_threads: -1 },
  { prefill_chunk: 2.2 },
  { dspark_vram: '1,,2' },
  { dspark_conf: 1.1 },
  { disk_skip_auto: 1 },
  { disk_skip_w: -1 },
  { ram_skip_w: Infinity },
  { experts: 0 },
  { experts: ['1'] },
])('rejects invalid Maya options %j', (raw) => {
  expect(() => parseMayaSettings(raw, true)).toThrow('Invalid Maya setting')
})
