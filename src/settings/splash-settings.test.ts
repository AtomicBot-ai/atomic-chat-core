import { expect, it } from 'vitest'
import { parseSplashSettings, splashSettingArgs } from './splash-settings.js'

it('lets Splash choose automatic settings and disables its internal idle release', () => {
  expect(splashSettingArgs(parseSplashSettings({}), 'Qwen4-35B-A3B')).toEqual(['--idle-release', 'off'])
})

it('rejects invalid overrides and maps explicit limits to the bundled server', () => {
  expect(() => parseSplashSettings({ extra_args: '--host 0.0.0.0' })).toThrow(/settings/)
  expect(() => parseSplashSettings({ parallel_requests: 9 })).toThrow(/settings/)
  const settings = parseSplashSettings({
    context_length: 4096,
    parallel_requests: 2,
    max_memory_mib: 8192,
    kv_format: 'nvfp4',
    cache_disk_mib: 2048,
    persistent_cache: true,
    ane: false,
  })
  expect(() => splashSettingArgs(settings, 'Flint')).toThrow(/Qwen4/)
  expect(splashSettingArgs(settings, 'Qwen4-35B-A3B')).toEqual([
    '--idle-release',
    'off',
    '--max-context',
    '4096',
    '--max-memory',
    '8192M',
    '--max-concurrent-requests',
    '2',
    '--kv-format',
    'nvfp4',
    '--max-cache-disk',
    '2048M',
    '--disable-ane',
    '--persistent-cache',
  ])
})
