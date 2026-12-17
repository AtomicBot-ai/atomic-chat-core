import { join } from 'node:path'
import { describe, it, expect } from 'vitest'
import { matchesSpark, sparkRecipes, sparkArguments } from './rtx-spark.js'

const hardware = {
  os_type: 'windows' as const,
  cpu: { arch: 'arm64' },
  total_memory: 65536,
  gpus: [{ vulkan_info: { vendor_id: 0x10de } }],
}
describe('matchesSpark', () => {
  const n1x = {
    os_type: 'windows' as const,
    cpu: { arch: 'arm64', name: 'NVIDIA RTX Spark N1X (6144-core GPU, 20-core CPU)' },
    total_memory: 32955,
    gpus: [
      { name: 'NVIDIA NPU', vendor: 'NVIDIA', total_memory: 0 },
      { name: 'NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)', total_memory: 31232 },
    ],
  }

  it('recognizes split N1X memory and prioritizes installed capacity over GPU and OS sizes', () => {
    for (const [device, memory] of [
      [n1x, 64],
      [{ ...n1x, installed_memory: 65536, gpus: [] }, 64],
      [{ ...n1x, cpu: { arch: 'aarch64' }, installed_memory: 49152 }, 48],
      [{ ...n1x, installed_memory: 131072 }, 128],
      [{ ...n1x, total_memory: 0, gpus: [] }, 48],
      [{ ...n1x, gpus: [{ name: 'RTX Spark', total_memory: 80000 }] }, 128],
    ] satisfies Array<[Parameters<typeof matchesSpark>[0], number]>) {
      expect(sparkRecipes.filter((p) => matchesSpark(device, p)).map((p) => p.bucket)).toEqual([memory, 0])
    }
  })

  it('never applies the Spark carveout to other platforms or named non-Spark cards', () => {
    for (const device of [
      { ...n1x, os_type: 'macos' as const },
      { ...n1x, os_type: 'linux' as const },
      { ...n1x, cpu: { arch: 'x86_64' } },
      {
        ...n1x,
        cpu: { arch: 'arm64', name: 'Snapdragon' },
        total_memory: 65536,
        gpus: [{ name: 'NVIDIA GeForce RTX 4090', vendor: 'NVIDIA', total_memory: 24576 }],
      },
    ]) {
      expect(sparkRecipes.some((p) => matchesSpark(device, p))).toBe(false)
    }
  })

  it('requires Windows, ARM64, NVIDIA and the matching memory window', () => {
    const profile = sparkRecipes[1]!
    expect(matchesSpark(hardware, profile)).toBe(true)
    expect(
      matchesSpark({ ...hardware, cpu: { arch: 'aarch64' }, gpus: [{ nvidia_info: {} }] }, profile)
    ).toBe(true)
    for (const delta of [
      { os_type: 'linux' as const },
      { cpu: { arch: 'x64' } },
      { gpus: [{ vendor: 'AMD' }] },
      { total_memory: 55 * 1024 },
      { total_memory: 96 * 1024 },
    ])
      expect(matchesSpark({ ...hardware, ...delta }, profile)).toBe(false)
    expect(matchesSpark({ ...hardware, total_memory: 39999 }, sparkRecipes[3]!)).toBe(false)
  })
})
const expected = [
  [
    '-m',
    '{model}',
    '--mmproj',
    '{mmproj}',
    '--batch-size',
    '4096',
    '--ubatch-size',
    '512',
    '--ctx-size',
    '105472',
    '--parallel',
    '1',
    '-ngl',
    '999',
    '--spec-type',
    'draft-dflash',
    '--spec-draft-n-max',
    '7',
    '--spec-draft-model',
    '{draft}',
    '--spec-draft-backend-sampling',
    '--temp',
    '1.0',
    '--top-p',
    '0.95',
    '--top-k',
    '20',
    '--min-p',
    '0.0',
    '--presence-penalty',
    '0.0',
    '--repeat-penalty',
    '1.0',
  ],
  [
    '-m',
    '{model}',
    '--mmproj',
    '{mmproj}',
    '--batch-size',
    '4096',
    '--ubatch-size',
    '512',
    '--ctx-size',
    '138240',
    '--parallel',
    '1',
    '-ngl',
    '999',
    '--spec-type',
    'draft-dflash',
    '--spec-draft-n-max',
    '7',
    '--spec-draft-model',
    '{draft}',
    '--spec-draft-backend-sampling',
    '--temp',
    '1.0',
    '--top-p',
    '0.95',
    '--top-k',
    '20',
    '--min-p',
    '0.0',
    '--presence-penalty',
    '0.0',
    '--repeat-penalty',
    '1.0',
  ],
  [
    '-m',
    '{model}',
    '--mmproj',
    '{mmproj}',
    '--batch-size',
    '2048',
    '--ubatch-size',
    '512',
    '--ctx-size',
    '262144',
    '--parallel',
    '1',
    '-fa',
    'on',
    '-lzm',
    'on',
    '--temp',
    '1.0',
    '--top-p',
    '0.95',
    '--top-k',
    '20',
    '--min-p',
    '0.0',
    '--presence-penalty',
    '0.0',
    '--repeat-penalty',
    '1.0',
    '--spec-type',
    'draft-mtp',
    '--spec-draft-n-max',
    '3',
    '--spec-draft-model',
    '{draft}',
  ],
  [
    '-m',
    '{model}',
    '--mmproj',
    '{mmproj}',
    '-ngl',
    '999',
    '--ctx-size',
    '65536',
    '--batch-size',
    '1024',
    '--ubatch-size',
    '512',
    '-fa',
    'on',
    '--parallel',
    '1',
    '--spec-type',
    'draft-dflash',
    '--spec-draft-n-max',
    '7',
    '--spec-draft-model',
    '{draft}',
    '--chat-template-kwargs',
    '{"enable_thinking":true}',
    '--spec-draft-backend-sampling',
    '--fit',
    'off',
    '--spec-draft-ngl',
    '999',
  ],
]
describe('sparkArguments', () => {
  for (const [i, p] of sparkRecipes.entries()) {
    it('matches NVIDIA v0.77 argv for ' + p.recipe, async () => {
      const names = p.weights.map((_, j) =>
        p.weights.length === 1 ? 'model.gguf' : 'flash-0000' + (j + 1) + '-of-00003.gguf'
      )
      const model = names[0]!,
        mmproj = 'mmproj.gguf',
        draft = 'spark-draft.gguf'
      const sizes = new Map(
        [...names, mmproj, draft].map((name, k) => [name, [...p.weights, p.mmproj, p.draft][k]])
      )
      const result = await sparkArguments(p, model, mmproj, {}, async (path) => sizes.get(path))
      expect(result.argv).toEqual(
        expected[i]!.map((v) =>
          v === '{model}' ? model : v === '{mmproj}' ? mmproj : v === '{draft}' ? draft : v
        )
      )
      for (const missing of sizes.keys())
        await expect(
          sparkArguments(p, model, mmproj, {}, async (path) => (path === missing ? 0 : sizes.get(path)))
        ).rejects.toThrow(/incomplete/)
    })
  }
  it('isolates explicit changes and rejects unrecognised switches', async () => {
    const p = sparkRecipes[1]!
    const size = async (path: string) => (path === join('dir', 'model') ? p.weights[0] : p.mmproj)
    const { argv, ctx } = await sparkArguments(
      p,
      join('dir', 'model'),
      'proj',
      { '--ctx-size': '4096', '--temp': '0.5', '--spec-type': 'none' },
      size
    )
    expect(ctx).toBe(4096)
    expect(argv).not.toContain('--spec-type')
    expect(argv).toContain('0.5')
    expect(p.flags['--ctx-size']).toBe('138240')
    for (const changes of [
      { '--host': 'remote' },
      { '--ctx-size': '0' },
      { '--temp': '--slots' },
      { '--spec-draft-model': 'relative.gguf' },
    ])
      await expect(sparkArguments(p, 'm', 'proj', changes, size)).rejects.toThrow(/Invalid RTX/)
  })
})
