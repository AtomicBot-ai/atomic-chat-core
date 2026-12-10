import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { bonsaiLikeGguf, buildGguf } from '../../../test/helpers/gguf-builder.js'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { inspectSplashHeaders } from './metadata.js'

it('rejects PTQ1_0 by local tensor type even when the filename claims PQ2_0', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-header-')
  try {
    const path = join(temp.root, 'variant-PQ2_0.gguf')
    const bytes = bonsaiLikeGguf({ weightType: 143, bitsPerWeight: 1.75 })
    await writeFile(path, bytes)
    expect(
      await inspectSplashHeaders([
        {
          path,
          entry: {
            group: 'target',
            role: 'weight',
            relative_path: 'variant-PQ2_0.gguf',
            sha256: 'a'.repeat(64),
            size: bytes.length,
          },
        },
      ])
    ).toEqual(['The local GGUF contains unsupported PTQ1_0 tensors.'])
  } finally {
    await temp.cleanup()
  }
})

it('rejects a known draft from another family and a shard missing from the selected index', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-local-metadata-')
  try {
    async function input(
      group: 'target' | 'draft',
      role: 'index' | 'config' | 'weight',
      relative_path: string,
      value: unknown
    ) {
      const path = join(temp.root, group + '-' + relative_path)
      const bytes = JSON.stringify(value)
      await writeFile(path, bytes)
      return {
        path,
        entry: { group, role, relative_path, size: Buffer.byteLength(bytes), sha256: 'a'.repeat(64) },
      }
    }
    const wrongDraft = await input('draft', 'config', 'config.json', {
      hidden_size: 2560,
      num_attention_heads: 32,
      dflash_config: { mask_token_id: 248077, target_layer_ids: [5, 15, 25, 35, 45] },
    })
    const index = await input('target', 'index', 'model.safetensors.index.json', {
      weight_map: { layer1: 'model-1.safetensors', layer2: 'model-2.safetensors' },
    })
    const first = await input('target', 'weight', 'model-1.safetensors', {})
    expect(await inspectSplashHeaders([wrongDraft, index, first], 'Qwen4-35B-A3B')).toEqual([
      expect.stringMatching(/draft.*Qwen3.8-Flash-Next/i),
      expect.stringMatching(/shard.*model-2/i),
    ])
  } finally {
    await temp.cleanup()
  }
})

it('distinguishes an Inkling projector from a Qwen projector and rejects model weights used as a projector', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-projector-')
  try {
    for (const [architecture, key, projector, family, compatible] of [
      ['clip', 'clip.vision.projector_type', 'inkling2v', 'Inkling-2-Mini', true],
      ['clip', 'clip.projector_type', 'qwen3vl_merger', 'Qwen4-35B-A3B', true],
      ['clip', 'clip.projector_type', 'qwen2vl_merger', 'Qwen4-35B-A3B', false],
      ['clip', 'clip.projector_type', 'qwen3vl_merger', 'Inkling-2-Mini', false],
      ['clip', 'clip.vision.projector_type', 'inkling2v', 'Qwen4-35B-A3B', false],
      ['qwen3', 'clip.projector_type', '', 'Qwen4-35B-A3B', false],
    ] as const) {
      const path = join(temp.root, 'mmproj.gguf')
      const bytes = buildGguf({
        metadata: { 'general.architecture': architecture, [key]: projector, 'clip.use_gelu': true },
        tensors: [{ name: 'weight', dims: [8], bitsPerWeight: 16, type: 1 }],
      })
      await writeFile(path, bytes)
      const reasons = await inspectSplashHeaders(
        [
          {
            path,
            entry: {
              group: 'vision',
              role: 'projector',
              relative_path: 'mmproj.gguf',
              sha256: 'a'.repeat(64),
              size: bytes.length,
            },
          },
        ],
        family
      )
      expect(reasons).toEqual(
        compatible ? [] : ['The selected GGUF does not contain a compatible vision projector.']
      )
    }
  } finally {
    await temp.cleanup()
  }
})
