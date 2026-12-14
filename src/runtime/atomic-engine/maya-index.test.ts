import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { gguf, tokens } from '../../../test/fixtures/atomic-engine/maya.js'
import { readMayaFile } from './maya-gguf.js'
import { mayaIndex } from './maya-index.js'
it('indexes split experts, attention slices and PLE without duplicating payloads', async () => {
  const data = await makeTmpDataFolder()
  try {
    const path = join(data.root, 'model.gguf')
    await writeFile(path, gguf)
    const file = await readMayaFile(path)
    const idx = mayaIndex([file], [])
    expect(idx.engram.subarray(0, 4).toString()).toBe('DSE1')
    expect(idx.engram.readBigInt64LE(28 + 4 * tokens.length + 8)).toBe(7n)
    expect(idx.tensors.map((x) => x.t.name)).toContain('layers.0.engram.embed.weight')
    expect(idx.tensors.at(-1)?.t).toMatchObject({
      name: 'layers.0.attn.wo_a.slice.1.weight',
      bytes: 68,
      shape: [2, 32],
    })
    expect(idx.tensors.at(-3)?.t).toMatchObject({
      name: 'layers.0.ffn.experts.1.w1.weight',
      bytes: 272,
      shape: [16, 32],
    })
    expect(() => mayaIndex([file], [], file)).toThrow('DSpark')
    expect(() => mayaIndex([file, file], [])).toThrow('shard set')
  } finally {
    await data.cleanup()
  }
})
