import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { gguf } from '../../../test/fixtures/atomic-engine/maya.js'
import { readMayaFile } from './maya-gguf.js'
it('reads absolute offsets and refuses truncated weight ranges', async () => {
  const data = await makeTmpDataFolder()
  try {
    const path = join(data.root, 'test.gguf')
    await writeFile(path, gguf)
    const file = await readMayaFile(path)
    expect(file.tensors.at(-1)).toMatchObject({ shape: [2, 2, 32], bytes: 136 })
    await writeFile(path, gguf.subarray(0, -64))
    await expect(readMayaFile(path)).rejects.toThrow('range')
  } finally {
    await data.cleanup()
  }
})
