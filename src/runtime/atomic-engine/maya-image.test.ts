import { readFile, writeFile, readdir } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { mayaPictures } from './maya-image.js'
it.skipIf(process.platform === 'win32')(
  'expands image spans and serializes and removes DSI1 input',
  async () => {
    const data = await makeTmpDataFolder()
    try {
      const exe = join(data.root, 'worker')
      await writeFile(
        exe,
        "#!/bin/sh\ncat >/dev/null\nprintf '\\001\\000\\000\\000\\001\\000\\000\\000\\377\\000\\000'\n",
        { mode: 0o755 }
      )
      const ids = [0, 129264, 1]
      const img = { mime: 'image/png', base64: 'AQ==' }
      const worker = { exe, cwd: data.root, dspark: false, vision: true, env: process.env }
      const signal = new AbortController().signal
      const pictures = await mayaPictures(worker, ids, [img], 8192, signal)
      const result = await readFile(join(data.root, pictures!.file))
      expect(result.toString('ascii', 0, 4)).toBe('DSI1')
      expect(result.readBigInt64LE(8)).toBe(1n)
      expect(result.readInt32LE(16)).toBe(546)
      expect(ids.length).toBe(2 + 13 * 14 + 2)
      expect(result.subarray(24, 27)).toEqual(Buffer.from([255, 0, 0]))
      await pictures!.cleanup()
      expect(await readdir(data.root)).not.toContain(pictures!.file)
      await expect(
        mayaPictures(worker, [129264], [{ ...img, mime: 'image/gif' }], 8192, signal)
      ).rejects.toThrow('PNG')
    } finally {
      await data.cleanup()
    }
  }
)
