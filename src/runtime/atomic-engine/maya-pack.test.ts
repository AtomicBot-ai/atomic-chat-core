import { readFile, writeFile, readdir } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { gguf } from '../../../test/fixtures/atomic-engine/maya.js'
import { prepareMayaPack } from './maya-pack.js'

it.skipIf(process.platform === 'win32')(
  'publishes only a valid pack, reuses it and invalidates on change',
  async () => {
    const data = await makeTmpDataFolder()
    try {
      const root = join(data.root, 'cache'),
        exe = join(data.root, 'worker'),
        file = join(data.root, 'local model.gguf')
      const inputs = { weights: [file], engram: [] }
      const prepare = (signal = new AbortController().signal) =>
        prepareMayaPack(inputs, root, exe, 'v1', 'linux', process.env, signal)
      await writeFile(file, gguf)
      await writeFile(exe, '#!/bin/sh\nexit 1\n', { mode: 0o755 })
      await expect(prepare()).rejects.toThrow()
      expect(await readdir(root)).toEqual([])
      await writeFile(
        exe,
        '#!/bin/sh\ntest "$3" = --pack-info && test -s ds4.txt && test -s tensors.txt && test -s engram.bin\n'
      )
      const dir = await prepare()
      expect(await readFile(join(dir, 'tensors.txt'), 'utf8')).toContain('file 0 ' + file)
      expect(await prepare()).toBe(dir)
      await writeFile(file, Buffer.concat([gguf, Buffer.alloc(32)]))
      expect(await prepare()).not.toBe(dir)
      await expect(prepare(AbortSignal.abort())).rejects.toThrow()
    } finally {
      await data.cleanup()
    }
  }
)
