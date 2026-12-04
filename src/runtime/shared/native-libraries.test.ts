import { mkdir, realpath, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { nativeLibraryDirs, nativeLibraryEnv } from './native-libraries.js'

it('resolves only existing in-bundle library directories, also for the native probe', async () => {
  const data = await makeTmpDataFolder()
  try {
    const root = await realpath(data.root)
    const exe = join(root, 'engine')
    expect(await nativeLibraryDirs(exe)).toEqual([root])
    await mkdir(join(root, 'cuda'))
    await writeFile(
      join(root, 'BUILD.json'),
      JSON.stringify({ lib_dirs: ['cuda', 'missing', '../outside', 'cuda', false] })
    )
    expect(await nativeLibraryDirs(exe)).toEqual([root, join(root, 'cuda')])
    expect(await nativeLibraryEnv(exe, 'win32', { Path: 'system' })).toEqual({
      Path: [root, join(root, 'cuda'), 'system'].join(';'),
    })
    expect(await nativeLibraryEnv(exe, 'linux', { LD_LIBRARY_PATH: 'host' })).toEqual({
      LD_LIBRARY_PATH: [root, join(root, 'cuda'), 'host'].join(':'),
    })
  } finally {
    await data.cleanup()
  }
})
