import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { afterEach, beforeEach, expect, it } from 'vitest'
import { makeTmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import type { TmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import type { DownloadItem } from '../downloads/index.js'
import { installStaged } from './install.js'
import type { StagedInstall } from './install.js'

/**
 * The Atomic Engine build is one native executable, not an archive: the downloader writes it beside
 * the staging tree and the install renames it in. Its only footprint on disk is its own size, plus
 * the previous build that a forced reinstall parks beside it, which already occupies that space.
 * The disk preflight must ask for that, not for a multiple of it.
 */

const SIZE = 100
let data: TmpDataFolder

beforeEach(async () => {
  data = await makeTmpDataFolder('atomic-single-executable-preflight-')
})
afterEach(() => data.cleanup())

function plan(available: number): StagedInstall {
  return {
    dataFolder: data.root,
    target: join(data.root, 'atomic-engine', 'backends', 'atomic-v0.1.0-r1', 'windows-x86_64-cuda13'),
    archives: [
      {
        url: 'https://example.test/atomic-v0.1.0-r1/strata-poly.exe',
        name: 'strata-poly.exe',
        sha256: 'a'.repeat(64),
        size: SIZE,
        singleExecutable: true,
      },
    ],
    taskId: 'atomic-install',
    downloader: {
      download: async (_taskId: string, items: DownloadItem[]) => {
        for (const item of items) {
          await mkdir(join(item.save_path, '..'), { recursive: true })
          await writeFile(item.save_path, Buffer.alloc(SIZE, 7))
        }
      },
    },
    availableSpace: async () => available,
    now: () => 42,
    verify: async () => {},
    record: async (staging) => writeFile(join(staging, '.atomic-owned'), 'atomic-chat\n'),
  }
}

it('installs a single-executable build that only needs its own size free', async () => {
  const install = plan(SIZE)
  expect(await installStaged(install)).toEqual({ replaced: false })
  expect((await readFile(join(install.target, 'strata-poly.exe'))).length).toBe(SIZE)
  expect(await readdir(install.target)).toEqual(['.atomic-owned', 'strata-poly.exe'])
})
