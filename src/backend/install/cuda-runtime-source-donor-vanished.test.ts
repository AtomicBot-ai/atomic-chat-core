import { mkdir, readdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cudaRuntimeZip } from '../../../test/helpers/backend-install-e2e.js'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import type { TmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import type { DownloadItem } from '../../downloads/index.js'
import { deliverWindowsCudaRuntime } from './cuda-runtime-source.js'

let data: TmpDataFolder
beforeEach(async () => {
  data = await makeTmpDataFolder('atomic-core-cuda-donor-')
})
afterEach(() => data.cleanup())

const runtime = ['cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll']

const packDir = (version: string, backend: string) =>
  join(data.layout.provider('llamacpp-upstream').backendsDir, version, backend)

describe('deliverWindowsCudaRuntime with a donor that lost a DLL', () => {
  it('falls back to the next source when a listed donor DLL has vanished before the copy', async () => {
    // The donor directory exists and its listing names the whole runtime, but the files are gone by
    // the time the copy runs: on Windows an antivirus quarantine or a concurrent backend update does
    // exactly this. The install must treat that donor as unusable and use the next source.
    const donor = join(packDir('b11000', 'win-cuda-12.4-x64'), 'build', 'bin')
    await mkdir(donor, { recursive: true })
    const listDir = (dir: string) =>
      dir === donor ? Promise.resolve([...runtime]) : readdir(dir).catch(() => [] as string[])

    const items: DownloadItem[] = []
    const download = vi.fn(async (_task: string, batch: DownloadItem[]) => {
      for (const item of batch) {
        if (!item.url.endsWith('cudart-llama-bin-win-cuda-12.4-x64.zip')) throw new Error('offline')
        items.push(item)
        await writeFile(item.save_path, cudaRuntimeZip(12, ''))
      }
    })

    const target = {
      provider: 'llamacpp-upstream' as const,
      version: 'b12019',
      backend: 'win-cuda-12.4-x64',
      packDir: packDir('b12019', 'win-cuda-12.4-x64'),
    }
    const source = await deliverWindowsCudaRuntime(target, {
      layout: data.layout,
      downloader: { download },
      taskId: 'donor-vanished',
      env: {},
      listDir,
    })

    expect(source).toBe('pinned-companion')
    expect((await readdir(join(target.packDir, 'build', 'bin'))).sort()).toEqual([...runtime].sort())
  })
})
