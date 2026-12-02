import type * as Fs from 'node:fs/promises'
import { mkdir, readFile, rename, stat, writeFile } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { storedZip } from '../../../test/helpers/backend-install-e2e.js'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import type { TmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { BackendService } from './service.js'

vi.mock(import('node:fs/promises'), async (original) => {
  const fs = await original()
  return { ...fs, rename: vi.fn(fs.rename) }
})

const VERSION = 'b12019'
const BACKEND = 'win-cpu-x64'
const PROVIDER = 'llamacpp-upstream'
const OLD = 'the previous working backend'
let data: TmpDataFolder
beforeEach(async () => {
  data = await makeTmpDataFolder('atomic-backend-replace-')
})
afterEach(async () => {
  const actual = await vi.importActual<typeof Fs>('node:fs/promises')
  vi.mocked(rename).mockImplementation(actual.rename)
  await data.cleanup()
})

async function installedPack(inUse: () => Promise<string[]> = async () => []) {
  const binary = await data.writeBackend(PROVIDER, VERSION, BACKEND, OLD)
  const versionDir = join(data.layout.provider(PROVIDER).backendsDir, VERSION)
  const target = join(versionDir, BACKEND)
  const previous = join(versionDir, '.previous', BACKEND)
  const previousBinary = join(previous, 'build', 'bin', basename(binary))
  const download = vi.fn(async (_id: string, items: Array<{ save_path: string }>) => {
    await writeFile(items[0]!.save_path, storedZip('llama-server.exe', Buffer.from('new backend')))
  })
  const service = new BackendService({
    layout: data.layout,
    provider: PROVIDER,
    platform: 'win32',
    downloader: { download } as never,
    readManifest: async () => null,
    verifyWindowsBackend: async () => {},
    now: () => 1,
    moveRetry: { delaysMs: [] },
    host: { inUse, exclusive: (fn) => fn() },
  })
  return { binary, target, previous, previousBinary, download, service }
}

async function blockSwap(target: string, previous: string, blockRestore = false) {
  const actual = await vi.importActual<typeof Fs>('node:fs/promises')
  vi.mocked(rename).mockImplementation(async (from, to) => {
    if (to === target && (from === `${target}.incoming-1` || (from === previous && blockRestore))) {
      throw Object.assign(new Error('EPERM: directory is held'), { code: 'EPERM' })
    }
    await actual.rename(from, to)
  })
  return () => vi.mocked(rename).mockImplementation(actual.rename)
}

describe('replacing a previously installed pack', () => {
  it('puts back the old executable when the staged replacement cannot be moved', async () => {
    const { binary, target, previous, service } = await installedPack()
    const unblock = await blockSwap(target, previous)

    await expect(service.install(VERSION, BACKEND, { taskId: 'replace', force: true })).rejects.toThrow(
      /disk_file_locked/
    )
    expect(await readFile(binary, 'utf8')).toBe(OLD)
    await expect(stat(previous)).rejects.toMatchObject({ code: 'ENOENT' })

    unblock()
    await expect(service.install(VERSION, BACKEND, { taskId: 'retry', force: true })).resolves.toMatchObject({
      installed: true,
    })
    expect(await readFile(join(target, 'build', 'bin', 'llama-server.exe'), 'utf8')).toBe('new backend')
    await expect(stat(previous)).rejects.toMatchObject({ code: 'ENOENT' })
  })

  it('recovers the hidden previous pack on retry after Windows also held the rollback', async () => {
    const { binary, target, previous, previousBinary, download, service } = await installedPack()
    const unblock = await blockSwap(target, previous, true)

    await expect(service.install(VERSION, BACKEND, { taskId: 'replace', force: true })).rejects.toThrow(
      /disk_file_locked/
    )
    expect(await readFile(previousBinary, 'utf8')).toBe(OLD)
    expect(await service.listInstalled()).toEqual([])

    unblock()
    await expect(service.install(VERSION, BACKEND, { taskId: 'recover' })).resolves.toMatchObject({
      installed: false,
    })
    expect(await readFile(binary, 'utf8')).toBe(OLD)
    expect(download).toHaveBeenCalledTimes(1)
  })

  it('keeps the existing pack if a model starts using it during the download', async () => {
    const inUse = vi.fn<() => Promise<string[]>>()
    const { binary, target, previous, service } = await installedPack(inUse)
    inUse.mockResolvedValueOnce([]).mockResolvedValue([target])

    await expect(service.install(VERSION, BACKEND, { taskId: 'replace', force: true })).rejects.toMatchObject(
      {
        code: 'BACKEND_IN_USE',
      }
    )
    expect(await readFile(binary, 'utf8')).toBe(OLD)
    await expect(stat(previous)).rejects.toMatchObject({ code: 'ENOENT' })
  })

  it('removes a preserved pack when the user explicitly uninstalls it', async () => {
    const { target, previous, service } = await installedPack()
    await mkdir(dirname(previous), { recursive: true })
    await rename(target, previous)

    await expect(service.remove(VERSION, BACKEND)).resolves.toBe(true)
    await expect(stat(previous)).rejects.toMatchObject({ code: 'ENOENT' })
  })
})
