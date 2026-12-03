import type * as Fs from 'node:fs/promises'
import { mkdir, readdir, rm } from 'node:fs/promises'
import { join } from 'node:path'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { makeTmpDataFolder, type TmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { Downloader } from '../../downloads/index.js'
import { BackendService } from './service.js'

vi.mock('node:fs/promises', async (original) => {
  const fs = await original<typeof Fs>()
  return { ...fs, mkdir: vi.fn(fs.mkdir), rm: vi.fn(fs.rm) }
})

const VERSION = 'b12019'
const BACKEND = 'win-cpu-x64'
let data: TmpDataFolder
beforeEach(async () => {
  data = await makeTmpDataFolder('atomic-backend-staging-fault-')
})
afterEach(async () => {
  vi.mocked(mkdir).mockReset()
  vi.mocked(rm).mockReset()
  await data.cleanup()
})

function install() {
  const downloader = new Downloader({ dataFolder: data.root, platform: 'win32', fetch, emit: () => {} })
  const download = vi.spyOn(downloader, 'download').mockResolvedValue(undefined)
  const onFailure = vi.fn()
  const sleep = vi.fn(async () => {})
  const provider = 'llamacpp-upstream'
  const target = join(data.layout.provider(provider).backendsDir, VERSION, BACKEND)
  const service = new BackendService({
    layout: data.layout,
    provider,
    platform: 'win32',
    now: () => 1,
    readManifest: async () => null,
    downloader,
    onFailure,
    moveRetry: { delaysMs: [1], sleep },
  })
  return { download, onFailure, sleep, target, service }
}

it('reports a staging mkdir access denial as disk permission before downloading', async () => {
  const { download, onFailure, target, service } = install()
  const err = Object.assign(new Error('Permission denied'), { code: 'EACCES' })
  vi.mocked(mkdir).mockRejectedValue(err)

  await expect(service.install(VERSION, BACKEND, { taskId: 'staging' })).rejects.toMatchObject({
    message: expect.stringContaining('[disk_permission]'),
    cause: err,
    diagnostic: { component: 'backend', operation: 'install', stage: 'prepare', reason: 'disk_permission' },
  })
  expect(download).not.toHaveBeenCalled()
  expect(onFailure).toHaveBeenCalledOnce()
  expect(vi.mocked(rm).mock.calls.filter(([path]) => path === `${target}.incoming-1`)).toHaveLength(2)
})

it('retries removal of stale staging and reports a later full disk with its cause', async () => {
  const { download, onFailure, sleep, target, service } = install()
  const err = Object.assign(new Error('No space left on device'), { code: 'ENOSPC' })
  vi.mocked(rm).mockRejectedValueOnce(Object.assign(new Error('Staging is held'), { code: 'EPERM' }))
  vi.mocked(mkdir).mockRejectedValueOnce(err)

  await expect(service.install(VERSION, BACKEND, { taskId: 'staging' })).rejects.toMatchObject({
    message: expect.stringContaining('[disk_full]'),
    cause: err,
  })
  expect(sleep).toHaveBeenCalledExactlyOnceWith(1)
  expect(onFailure).toHaveBeenCalledOnce()
  expect(download).not.toHaveBeenCalled()
  await expect(readdir(target)).rejects.toMatchObject({ code: 'ENOENT' })
})

it('reports a persistent staging lock after one retry ladder', async () => {
  const { download, onFailure, sleep, target, service } = install()
  const err = Object.assign(new Error('Staging is held'), { code: 'EPERM' })
  vi.mocked(rm).mockRejectedValue(err)

  await expect(service.install(VERSION, BACKEND, { taskId: 'staging' })).rejects.toMatchObject({
    message: expect.stringContaining('[disk_file_locked]'),
    cause: err,
  })
  expect(sleep).toHaveBeenCalledExactlyOnceWith(1)
  expect(onFailure).toHaveBeenCalledOnce()
  expect(download).not.toHaveBeenCalled()
  expect(vi.mocked(rm).mock.calls.filter(([path]) => path === `${target}.incoming-1`)).toHaveLength(2)
})
