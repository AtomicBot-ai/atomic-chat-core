/**
 * One build onto disk, the same way for both engines (design D3): check the room, download every
 * archive under the caller's task id with `sha256` and `size` checked, unpack into
 * `<target>.incoming-<now>` beside the target, make it runnable and probe it, mark it and write its
 * record, and only then take the target with one rename. A half-unpacked or unverified tree never
 * looks installed: on any failure, a cancel included, the staging directory goes and the builds
 * already installed are untouched.
 *
 * The desktop used to unpack straight into the target, so a failed install left an unmarked tree
 * nobody removed.
 */

import { chmod, mkdir, rename, rm, stat } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { AtomicCoreError } from '../contracts/index.js'
import type { ProxyConfig } from '../contracts/index.js'
import { DOWNLOAD_CANCELLED, extractArchive, formatBytes, retryTransientFs } from '../downloads/index.js'
import type { Downloader } from '../downloads/index.js'
import { HASH_MISMATCH_MESSAGE, VALIDATION_CANCELLED_MESSAGE } from '../downloads/index.js'

/**
 * Archives plus what they unpack to, generously: the CUDA build of sd.cpp unpacks to ~3×. Charged
 * only for a payload that is extracted; a `singleExecutable` build is renamed into place as is.
 */
export const DISK_SPACE_FACTOR = 3

export interface BuildArchive {
  url: string
  name: string
  sha256: string
  size: number
  singleExecutable?: boolean
  /** A verified companion installed as data, without extraction or executable permissions. */
  dataDirectory?: string
  /** Exact expanded payload when the manifest supplies it. */
  unpackedBytes?: number
  archiveRoot?: string
}

export interface StagedInstall {
  dataFolder: string
  platform?: NodeJS.Platform
  /** `<root>/<tag>/<backend_id>`. */
  target: string
  /** The build first, companions after; all unpack into the same directory. */
  archives: BuildArchive[]
  signal?: AbortSignal
  regularFilesOnly?: boolean | 'sibling-symlinks'
  /** Materialize a build from its verified downloads in the isolated staging tree. */
  unpack?: (staging: string, downloads: string[]) => Promise<void>
  /** Hold the runtime load lock across the rename and activation. */
  commit?: (swap: () => Promise<boolean>) => Promise<boolean>
  activate?: (replaced: boolean) => Promise<void>
  taskId: string
  proxy?: ProxyConfig | null
  downloader: Pick<Downloader, 'download'>
  /** Free bytes on the volume holding `path`; `undefined` when the platform cannot say. */
  availableSpace: (path: string) => Promise<number | undefined>
  now: () => number
  /** Permissions and the probe; throws `ENGINE_INSTALL_FAILED`. */
  verify: (staging: string) => Promise<void>
  /** The ownership marker and `install.json`. */
  record: (staging: string) => Promise<void>
}

/** `replaced` — the target existed (a forced reinstall) and was swapped for the new tree. */
export async function installStaged(plan: StagedInstall): Promise<{ replaced: boolean }> {
  // Peak use per payload: an archive is written beside the staging tree and then extracted into
  // it; a `singleExecutable` build is only renamed from there, so it never exceeds its own size.
  const needed = plan.archives.reduce(
    (sum, archive) =>
      sum +
      (archive.singleExecutable
        ? archive.size
        : archive.unpackedBytes === undefined
          ? archive.size * DISK_SPACE_FACTOR
          : archive.size + archive.unpackedBytes),
    0
  )
  const free = await plan.availableSpace(plan.dataFolder).catch(() => undefined)
  if (free !== undefined && free < needed)
    throw new AtomicCoreError(
      'BACKEND_INSUFFICIENT_DISK_SPACE',
      `Not enough free disk space to install the engine: ${formatBytes(needed)} needed, ${formatBytes(free)} free.`
    )

  const stamp = plan.now()
  const staging = `${plan.target}.incoming-${stamp}`
  const downloads = `${staging}.download`
  const cleanup = async () => {
    await rm(staging, { recursive: true, force: true }).catch(() => {})
    await rm(downloads, { recursive: true, force: true }).catch(() => {})
  }
  await cleanup()
  try {
    await mkdir(staging, { recursive: true })
    await mkdir(downloads, { recursive: true })
    const items = plan.archives.map((archive) => ({
      url: archive.url,
      save_path: join(downloads, archive.name),
      sha256: archive.sha256,
      size: archive.size,
      // What the downloader names its `model:validation-started` after; without it, the staging folder.
      model_id: plan.taskId,
      ...(plan.proxy ? { proxy: plan.proxy } : {}),
    }))
    plan.signal?.throwIfAborted()
    await plan.downloader.download(plan.taskId, items).catch((error: unknown) => {
      throw downloadError(error)
    })
    if (plan.unpack)
      await plan.unpack(
        staging,
        items.map((item) => item.save_path)
      )
    else {
      const directories = new Set<string>()
      for (const [i, item] of items.entries()) {
        const asset = plan.archives[i]!
        if (asset.dataDirectory) {
          const dir = join(staging, asset.dataDirectory)
          // Only write into a fresh directory, never into a link from an archive.
          if (!directories.has(dir)) {
            await mkdir(dir)
            directories.add(dir)
          }
          await rename(item.save_path, join(dir, asset.name))
          continue
        }
        if (asset.singleExecutable) {
          const exe = join(staging, asset.name)
          await rename(item.save_path, exe)
          await chmod(exe, 0o755)
          continue
        }
        const extraction =
          asset.archiveRoot && asset.unpackedBytes !== undefined
            ? { root: asset.archiveRoot, unpackedBytes: asset.unpackedBytes }
            : plan.regularFilesOnly
        await extractArchive(item.save_path, staging, extraction).catch((error: unknown) => {
          throw new AtomicCoreError(
            'ENGINE_INSTALL_FAILED',
            'Could not unpack the engine archive.',
            String(error),
            { cause: error }
          )
        })
      }
    }
    await rm(downloads, { recursive: true, force: true })
    plan.signal?.throwIfAborted()
    await plan.verify(staging)
    await plan.record(staging)

    const swap = () => swapInto(staging, `${plan.target}.retired-${stamp}`, plan)
    return { replaced: await (plan.commit ? plan.commit(swap) : swap()) }
  } catch (error) {
    await cleanup()
    plan.signal?.throwIfAborted()
    throw error instanceof AtomicCoreError
      ? error
      : new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Could not install the engine build.', String(error), {
          cause: error,
        })
  }
}

/**
 * Put `staging` at `target`; a tree already there (a forced reinstall) goes to `retired` first and
 * is deleted after activation or moved back when the new one cannot take its place. `true` when
 * a tree was replaced.
 */
async function swapInto(
  staging: string,
  retired: string,
  { target, platform, activate }: StagedInstall
): Promise<boolean> {
  const retry = platform ? { platform } : undefined
  const move = (from: string, to: string) => retryTransientFs(() => rename(from, to), retry)
  await mkdir(dirname(target), { recursive: true })
  const existed = await stat(target).then(
    () => true,
    () => false
  )
  // Not caught: a tree that is there but cannot be moved aside fails the install as it is.
  if (existed) await move(target, retired)
  try {
    await move(staging, target)
  } catch (error) {
    if (existed) await move(retired, target).catch(() => {})
    throw error
  }
  try {
    await activate?.(existed)
  } catch (error) {
    await move(target, staging)
    if (existed) await move(retired, target)
    throw error
  }
  // A session may still hold files of the old tree open (Windows refuses the delete); the next
  // install or start picks the leftovers up.
  if (existed) await rm(retired, { recursive: true, force: true }).catch(() => {})
  return existed
}

/** The downloader speaks in message strings; the install surface speaks in codes (design D9). */
function downloadError(error: unknown): AtomicCoreError {
  if (error instanceof AtomicCoreError) return error
  const message = error instanceof Error ? error.message : String(error)
  if (message === DOWNLOAD_CANCELLED || message === VALIDATION_CANCELLED_MESSAGE)
    return new AtomicCoreError('CANCELLED', 'The engine install was cancelled.', undefined, {
      cause: error,
    })
  if (message === HASH_MISMATCH_MESSAGE || message.startsWith('Size verification failed'))
    return new AtomicCoreError(
      'ENGINE_INSTALL_FAILED',
      'The downloaded engine archive does not match the manifest.',
      message,
      { cause: error }
    )
  return new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Could not download the engine.', message, {
    cause: error,
  })
}
