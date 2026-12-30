import type {
  CoreEvents,
  DiskErrorTag,
  DownloadProgress,
  DownloadStage,
  FailureDiagnostic,
  FailureObserver,
} from '../contracts/index.js'
/**
 * Resumable multi-file downloader. Port of `_download_files_internal` / `download_single_file` in
 * `src-tauri/src/core/downloads/helpers.rs` and the task registry in `commands.rs`.
 *
 * Behaviour that is a contract with the app (PLAN.md §8.2 "Downloads"):
 * - `save_path` is relative to `<data>` and must stay inside it (symlinked prefixes compared resolved)
 * - `.tmp` + `.url` sidecars; resume only when `resume` is set, the `.tmp` exists and `.url` matches
 * - `Range: bytes=N-` → 206 + validated `Content-Range`; 200/416 → restart from 0; 408/429/5xx retry
 * - 5 retries per stall, counter reset after every 1 MiB of fresh progress
 * - combined progress `{transferred,total}` after resume, every 10 MiB per file, per file end, task end
 * - verification (size, sha256) after all files; on failure the file and its directory (non-recursive)
 *   are removed and the task fails. Optional draft files stay for safe quarantine on the next load.
 *   Cancellation keeps every partial and finished file.
 * - preflight: Windows path limit, free space with 512 MiB headroom (skipped when unknown)
 * - every fs error is rendered `Error: [disk_*] …`
 *
 * I/O is injected (`fetch`, fs, free-space probe, sleep) so the whole flow is testable against a
 * scripted HTTP server without touching the network or the real data folder.
 */

import { createWriteStream } from 'node:fs'
import {
  link,
  lstat,
  mkdir,
  readFile,
  realpath,
  rename,
  rm,
  rmdir,
  stat,
  statfs,
  unlink,
  writeFile,
} from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve } from 'node:path'
import { AtomicCoreError } from '../contracts/index.js'
import {
  checkFreeSpace,
  checkPathWithinLimit,
  classifyIoError,
  diskErrToString,
  diskWriteErrToString,
  remainingBytes,
} from './disk.js'
import type { ProxyConfig } from './protocol.js'
import {
  classifyDownloadStatus,
  classifyResumeStatus,
  DownloadRequestError,
  downloadStage,
  expectedDownloadSize,
  HEAD_TIMEOUT_MS,
  MAX_STREAM_RETRIES,
  PROGRESS_EMIT_INTERVAL_BYTES,
  RETRY_RESET_PROGRESS_BYTES,
  retryDelayMs,
  shouldBypassProxy,
  sidecarPath,
  validateContentRange,
  validateProxyConfig,
} from './protocol.js'
import { policyFetchFor } from './proxy-fetch.js'
import { verifyDownloadedFile } from './verify.js'
import type { VerifyDeps } from './verify.js'

export interface DownloadItem {
  url: string
  /** Relative to `<data>`. */
  save_path: string
  sha256?: string | null
  size?: number | null
  model_id?: string | null
  proxy?: ProxyConfig | null
}

export interface DownloadOptions {
  headers?: Record<string, string>
  resume?: boolean
  /** Optional pinned files on the load path. No backoff, reconnect or replacement of an existing file. */
  opportunistic?: { connectTimeoutMs: number; idleTimeoutMs: number }
}

// Bound only a network wait. Neither disk writes nor validation consume a transfer deadline.
async function networkWait<T>(work: Promise<T>, ms: number, cancel: () => void): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      reject(new Error('Download network wait timed out.'))
      cancel()
    }, ms)
  })
  try {
    return await Promise.race([work, timeout])
  } finally {
    clearTimeout(timer)
  }
}

export const DOWNLOAD_CANCELLED = 'Download cancelled'

/**
 * A download the caller stopped. The message stays the sentinel every caller already compares
 * (`error.message === DOWNLOAD_CANCELLED`), while the public `CANCELLED` code lets the observing
 * boundaries classify the stop as the expected refusal it is: `isCancellation` reads the code, so a
 * cancelled download is neither an unknown control-route failure nor an `error` report.
 */
function cancelled(): AtomicCoreError {
  return new AtomicCoreError('CANCELLED', DOWNLOAD_CANCELLED)
}

export interface DownloaderDeps {
  onFailure?: FailureObserver

  dataFolder: string
  platform: NodeJS.Platform
  fetch: typeof fetch
  /** Build the fetch used for one item; the seam for a per-item proxy (PLAN.md risk 13). */
  fetchFor?: (item: DownloadItem, base: typeof fetch) => typeof fetch
  /** Free bytes on the volume holding `path`, or `undefined` when unknown. */
  availableSpace?: (path: string) => Promise<number | undefined>
  sleep?: (ms: number, signal: AbortSignal) => Promise<void>
  retryBaseMs?: number
  verify?: VerifyDeps
  emit: DownloaderEmit
  log?: (level: 'info' | 'warn', msg: string) => void
}

/** The events a download raises; narrow on purpose, so a caller cannot be handed anything else. */
export type DownloaderEventName = 'download:progress' | 'download:stage' | 'model:validation-started'
export type DownloaderEmit = <K extends DownloaderEventName>(name: K, payload: CoreEvents[K]) => void

/** Tell whoever is watching what a retry ladder is waiting on; see `downloadStage`. */
type StageReport = (kind: DownloadStage['kind'], attempt: number) => void

interface Task {
  controller: AbortController
  done: Promise<void>
  /** The last combined progress this task reported, for `snapshot()`. */
  progress?: DownloadProgress
}

interface OpenWriteStream {
  /**
   * `offset` is where the chunk starts in the file: a write that fails across the 4 GiB - 1 boundary
   * a FAT32 volume cannot pass is tagged `disk_fs_limit` instead of a generic disk error.
   */
  write(chunk: Uint8Array, offset?: number): Promise<void>
  close(): Promise<void>
}

/**
 * Open a `.tmp` write stream with an error listener attached before `open` settles on the threadpool,
 * and resolve `close()` only once the underlying file descriptor has closed.
 */
async function openWriteStream(
  path: string,
  flags: 'a' | 'w' | 'wx',
  disk: (e: unknown) => Error
): Promise<OpenWriteStream> {
  const writer = createWriteStream(path, { flags })
  let streamError: unknown
  writer.on('error', (err) => {
    streamError ??= err
  })
  await new Promise<void>((ok, fail) => {
    const onOpen = () => {
      writer.off('error', onError)
      ok()
    }
    const onError = (err: Error) => {
      writer.off('open', onOpen)
      fail(disk(err))
    }
    writer.once('open', onOpen)
    writer.once('error', onError)
  })
  let closing: Promise<void> | undefined
  const close = (): Promise<void> => {
    if (closing) return closing
    closing = new Promise<void>((ok, fail) => {
      const finish = () => (streamError ? fail(disk(streamError)) : ok())
      if (writer.closed) return finish()
      writer.once('close', finish)
      if (!writer.destroyed) {
        writer.end((err?: Error | null) => {
          if (err) streamError ??= err
        })
      }
    })
    return closing
  }
  const write = (chunk: Uint8Array, offset?: number): Promise<void> =>
    new Promise<void>((ok, fail) => {
      if (streamError) return fail(disk(streamError))
      writer.write(chunk, (err) => {
        if (err) {
          streamError ??= err
          fail(
            offset === undefined
              ? disk(err)
              : new Error(diskWriteErrToString(err, offset, chunk.byteLength), { cause: err })
          )
        } else ok()
      })
    })
  return { write, close }
}

export async function defaultAvailableSpace(path: string): Promise<number | undefined> {
  let probe = path
  for (;;) {
    try {
      const s = await statfs(probe)
      return Number(s.bavail) * Number(s.bsize)
    } catch {
      const parent = dirname(probe)
      if (parent === probe) return undefined
      probe = parent
    }
  }
}

export function defaultSleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((res, rej) => {
    if (signal.aborted) return rej(cancelled())
    const t = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      res()
    }, ms)
    const onAbort = () => {
      clearTimeout(t)
      rej(cancelled())
    }
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

/** Resolve the longest existing prefix through symlinks, then re-append the rest (Rust `canonicalize_existing_prefix`). */
export async function canonicalizeExistingPrefix(path: string): Promise<string> {
  const abs = resolve(path)
  let head = abs
  const tail: string[] = []
  for (;;) {
    try {
      const real = await realpath(head)
      return tail.length ? join(real, ...tail.reverse()) : real
    } catch {
      const parent = dirname(head)
      if (parent === head) return abs
      tail.push(head.slice(parent.length).replace(/^[\\/]/, ''))
      head = parent
    }
  }
}

const isInside = (child: string, parent: string) => {
  const rel = relative(parent, child)
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
}

// Keep the historical Error and message while allowing every observing boundary to classify it.
function preflightFailure(message: string, reason: NonNullable<FailureDiagnostic['reason']>): Error {
  return Object.defineProperty(new Error(message), 'diagnostic', {
    value: {
      component: 'downloads',
      operation: 'download',
      stage: 'validate',
      reason,
      category: reason === 'invalid_request' ? 'expected' : 'operational',
    } satisfies FailureDiagnostic,
  })
}

/**
 * An fs error on the transfer path. The tagged message is the app's contract; the same tag is also
 * the failure reason, so a download that loses its staging file reports `disk_device_lost` instead
 * of `unknown`. `classifyFailure` skips the chain for an unknown code unless a diagnostic says so.
 */
function diskFailure(error: unknown): Error {
  return withDiskDiagnostic(new Error(diskErrToString(error), { cause: error }), classifyIoError(error))
}

function withDiskDiagnostic(error: Error, reason: DiskErrorTag): Error {
  return Object.defineProperty(error, 'diagnostic', {
    value: {
      component: 'downloads',
      operation: 'download',
      reason,
      category: 'operational',
    } satisfies FailureDiagnostic,
  })
}

export class Downloader {
  private readonly tasks = new Map<string, Task>()
  private readonly deps: Required<
    Pick<DownloaderDeps, 'fetchFor' | 'availableSpace' | 'sleep' | 'retryBaseMs' | 'log'>
  > &
    DownloaderDeps

  constructor(deps: DownloaderDeps) {
    this.deps = {
      fetchFor: policyFetchFor,
      availableSpace: defaultAvailableSpace,
      sleep: defaultSleep,
      retryBaseMs: 1000,
      log: () => {},
      ...deps,
    }
  }

  /** Task ids currently running. */
  active(): string[] {
    return [...this.tasks].filter(([, task]) => !task.controller.signal.aborted).map(([taskId]) => taskId)
  }

  /**
   * Every running task's last combined progress (zeros before its first report): what a client that
   * reconnects mid-transfer reads from the control snapshot instead of waiting for the next event.
   */
  snapshot(): DownloadProgress[] {
    return this.active().map(
      (taskId) => this.tasks.get(taskId)?.progress ?? { taskId, transferred: 0, total: 0, percent: 0 }
    )
  }

  /** Cancel a running task. Keeps partials and finished files. */
  cancel(taskId: string): boolean {
    const task = this.tasks.get(taskId)
    if (!task || task.controller.signal.aborted) return false
    task.controller.abort()
    return true
  }

  /**
   * Download every item of `taskId`. A second call with the same id supersedes the first (which
   * observes a cancellation but leaves the files to the newcomer).
   */
  async download(taskId: string, items: DownloadItem[], options: DownloadOptions = {}): Promise<void> {
    const previous = this.tasks.get(taskId)
    const controller = new AbortController()
    // An aborted attempt can still have filesystem work in flight. Hand off the shared files only
    // once it has closed its writer and settled any publish or validation cleanup.
    const drained = previous?.done.catch(() => {}) ?? Promise.resolve()
    const done = drained.then(() => this.run(taskId, items, options, controller.signal))
    const task: Task = { controller, done }
    this.tasks.set(taskId, task)
    previous?.controller.abort()
    try {
      await done
    } catch (error) {
      if (!task.controller.signal.aborted)
        this.deps.onFailure?.(error, { component: 'downloads', operation: 'download' })
      throw error
    } finally {
      if (this.tasks.get(taskId) === task) this.tasks.delete(taskId)
    }
  }

  private async run(taskId: string, items: DownloadItem[], options: DownloadOptions, signal: AbortSignal) {
    if (signal.aborted) throw cancelled()
    const { dataFolder, platform, log } = this.deps
    const resume = options.resume ?? false
    const headers = options.headers ?? {}
    // Built before the preflight on purpose: that loop is where a download against an unreachable
    // host spends its first silent minute.
    const reportStage: StageReport = (kind, attempt) =>
      this.deps.emit('download:stage', { taskId, stage: downloadStage(kind, attempt) })
    for (const item of items) {
      if (options.opportunistic && !(item.size && item.size > 0 && item.sha256))
        throw preflightFailure('An optional download requires a size and SHA-256.', 'invalid_request')
      if (item.proxy) {
        const problem = validateProxyConfig(item.proxy)
        if (problem) throw preflightFailure(`Error: ${problem}`, 'invalid_request')
      }
    }

    // Preflight sizes (catalog size or HEAD; HEAD failures degrade to unknown).
    const sizes = new Map<string, number>()
    for (const item of items)
      sizes.set(item.url, await this.preflightSize(item, headers, signal, reportStage))
    const totalSize = [...sizes.values()].reduce((a, b) => a + b, 0)

    // Preflight paths: containment, Windows limit, free space.
    const resolvedRoot = await canonicalizeExistingPrefix(dataFolder)
    const partialSizes: number[] = []
    const savePaths: string[] = []
    for (const item of items) {
      const savePath = resolve(dataFolder, item.save_path)
      const limit = checkPathWithinLimit(savePath, platform)
      if (limit) throw preflightFailure(limit, 'disk_path_too_long')
      if (!isInside(await canonicalizeExistingPrefix(savePath), resolvedRoot)) {
        throw preflightFailure(
          `Path ${savePath} is outside of Jan data folder ${dataFolder}`,
          'invalid_request'
        )
      }
      savePaths.push(savePath)
      if (resume) {
        try {
          partialSizes.push((await stat(sidecarPath(savePath, 'tmp'))).size)
        } catch {
          // no partial yet
        }
      }
    }
    const space = checkFreeSpace(
      await this.deps.availableSpace(dataFolder),
      remainingBytes(totalSize, partialSizes)
    )
    if (space) throw preflightFailure(space, 'disk_full')

    const progress = new Map<string, number>()
    const emitProgress = () => {
      const transferred = [...progress.values()].reduce((a, b) => a + b, 0)
      const percent = totalSize > 0 ? Math.min(100, (transferred / totalSize) * 100) : 0
      const current = { taskId, transferred, total: totalSize, percent }
      const task = this.tasks.get(taskId)
      if (task !== undefined && task.controller.signal === signal) task.progress = current
      this.deps.emit('download:progress', current)
    }

    const batch = new AbortController()
    const batchSignal = AbortSignal.any([signal, batch.signal])
    let firstError: unknown
    let failed = false
    const settled = await Promise.allSettled(
      items.map((item, i) =>
        this.downloadOne(item, savePaths[i] as string, `${taskId}-${i}`, sizes.get(item.url) ?? 0, {
          headers,
          resume,
          opportunistic: options.opportunistic,
          signal: batchSignal,
          progress,
          emitProgress,
          reportStage,
        }).catch((error: unknown) => {
          if (!failed) {
            failed = true
            firstError = error
            batch.abort()
          }
          throw error
        })
      )
    )
    if (failed) throw firstError
    if (signal.aborted) throw cancelled()
    const results = settled.map((outcome) => (outcome as PromiseFulfilledResult<string>).value)

    if (items.some((it) => it.sha256 != null || it.size != null)) {
      const modelId =
        items.find((it) => it.model_id != null)?.model_id ??
        (items[0] ? (dirname(items[0].save_path).split(/[\\/]/).pop() ?? 'unknown') : 'unknown')
      this.deps.emit('model:validation-started', { modelId })
      log('info', `Starting validation for model: ${modelId}`)
    }

    const verifications = await Promise.allSettled(
      items.map((item, i) => verifyDownloadedFile(item, results[i] as string, this.deps.verify, signal))
    )
    // Cancelling validation must keep the finished files, even if a verifier rejected on abort.
    if (signal.aborted) throw cancelled()
    for (let i = 0; i < verifications.length; i++) {
      const v = verifications[i]
      if (v && v.status === 'rejected') {
        // The published path may have been replaced while hashing. Only the draft owner
        // can recheck its identity and quarantine an invalid, unshared entry on reuse.
        if (options.opportunistic) throw v.reason
        const savePath = results[i] as string
        log('warn', `Validation failed (${(v.reason as Error).message}); removing ${savePath}`)
        await rm(savePath, { force: true }).catch(() => {})
        await rmdir(dirname(savePath)).catch(() => {})
        throw v.reason
      }
    }
    emitProgress()
  }

  private async preflightSize(
    item: DownloadItem,
    headers: Record<string, string>,
    signal: AbortSignal,
    reportStage: StageReport
  ) {
    if (signal.aborted) throw cancelled()
    if (item.size != null && item.size > 0) return item.size
    const fetchImpl = this.deps.fetchFor(item, this.deps.fetch)
    let retry = 0
    // Only when a HEAD is actually made: a size from the catalog means no connection yet.
    reportStage('connecting', 0)
    for (;;) {
      try {
        const res = await fetchImpl(item.url, {
          method: 'HEAD',
          headers,
          signal: AbortSignal.any([signal, AbortSignal.timeout(HEAD_TIMEOUT_MS)]),
        })
        if (!res.ok) {
          const err = classifyDownloadStatus(res.status, '')
          err.message = `Failed to get file size: HTTP status ${res.status}`
          throw err
        }
        return Number(res.headers.get('content-length') ?? '0') || 0
      } catch (e) {
        if (signal.aborted) throw cancelled()
        const retryable = !(e instanceof DownloadRequestError) || e.kind === 'retryable'
        if (retryable && retry < MAX_STREAM_RETRIES) {
          reportStage('retrying', retry + 1)
          await this.deps.sleep(retryDelayMs(retry, this.deps.retryBaseMs), signal)
          retry++
          continue
        }
        this.deps.log(
          'warn',
          `Preflight HEAD for '${item.url}' failed: ${(e as Error).message}. Continuing with unknown size`
        )
        return 0
      }
    }
  }

  private async request(
    fetchImpl: typeof fetch,
    item: DownloadItem,
    headers: Record<string, string>,
    startBytes: number,
    expectedSize: number,
    signal: AbortSignal
  ): Promise<Response> {
    let res: Response
    try {
      res = await fetchImpl(item.url, {
        headers: startBytes > 0 ? { ...headers, Range: `bytes=${startBytes}-` } : headers,
        signal,
      })
    } catch (e) {
      if (signal.aborted) throw cancelled()
      throw new DownloadRequestError('retryable', (e as Error).message, { cause: e })
    }
    if (startBytes > 0) {
      try {
        if (res.status === 206) {
          validateContentRange(res.headers.get('content-range'), startBytes, expectedSize)
          return res
        }
        const body =
          res.status === 200 || res.status === 416 || (res.status >= 500 && res.status < 600)
            ? ''
            : await res.text().catch(() => '')
        throw classifyResumeStatus(res.status, body)
      } catch (error) {
        // A rejected Range can still carry the entire file. Release its socket before retrying.
        if (!res.bodyUsed) await res.body?.cancel().catch(() => {})
        throw error
      }
    }
    if (!res.ok) throw classifyDownloadStatus(res.status, await res.text().catch(() => ''))
    return res
  }

  private async requestWithRetry(
    fetchImpl: typeof fetch,
    item: DownloadItem,
    headers: Record<string, string>,
    startBytes: number,
    expectedSize: number,
    signal: AbortSignal,
    reportStage: StageReport
  ): Promise<Response> {
    let retry = 0
    for (;;) {
      try {
        return await this.request(fetchImpl, item, headers, startBytes, expectedSize, signal)
      } catch (e) {
        if (e instanceof DownloadRequestError && e.kind === 'retryable' && retry < MAX_STREAM_RETRIES) {
          if (signal.aborted) throw cancelled()
          this.deps.log(
            'warn',
            `Download request for '${item.url}' failed: ${e.message}. Retry ${retry + 1}/${MAX_STREAM_RETRIES}`
          )
          reportStage('retrying', retry + 1)
          await this.deps.sleep(retryDelayMs(retry, this.deps.retryBaseMs), signal)
          retry++
          continue
        }
        throw e
      }
    }
  }

  private async downloadOne(
    item: DownloadItem,
    savePath: string,
    fileId: string,
    fileSize: number,
    ctx: {
      headers: Record<string, string>
      resume: boolean
      opportunistic: DownloadOptions['opportunistic']
      signal: AbortSignal
      progress: Map<string, number>
      emitProgress: () => void
      reportStage: StageReport
    }
  ): Promise<string> {
    const { signal, headers, progress, emitProgress, reportStage, opportunistic } = ctx
    const disk = diskFailure
    const fetchImpl = this.deps.fetchFor(item, this.deps.fetch)
    if (item.proxy && shouldBypassProxy(item.url, item.proxy.no_proxy ?? []))
      this.deps.log('info', `Bypassing proxy for URL ${item.url}`)

    await mkdir(dirname(savePath), { recursive: true }).catch((e) => {
      throw disk(e)
    })
    const tmpPath = sidecarPath(savePath, 'tmp')
    const urlPath = sidecarPath(savePath, 'url')

    let shouldResume =
      ctx.resume &&
      (await stat(tmpPath).then(
        () => true,
        () => false
      )) &&
      (await readFile(urlPath, 'utf8').then(
        (u) => u === item.url,
        () => false
      ))
    const partial = opportunistic && shouldResume ? await lstat(tmpPath, { bigint: true }) : undefined
    if (partial && (!partial.isFile() || partial.nlink !== 1n)) throw new Error('Unsafe download partial.')
    if (opportunistic) {
      // A previous request may have written the marker but received no body. Reuse a
      // matching marker even without a partial. Never truncate one on a retry.
      try {
        await writeFile(urlPath, item.url, { flag: 'wx' })
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw disk(error)
        const marker = await lstat(urlPath, { bigint: true })
        if (
          !marker.isFile() ||
          marker.nlink !== 1n ||
          marker.size !== BigInt(Buffer.byteLength(item.url)) ||
          (await readFile(urlPath, 'utf8')) !== item.url
        )
          throw new Error('Unsafe download marker.')
      }
    } else {
      await writeFile(urlPath, item.url).catch((e) => {
        throw disk(e)
      })
    }

    const expectedSize = expectedDownloadSize(item.size, fileSize)
    const request = (offset: number) => {
      if (!opportunistic)
        return this.requestWithRetry(fetchImpl, item, headers, offset, expectedSize, signal, reportStage)
      const connection = new AbortController()
      const combined = AbortSignal.any([signal, connection.signal])
      return networkWait(
        this.request(fetchImpl, item, headers, offset, expectedSize, combined),
        opportunistic.connectTimeoutMs,
        () => connection.abort()
      )
    }
    const publish = async () => {
      if (!opportunistic) return rename(tmpPath, savePath)
      // A file may have appeared since the caller inspected the cache. Never clobber it.
      await link(tmpPath, savePath)
      await unlink(tmpPath)
    }
    let res: Response
    let totalTransferred = 0

    if (shouldResume) {
      const downloaded = (
        await stat(tmpPath).catch((e) => {
          throw disk(e)
        })
      ).size
      if (expectedSize > 0 && downloaded === expectedSize) {
        progress.set(fileId, downloaded)
        await publish().catch((e) => {
          throw disk(e)
        })
        if (!opportunistic) await rm(urlPath, { force: true }).catch(() => {})
        this.deps.log('info', `Completed download was already present for '${item.url}'`)
        return savePath
      }
      if (expectedSize > 0 && downloaded > expectedSize) {
        this.deps.log(
          'warn',
          `Partial file for '${item.url}' is larger than expected (${downloaded} > ${expectedSize}); restarting`
        )
        shouldResume = false
        res = await request(0).catch(rethrowAsString)
      } else {
        try {
          res = await request(downloaded)
          totalTransferred = downloaded
          progress.set(fileId, downloaded)
          emitProgress()
        } catch (e) {
          if (e instanceof DownloadRequestError && e.kind === 'restart') {
            this.deps.log('warn', `Resume is unavailable for '${item.url}': ${e.message}`)
            shouldResume = false
            res = await request(0).catch(rethrowAsString)
          } else throw rethrowAsString(e)
        }
      }
    } else {
      res = await request(0).catch(rethrowAsString)
    }

    if (signal.aborted) {
      await res.body?.cancel().catch(() => {})
      throw cancelled()
    }
    // Optional downloads wait for headers before opening the partial. A new file may have
    // appeared or a previously checked resume file may have been replaced in the meantime.
    const openPartial = async () => {
      if (opportunistic && !partial) return openWriteStream(tmpPath, 'wx', disk)
      if (partial) {
        const current = await lstat(tmpPath, { bigint: true })
        if (
          !current.isFile() ||
          current.nlink !== 1n ||
          current.dev !== partial.dev ||
          current.ino !== partial.ino ||
          current.ctimeNs !== partial.ctimeNs
        )
          throw new Error('Download partial changed during the request.')
      }
      return openWriteStream(tmpPath, shouldResume ? 'a' : 'w', disk)
    }
    let writer = await openPartial().catch(async (e) => {
      await res.body?.cancel().catch(() => {})
      throw e
    })

    let body = res.body ?? new ReadableStream<Uint8Array>({ start: (c) => c.close() })
    let reader = body.getReader()
    let delta = 0
    let retryCount = 0
    let sinceReset = 0

    const stopReading = () => void reader.cancel().catch(() => {})
    signal.addEventListener('abort', stopReading)
    try {
      for (;;) {
        if (signal.aborted) throw cancelled()
        let streamError: string | undefined
        // The caught object itself, so the report keeps the code that classifies the failure.
        let streamCause: unknown
        try {
          const { done, value } = opportunistic
            ? await networkWait(reader.read(), opportunistic.idleTimeoutMs, stopReading)
            : await reader.read()
          if (signal.aborted) throw cancelled()
          if (done) {
            if (expectedSize > 0 && totalTransferred < expectedSize) {
              streamError = `stream ended after ${totalTransferred} of ${expectedSize} bytes`
            } else break
          } else if (value) {
            // Writes are awaited one at a time, so `totalTransferred` is where this chunk starts.
            await writer.write(value, totalTransferred)
            delta += value.byteLength
            totalTransferred += value.byteLength
            sinceReset += value.byteLength
            if (sinceReset >= RETRY_RESET_PROGRESS_BYTES) {
              retryCount = 0
              sinceReset = 0
            }
            if (delta >= PROGRESS_EMIT_INTERVAL_BYTES) {
              progress.set(fileId, totalTransferred)
              emitProgress()
              delta = 0
            }
          }
        } catch (e) {
          if ((e as Error).message === DOWNLOAD_CANCELLED || (e as Error).message.startsWith('Error: ['))
            throw e
          if (signal.aborted) throw cancelled()
          streamCause = e
          streamError = (e as Error).message
        }
        if (streamError === undefined) continue
        if (opportunistic) throw new Error(streamError, { cause: streamCause })

        await writer.close().catch((e) => {
          throw new Error(
            `${(e as Error).message} (failed to flush partial download before retrying '${item.url}')`
          )
        })
        const durable = (
          await stat(tmpPath).catch((e) => {
            throw disk(e)
          })
        ).size
        if (durable !== totalTransferred) {
          throw withDiskDiagnostic(
            new Error(
              `Partial download size mismatch for '${item.url}': tracked ${totalTransferred} bytes but persisted ${durable} bytes`
            ),
            'disk_io'
          )
        }
        for (;;) {
          if (retryCount >= MAX_STREAM_RETRIES) {
            throw new Error(
              `Download failed after ${MAX_STREAM_RETRIES} retries at byte ${durable}: ${streamError}`,
              { cause: streamCause ?? streamError }
            )
          }
          if (signal.aborted) throw cancelled()
          this.deps.log(
            'warn',
            `Stream error at byte ${durable} for '${item.url}': ${streamError}. Retry ${retryCount + 1}/${MAX_STREAM_RETRIES}`
          )
          await this.deps.sleep(retryDelayMs(retryCount, this.deps.retryBaseMs), signal)
          retryCount++
          try {
            res = await this.request(fetchImpl, item, headers, durable, expectedSize, signal)
            if (signal.aborted) {
              await res.body?.cancel().catch(() => {})
              throw cancelled()
            }
            writer = await openWriteStream(tmpPath, 'a', disk).catch(async (e) => {
              await res.body?.cancel().catch(() => {})
              throw e
            })
            break
          } catch (e) {
            if (e instanceof DownloadRequestError && e.kind === 'restart') {
              try {
                res = await this.request(fetchImpl, item, headers, 0, expectedSize, signal)
                if (signal.aborted) {
                  await res.body?.cancel().catch(() => {})
                  throw cancelled()
                }
                writer = await openWriteStream(tmpPath, 'w', disk).catch(async (e2) => {
                  await res.body?.cancel().catch(() => {})
                  throw e2
                })
                progress.set(fileId, 0)
                totalTransferred = 0
                delta = 0
                sinceReset = 0
                this.deps.log(
                  'warn',
                  `Server cannot resume '${item.url}' (${e.message}); restarted from byte 0`
                )
                break
              } catch (e2) {
                if (e2 instanceof DownloadRequestError && e2.kind === 'retryable') {
                  this.deps.log('warn', `Full-download reconnect for '${item.url}' failed: ${e2.message}`)
                  continue
                }
                throw rethrowAsString(e2)
              }
            }
            if (e instanceof DownloadRequestError && e.kind === 'retryable') {
              this.deps.log(
                'warn',
                `Range reconnect at byte ${durable} for '${item.url}' failed: ${e.message}`
              )
              continue
            }
            throw rethrowAsString(e)
          }
        }
        body = res.body ?? new ReadableStream<Uint8Array>({ start: (c) => c.close() })
        reader = body.getReader()
      }

      await writer.close()
    } finally {
      signal.removeEventListener('abort', stopReading)
      await writer.close().catch(() => {})
      await reader.cancel().catch(() => {})
    }
    if (signal.aborted) throw cancelled()
    const persisted = (
      await stat(tmpPath).catch((e) => {
        throw disk(e)
      })
    ).size
    if (persisted !== totalTransferred) {
      throw new Error(
        `Downloaded file size mismatch for '${item.url}': tracked ${totalTransferred} bytes but persisted ${persisted} bytes`
      )
    }
    if (expectedSize > 0 && persisted !== expectedSize) {
      throw new Error(
        `Incomplete download for '${item.url}': expected ${expectedSize} bytes but received ${persisted} bytes; partial file was kept for resume`
      )
    }
    progress.set(fileId, totalTransferred)
    emitProgress()
    if (signal.aborted) throw cancelled()
    await publish().catch((e) => {
      throw disk(e)
    })
    // The marker can change ownership during a transfer. The draft cache already
    // checks it on reuse, so leave it intact on both optional publication paths.
    if (!opportunistic)
      await rm(urlPath, { force: true }).catch((e) => {
        throw disk(e)
      })
    this.deps.log('info', `Finished downloading: ${item.url}`)
    return savePath
  }
}

/** Request errors reach the caller as plain `Error`s with the Rust message text. */
function rethrowAsString(e: unknown): never {
  if (e instanceof DownloadRequestError) throw new Error(e.message, { cause: e })
  throw e
}
