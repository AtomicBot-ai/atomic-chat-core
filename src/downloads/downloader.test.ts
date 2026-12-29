import { createHash } from 'node:crypto'
import { rmSync } from 'node:fs'
import { mkdtemp, readFile, realpath, rename, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import type { CoreEvents } from '../contracts/index.js'
import { failureObserver } from '../telemetry/index.js'
import type { ErrorReport } from '../telemetry/index.js'
import { FixtureHttpServer } from '../../test/helpers/fixture-http-server.js'
import { PROGRESS_EMIT_INTERVAL_BYTES } from './protocol.js'
import {
  canonicalizeExistingPrefix,
  defaultAvailableSpace,
  defaultSleep,
  DOWNLOAD_CANCELLED,
  Downloader,
} from './downloader.js'
import type { DownloaderEventName } from './downloader.js'

const server = new FixtureHttpServer()
const body = Buffer.alloc(3 * 1024 * 1024)
for (let i = 0; i < body.length; i++) body[i] = i % 251
const sha = createHash('sha256').update(body).digest('hex')

type Emitted = { name: string; payload: unknown }

async function make(opts: { space?: number; platform?: NodeJS.Platform } = {}) {
  const dataFolder = await mkdtemp(join(tmpdir(), 'atomic-dl-'))
  const events: Emitted[] = []
  const dl = new Downloader({
    dataFolder,
    platform: opts.platform ?? 'linux',
    fetch,
    availableSpace: async () => opts.space,
    sleep: async () => {},
    emit: <K extends DownloaderEventName>(name: K, payload: CoreEvents[K]) => events.push({ name, payload }),
  })
  return { dl, dataFolder, events }
}

beforeAll(async () => {
  await server.start()
})
afterAll(async () => {
  await server.stop()
})

const exists = (p: string) =>
  stat(p).then(
    () => true,
    () => false
  )

describe('Downloader', () => {
  it('observes the original network cause once and keeps invalid preflight input quiet', async () => {
    const dataFolder = await mkdtemp(join(tmpdir(), 'atomic-dl-diagnostics-'))
    const reports: ErrorReport[] = []
    const cause = Object.assign(new Error('connection failed'), { code: 'ECONNRESET' })
    const dl = new Downloader({
      dataFolder,
      platform: 'linux',
      fetch: async () => {
        throw cause
      },
      sleep: async () => {},
      availableSpace: async () => undefined,
      emit: () => {},
      onFailure: failureObserver({ capture: (report) => reports.push(report) }),
    })
    await expect(
      dl.download('invalid', [{ url: 'http://fixture.invalid', save_path: '../outside', size: 1 }])
    ).rejects.toThrow('outside')
    expect(reports).toHaveLength(0)
    await expect(
      dl.download('network', [{ url: 'http://fixture.invalid', save_path: 'm/model.gguf', size: 1 }])
    ).rejects.toThrow('connection failed')
    expect(reports).toHaveLength(1)
    expect((reports[0]?.error as Error).cause).toMatchObject({ cause })
    expect(reports[0]).toMatchObject({
      level: 'warning',
      diagnostic: { component: 'downloads', reason: 'network' },
    })
  })
  it('downloads, verifies sha256 and size, reports progress and removes the sidecars', async () => {
    server.files.set('/ok.bin', { body })
    const { dl, dataFolder, events } = await make()
    await dl.download('t1', [
      {
        url: server.url('/ok.bin'),
        save_path: 'llamacpp/models/m/model.gguf',
        sha256: sha,
        size: body.length,
        model_id: 'm',
      },
    ])
    const out = join(dataFolder, 'llamacpp/models/m/model.gguf')
    expect((await readFile(out)).equals(body)).toBe(true)
    expect(await exists(`${out}.tmp`)).toBe(false)
    expect(await exists(`${out}.url`)).toBe(false)
    expect(
      events.some(
        (e) => e.name === 'model:validation-started' && (e.payload as { modelId: string }).modelId === 'm'
      )
    ).toBe(true)
    const last = events.filter((e) => e.name === 'download:progress').at(-1)?.payload as {
      transferred: number
      total: number
    }
    expect(last).toEqual({ taskId: 't1', transferred: body.length, total: body.length, percent: 100 })
    expect(dl.active()).toEqual([])
  })

  it.each([false, true])(
    'preserves the optional draft marker on publish (complete partial=%s)',
    async (complete) => {
      const dataFolder = await mkdtemp(join(tmpdir(), 'atomic-draft-marker-'))
      try {
        const url = 'https://fixture.invalid/draft'
        const marker = join(dataFolder, 'draft.url')
        if (complete) {
          await writeFile(marker, url)
          await writeFile(join(dataFolder, 'draft.tmp'), 'draft')
        }
        const fetchDraft = vi.fn<typeof fetch>(async () => {
          await rename(marker, marker + '.original')
          await writeFile(marker, 'replacement')
          return new Response('draft')
        })
        const dl = new Downloader({
          dataFolder,
          platform: process.platform,
          fetch: fetchDraft,
          availableSpace: async () => undefined,
          emit: () => {},
        })
        const sha256 = createHash('sha256').update('draft').digest('hex')
        await dl.download('optional', [{ url, save_path: 'draft', sha256, size: 5 }], {
          resume: true,
          opportunistic: { connectTimeoutMs: 3000, idleTimeoutMs: 8000 },
        })
        expect(fetchDraft).toHaveBeenCalledTimes(complete ? 0 : 1)
        expect(await readFile(marker, 'utf8')).toBe(complete ? url : 'replacement')
        expect(await readFile(join(dataFolder, 'draft'), 'utf8')).toBe('draft')
      } finally {
        await rm(dataFolder, { recursive: true, force: true })
      }
    }
  )

  it('resumes a partial download with a Range request when the .url matches', async () => {
    server.files.set('/resume.bin', { body })
    const { dl, dataFolder } = await make()
    const out = join(dataFolder, 'llamacpp/models/r/model.gguf')
    await writeFile(`${out}.tmp`, body.subarray(0, 1000)).catch(async () => {
      const { mkdir } = await import('node:fs/promises')
      await mkdir(join(dataFolder, 'llamacpp/models/r'), { recursive: true })
      await writeFile(`${out}.tmp`, body.subarray(0, 1000))
    })
    await writeFile(`${out}.url`, server.url('/resume.bin'))
    server.requests.length = 0
    await dl.download(
      't2',
      [{ url: server.url('/resume.bin'), save_path: 'llamacpp/models/r/model.gguf', size: body.length }],
      { resume: true }
    )
    expect(server.requests.some((r) => r.method === 'GET' && r.range === 'bytes=1000-')).toBe(true)
    expect((await readFile(out)).equals(body)).toBe(true)
  })

  it('restarts from zero when the server ignores Range or the .url differs', async () => {
    server.files.set('/norange.bin', { body: body.subarray(0, 4096), ranges: false })
    const { dl, dataFolder } = await make()
    const { mkdir } = await import('node:fs/promises')
    await mkdir(join(dataFolder, 'x'), { recursive: true })
    await writeFile(join(dataFolder, 'x/f.bin.tmp'), Buffer.alloc(100))
    await writeFile(join(dataFolder, 'x/f.bin.url'), server.url('/norange.bin'))
    await dl.download('t3', [{ url: server.url('/norange.bin'), save_path: 'x/f.bin', size: 4096 }], {
      resume: true,
    })
    expect((await stat(join(dataFolder, 'x/f.bin'))).size).toBe(4096)

    await writeFile(join(dataFolder, 'x/g.bin.tmp'), Buffer.alloc(100))
    await writeFile(join(dataFolder, 'x/g.bin.url'), 'http://elsewhere/other')
    server.requests.length = 0
    await dl.download('t4', [{ url: server.url('/norange.bin'), save_path: 'x/g.bin', size: 4096 }], {
      resume: true,
    })
    expect(server.requests.every((r) => r.range === undefined)).toBe(true)
  })

  it('reconnects with a Range request after a dropped connection', async () => {
    server.files.set('/drop.bin', { body, dropAfterBytes: 500_000, dropTimes: 2 })
    const { dl, dataFolder } = await make()
    server.requests.length = 0
    await dl.download('t5', [
      { url: server.url('/drop.bin'), save_path: 'd/model.gguf', size: body.length, sha256: sha },
    ])
    expect(server.requests.filter((r) => r.range !== undefined).length).toBeGreaterThanOrEqual(1)
    expect((await readFile(join(dataFolder, 'd/model.gguf'))).equals(body)).toBe(true)
  })

  it('retries retryable statuses and gives up on fatal ones with the Rust message', async () => {
    server.files.set('/flaky.bin', { body: body.subarray(0, 10), failStatus: 503, failTimes: 2 })
    const { dl } = await make()
    await expect(
      dl.download('t6', [{ url: server.url('/flaky.bin'), save_path: 'f/a.bin', size: 10 }])
    ).resolves.toBeUndefined()
    server.files.set('/gone.bin', { body: body.subarray(0, 10), failStatus: 404, failTimes: 99 })
    await expect(
      dl.download('t7', [{ url: server.url('/gone.bin'), save_path: 'f/b.bin', size: 10 }])
    ).rejects.toThrow(/^Failed to download: HTTP status 404, scripted failure$/)
  })

  it('fails verification, deletes the file and its now-empty directory, keeps siblings', async () => {
    server.files.set('/bad.bin', { body: body.subarray(0, 2048) })
    const { dl, dataFolder } = await make()
    await expect(
      dl.download('t8', [
        { url: server.url('/bad.bin'), save_path: 'v/model.gguf', size: 2048, sha256: 'nope' },
      ])
    ).rejects.toThrow('Hash verification failed. The downloaded file is corrupted or has been tampered with.')
    expect(await exists(join(dataFolder, 'v/model.gguf'))).toBe(false)
    expect(await exists(join(dataFolder, 'v'))).toBe(false)
    // A wrong catalog size is caught by the transfer itself (as in Rust), before verification runs.
    await expect(
      dl.download('t9', [{ url: server.url('/bad.bin'), save_path: 'w/model.gguf', size: 1 }])
    ).rejects.toThrow(
      /^Incomplete download for .* expected 1 bytes but received 2048 bytes; partial file was kept for resume$/
    )
    expect(await exists(join(dataFolder, 'w/model.gguf.tmp'))).toBe(true)
  })

  it('refuses paths outside the data folder, over the Windows limit, and without free space', async () => {
    const { dl } = await make({ space: 10 })
    server.files.set('/small.bin', { body: body.subarray(0, 10) })
    await expect(
      dl.download('t10', [{ url: server.url('/small.bin'), save_path: '../escape.bin', size: 10 }])
    ).rejects.toThrow(/is outside of Jan data folder/)
    await expect(
      dl.download('t11', [{ url: server.url('/small.bin'), save_path: 'x.bin', size: 10 }])
    ).rejects.toThrow(/^Error: \[disk_full\]/)
    const win = await make({ platform: 'win32' })
    await expect(
      win.dl.download('t12', [
        { url: server.url('/small.bin'), save_path: `${'x'.repeat(300)}/x.bin`, size: 10 },
      ])
    ).rejects.toThrow(/^Error: \[disk_path_too_long\]/)
  })

  it('cancel aborts the transfer and keeps the partial; a same-id call supersedes', async () => {
    server.files.set('/slow.bin', { body, delayMs: 300 })
    const { dl, dataFolder } = await make()
    const p = dl.download('t13', [
      { url: server.url('/slow.bin'), save_path: 'c/model.gguf', size: body.length },
    ])
    await new Promise((r) => setTimeout(r, 30))
    expect(dl.cancel('t13')).toBe(true)
    await expect(p).rejects.toThrow(DOWNLOAD_CANCELLED)
    expect(await exists(join(dataFolder, 'c/model.gguf.url'))).toBe(true)
    expect(dl.cancel('t13')).toBe(false)

    const first = dl.download('same', [
      { url: server.url('/slow.bin'), save_path: 's/a.gguf', size: body.length },
    ])
    const second = dl.download('same', [
      { url: server.url('/slow.bin'), save_path: 's/a.gguf', size: body.length },
    ])
    await expect(first).rejects.toThrow(DOWNLOAD_CANCELLED)
    await expect(second).resolves.toBeUndefined()
  })

  it('closes the write stream before rejecting on abort so removing the staging folder never emits an unhandled ENOENT', async () => {
    const dataFolder = await mkdtemp(join(tmpdir(), 'atomic-dl-abort-open-'))
    const uncaught: Error[] = []
    const onUncaught = (err: Error) => uncaught.push(err)
    process.on('uncaughtException', onUncaught)
    let busy: Array<Promise<unknown>> = []
    try {
      const dl: Downloader = new Downloader({
        dataFolder,
        platform: 'darwin',
        fetch: (async () => {
          busy = Array.from({ length: 16 }, () => realpath(dataFolder))
          return new Response(
            new ReadableStream<Uint8Array>({
              pull() {
                dl.cancel('abort-open')
                return Promise.reject(new DOMException('The operation was aborted', 'AbortError'))
              },
            }),
            { status: 200, headers: { 'content-length': '1024' } }
          )
        }) as unknown as typeof fetch,
        availableSpace: async () => undefined,
        sleep: async () => {},
        emit: () => {},
      })
      const relDir = 'diffusion/backends/master-1028-37bc88b-a5f9a63b/macos-arm64.incoming-1.download'
      const stagingDir = join(dataFolder, relDir)
      await expect(
        dl.download('abort-open', [
          {
            url: 'http://engine.test/sd.zip',
            save_path: `${relDir}/sd-master-37bc88b-bin-Darwin-macOS-26.6.2-arm64.zip`,
            size: 1024,
          },
        ])
      ).rejects.toThrow(DOWNLOAD_CANCELLED)
      rmSync(stagingDir, { recursive: true, force: true })
      await Promise.allSettled(busy)
      await new Promise((r) => setTimeout(r, 50))
      expect(uncaught).toEqual([])

      const missingDir = join(dataFolder, 'removed-while-opening')
      const dl2 = new Downloader({
        dataFolder,
        platform: 'darwin',
        fetch: (async () => {
          busy = Array.from({ length: 16 }, () => realpath(dataFolder))
          queueMicrotask(() => rmSync(missingDir, { recursive: true, force: true }))
          return new Response(new ReadableStream<Uint8Array>({ start: (c) => c.close() }), {
            status: 200,
          })
        }) as unknown as typeof fetch,
        availableSpace: async () => undefined,
        sleep: async () => {},
        emit: () => {},
      })
      await expect(
        dl2.download('open-error', [
          { url: 'http://engine.test/sd.zip', save_path: 'removed-while-opening/sd.zip' },
        ])
      ).rejects.toThrow(/^Error: \[disk_/)
      await Promise.allSettled(busy)
      await new Promise((r) => setTimeout(r, 50))
      expect(uncaught).toEqual([])
    } finally {
      await Promise.allSettled(busy)
      process.removeListener('uncaughtException', onUncaught)
      await rm(dataFolder, { recursive: true, force: true })
    }
  })

  it('treats an unknown size as open-ended and fails an incomplete known size', async () => {
    server.files.set('/nolen.bin', { body: body.subarray(0, 100), noHeadLength: true })
    const { dl, dataFolder } = await make()
    await dl.download('t14', [{ url: server.url('/nolen.bin'), save_path: 'n/a.bin' }])
    expect((await stat(join(dataFolder, 'n/a.bin'))).size).toBe(100)
    server.files.set('/short.bin', { body: body.subarray(0, 100) })
    await expect(
      dl.download('t15', [{ url: server.url('/short.bin'), save_path: 'n/b.bin', size: 5000 }])
    ).rejects.toThrow(/Download failed after 5 retries at byte 100/)
    expect(await exists(join(dataFolder, 'n/b.bin.tmp'))).toBe(true)
  })

  it('rejects an invalid proxy config before touching the network', async () => {
    const { dl } = await make()
    await expect(
      dl.download('t16', [{ url: server.url('/ok.bin'), save_path: 'p/a.bin', proxy: { url: 'ftp://p' } }])
    ).rejects.toThrow('Error: Unsupported proxy scheme: ftp')
  })

  it('closes write streams and settles sibling transfers before rejecting on failure or cancel', async () => {
    const dataFolder = await mkdtemp(join(tmpdir(), 'atomic-dl-sibling-'))
    let siblingStreaming!: () => void
    const siblingStarted = new Promise<void>((resolve) => {
      siblingStreaming = resolve
    })
    let releaseSibling!: () => void
    const siblingGate = new Promise<void>((resolve) => {
      releaseSibling = resolve
    })
    let siblingAborted = false

    const dl = new Downloader({
      dataFolder,
      platform: 'linux',
      fetch: (async (input: string | URL | Request, init?: RequestInit) => {
        const url = String(input)
        if (url.endsWith('/main.zip')) {
          await siblingStarted
          return new Response('missing archive', { status: 404 })
        }
        if (url.endsWith('/cudart.zip')) {
          init?.signal?.addEventListener(
            'abort',
            () => {
              siblingAborted = true
              releaseSibling()
            },
            { once: true }
          )
          let firstChunk = true
          return new Response(
            new ReadableStream<Uint8Array>({
              async pull(controller) {
                if (firstChunk) {
                  firstChunk = false
                  controller.enqueue(new Uint8Array([1, 2, 3, 4]))
                  siblingStreaming()
                  return
                }
                await siblingGate
                if (init?.signal?.aborted) {
                  controller.error(new Error('aborted'))
                  return
                }
                controller.enqueue(new Uint8Array([5, 6, 7, 8]))
                controller.close()
              },
            }),
            { status: 200, headers: { 'content-length': '8' } }
          )
        }
        await rm(join(dataFolder, 'diffusion/backends/gone'), { recursive: true, force: true })
        return new Response(new Uint8Array([1, 2, 3, 4]), {
          status: 200,
          headers: { 'content-length': '4' },
        })
      }) as unknown as typeof fetch,
      availableSpace: async () => undefined,
      sleep: async () => {},
      emit: () => {},
    })

    const stagingDir = 'diffusion/backends/win-cuda12-x64.incoming-1.download'
    try {
      await expect(
        dl.download('sd-cpp-backend', [
          {
            url: 'http://engine.test/main.zip',
            save_path: `${stagingDir}/sd-bin-win-cu12-x64.zip`,
            size: 8,
          },
          {
            url: 'http://engine.test/cudart.zip',
            save_path: `${stagingDir}/cudart-sd-bin-win-cu12-x64.zip`,
            size: 8,
          },
        ])
      ).rejects.toThrow('Failed to download: HTTP status 404, missing archive')
      expect(siblingAborted).toBe(true)
    } finally {
      releaseSibling()
    }

    await rm(join(dataFolder, stagingDir), { recursive: true, force: true })
    await expect(
      dl.download('sd-cpp-gone', [
        {
          url: 'http://engine.test/gone.zip',
          save_path: 'diffusion/backends/gone/cudart-sd-bin-win-cu12-x64.zip',
          size: 4,
        },
      ])
    ).rejects.toThrow(/^Error: \[disk_device_lost\] ENOENT:/)
  })
})

describe('helpers', () => {
  it('defaultSleep resolves after the delay and rejects as cancelled on abort, before or during', async () => {
    const t0 = Date.now()
    await defaultSleep(20, new AbortController().signal)
    expect(Date.now() - t0).toBeGreaterThanOrEqual(15)
    await expect(defaultSleep(10, AbortSignal.abort())).rejects.toThrow(DOWNLOAD_CANCELLED)
    const controller = new AbortController()
    const pending = defaultSleep(10_000, controller.signal)
    controller.abort()
    await expect(pending).rejects.toThrow(DOWNLOAD_CANCELLED)
  })

  it('canonicalizeExistingPrefix resolves the existing part and keeps the rest', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-canon-'))
    const real = await canonicalizeExistingPrefix(join(dir, 'a', 'b', 'c.bin'))
    expect(real.endsWith(join('a', 'b', 'c.bin'))).toBe(true)
    expect(real.startsWith(await canonicalizeExistingPrefix(dir))).toBe(true)
  })
  it('defaultAvailableSpace reports a number for an existing or future path', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-space-'))
    expect(typeof (await defaultAvailableSpace(join(dir, 'not', 'yet')))).toBe('number')
  })
})

describe('the progress cadence the app draws its bar from', () => {
  it('reports on the 10 MiB boundary and always finishes on the total', async () => {
    // The app's bar is fed by one event stream and nothing else. Two properties it depends on: the
    // events are sparse enough not to flood the webview (hence the 10 MiB step), and the last one
    // says the transfer reached the total — a bar that stops at 97 % never completes.
    const size = Math.round(PROGRESS_EMIT_INTERVAL_BYTES * 2.5)
    const big = Buffer.alloc(size, 0x41)
    server.files.set('/big.bin', { body: big })
    const { dl, events } = await make()

    await dl.download('cadence', [{ url: server.url('/big.bin'), save_path: 'x/big.bin' }])

    const progress = events
      .filter((e) => e.name === 'download:progress')
      .map((e) => e.payload as { taskId: string; transferred: number; total: number })

    expect(progress.length, 'sparse, not one event per chunk').toBeLessThan(6)
    expect(progress.every((p) => p.taskId === 'cadence')).toBe(true)
    expect(progress.at(-1)?.transferred).toBe(size)
    expect(progress.at(-1)?.total).toBe(size)

    // Monotonic: a bar that goes backwards is a bar the user stops believing.
    const transferred = progress.map((p) => p.transferred)
    expect([...transferred].sort((a, b) => a - b)).toEqual(transferred)
  })

  const stagesOf = (events: Emitted[]) =>
    events
      .filter((e) => e.name === 'download:stage')
      .map(
        (e) => e.payload as { taskId: string; stage: { kind: string; attempt: number; maxAttempts: number } }
      )

  it('says it is connecting, then which retry it is on, while the preflight cannot reach the server', async () => {
    // No catalog size, so a HEAD is made; the first two answers are 503.
    server.files.set('/head-flaky.bin', { body: body.subarray(0, 10), failStatus: 503, failTimes: 2 })
    const { dl, events } = await make()
    await dl.download('stage-1', [{ url: server.url('/head-flaky.bin'), save_path: 's/a.bin' }])

    expect(stagesOf(events)).toEqual([
      { taskId: 'stage-1', stage: { kind: 'connecting', attempt: 0, maxAttempts: 5 } },
      { taskId: 'stage-1', stage: { kind: 'retrying', attempt: 1, maxAttempts: 5 } },
      { taskId: 'stage-1', stage: { kind: 'retrying', attempt: 2, maxAttempts: 5 } },
    ])
    // A stage is a status change: it never travels as a progress frame, which would rewind the bar.
    for (const e of events.filter((e) => e.name === 'download:progress'))
      expect(Object.keys(e.payload as object).sort()).toEqual(['percent', 'taskId', 'total', 'transferred'])
    const stageIndex = events.findIndex((e) => e.name === 'download:stage')
    const progressIndex = events.findIndex((e) => e.name === 'download:progress')
    expect(stageIndex).toBeLessThan(progressIndex)
  })

  it('reports the retries of the first request too, and nothing when the server simply answers', async () => {
    // A catalog size means no HEAD, so no `connecting`; the GET ladder still reports its waits.
    server.files.set('/get-flaky.bin', { body: body.subarray(0, 10), failStatus: 503, failTimes: 3 })
    const flaky = await make()
    await flaky.dl.download('stage-2', [
      { url: server.url('/get-flaky.bin'), save_path: 's/b.bin', size: 10 },
    ])
    expect(stagesOf(flaky.events).map((s) => [s.stage.kind, s.stage.attempt])).toEqual([
      ['retrying', 1],
      ['retrying', 2],
      ['retrying', 3],
    ])

    server.files.set('/fine.bin', { body: body.subarray(0, 10) })
    const fine = await make()
    await fine.dl.download('stage-3', [{ url: server.url('/fine.bin'), save_path: 's/c.bin', size: 10 }])
    expect(stagesOf(fine.events)).toEqual([])
  })

  it('counts the whole ladder up to the limit and then degrades to an unknown size, as before', async () => {
    // Six failing HEADs exhaust the five retries; the download itself then succeeds.
    server.files.set('/head-down.bin', { body: body.subarray(0, 10), failStatus: 503, failTimes: 6 })
    const { dl, events } = await make()
    await dl.download('stage-4', [{ url: server.url('/head-down.bin'), save_path: 's/d.bin' }])
    expect(stagesOf(events).map((s) => [s.stage.kind, s.stage.attempt])).toEqual([
      ['connecting', 0],
      ['retrying', 1],
      ['retrying', 2],
      ['retrying', 3],
      ['retrying', 4],
      ['retrying', 5],
    ])
  })

  it('stays silent while it reconnects in the middle of a transfer, as the app does', async () => {
    server.files.set('/mid-drop.bin', { body, dropAfterBytes: 1024, dropTimes: 1 })
    const { dl, events } = await make()
    await dl.download('stage-5', [
      { url: server.url('/mid-drop.bin'), save_path: 's/e.bin', size: body.length },
    ])
    expect(stagesOf(events)).toEqual([])
  })

  it('names every event after the task the caller gave, which is what the listener keys on', async () => {
    server.files.set('/named.bin', { body })
    const { dl, events } = await make()

    await dl.download('llamacpp-backend-b6325/macos-arm64', [
      { url: server.url('/named.bin'), save_path: 'x/named.bin' },
    ])

    const tasks = new Set(
      events
        .filter((e) => e.name === 'download:progress')
        .map((e) => (e.payload as { taskId: string }).taskId)
    )
    expect([...tasks]).toEqual(['llamacpp-backend-b6325/macos-arm64'])
  })

  it('lists a running task in snapshot() with its last progress, on the 10 MiB cadence, and forgets it once done', async () => {
    const dataFolder = await mkdtemp(join(tmpdir(), 'atomic-dl-snapshot-'))
    const step = PROGRESS_EMIT_INTERVAL_BYTES
    const payload = Buffer.alloc(step * 2, 7)
    let release!: () => void
    const gate = new Promise<void>((resolve) => (release = resolve))
    const gated = (async () =>
      new Response(
        new ReadableStream<Uint8Array>({
          async start(controller) {
            // The first 10 MiB, then a short read below the step, then the rest once released.
            controller.enqueue(new Uint8Array(payload.subarray(0, step)))
            controller.enqueue(new Uint8Array(payload.subarray(step, step + 1024)))
            await gate
            controller.enqueue(new Uint8Array(payload.subarray(step + 1024)))
            controller.close()
          },
        }),
        { status: 200, headers: { 'content-length': String(payload.length) } }
      )) as unknown as typeof fetch
    const dl = new Downloader({
      dataFolder,
      platform: 'linux',
      fetch: gated,
      availableSpace: async () => undefined,
      sleep: async () => {},
      emit: () => {},
    })
    expect(dl.snapshot()).toEqual([])

    const running = dl.download('engine-1', [
      { url: 'http://engine.test/pack.tar.gz', save_path: 'x/pack.tar.gz', size: payload.length },
    ])
    // One stream, reported every 10 MiB only: the 1 KiB after the step is not reported yet.
    await vi.waitFor(() =>
      expect(dl.snapshot()).toEqual([
        { taskId: 'engine-1', transferred: step, total: payload.length, percent: 50 },
      ])
    )
    release()
    await running
    expect(dl.snapshot()).toEqual([])
    expect((await stat(join(dataFolder, 'x', 'pack.tar.gz'))).size).toBe(payload.length)
  })
})
