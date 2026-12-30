import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { classifyFailure, internalErrorReport } from '../telemetry/index.js'
import { DOWNLOAD_CANCELLED, Downloader } from './downloader.js'

/**
 * The event this reproduces (ATOMIC-CHAT-CORE-JH): a download the caller cancelled escapes the
 * downloader as a plain `Error('Download cancelled')` — no `code`, no diagnostic — so the control
 * route reports it as `http request: unknown` at `error`, and the one path in `downloadOne` that
 * creates it is the in-app frame `src/downloads/downloader.ts` the event carries.
 */
it('keeps a caller-cancelled download out of the unknown control-route failures', async () => {
  let opened: () => void = () => {}
  const started = new Promise<void>((resolve) => {
    opened = resolve
  })
  const dl = new Downloader({
    dataFolder: join(tmpdir(), 'atomic-dl-cancelled-probe'),
    platform: 'linux',
    fetch: (async () => {
      opened()
      return new Response(new ReadableStream<Uint8Array>({ start() {} }), {
        status: 200,
        headers: { 'content-length': '1024' },
      })
    }) as unknown as typeof fetch,
    availableSpace: async () => undefined,
    sleep: async () => {},
    emit: () => {},
  })
  const pending = dl.download('cancelled', [
    { url: 'http://engine.test/pack.tar.gz', save_path: 'cancelled/pack.tar.gz', size: 1024 },
  ])
  await started
  dl.cancel('cancelled')
  const error: unknown = await pending.then(
    () => undefined,
    (e: unknown) => e
  )
  expect((error as Error).message).toBe(DOWNLOAD_CANCELLED)
  expect(classifyFailure(error, { component: 'http', operation: 'request' }).reason).toBe('cancelled')
  expect(
    internalErrorReport({
      source: 'control_route',
      error,
      status: 500,
      route: 'POST /atomic/v1/engines/:engine/update',
    })
  ).toBeNull()
})
