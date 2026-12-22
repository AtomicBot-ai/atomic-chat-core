import { randomUUID } from 'node:crypto'
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import type { StrataCapabilities } from '../../contracts/index.js'
import { hostAndKeyGate, requestAborted } from '../../server/public/index.js'
import { generateGatewayKey } from '../managed-text/index.js'
import { GeniexReplyParser } from '../geniex/index.js'
import {
  completionBody,
  FifoLock,
  invalidRequest,
  isRecord,
  notServed,
  OpenAiRequestError,
  readJsonBody,
  sendJson,
  sendOpenAiError,
  SSE_DONE,
  sseFramer,
  type Delta,
} from '../shared/index.js'
import type { AtomicProcess } from './process.js'
import { mayaPrompt, mayaToolCalls, dsml } from './maya-prompt.js'
import { mayaPictures, type MayaWorker } from './maya-image.js'
import { nanoPrompt } from './nano-prompt.js'
import { qwenPrompt, qwenToolCall } from './prompt.js'
import type { QwenTokenizer } from './tokenizer.js'

export async function exposeAtomicEngine(
  engine: Pick<AtomicProcess, 'generate'>,
  tokenizer: QwenTokenizer,
  model: string,
  context: number,
  caps: StrataCapabilities,
  trustedHosts: string[],
  maya?: MayaWorker
) {
  const apiKey = generateGatewayKey()
  const lock = new FifoLock()
  const shutdown = new AbortController()
  const server = createServer({ requireHostHeader: false }, (req, res) => {
    const refused = hostAndKeyGate(req, { apiKey, trustedHosts })
    if (refused) {
      res.writeHead(refused.status).end(refused.body)
      return
    }
    const route = async () => {
      const path = req.url?.split('?')[0]
      if (path === '/v1/models' && req.method === 'GET')
        return sendJson(res, 200, {
          object: 'list',
          data: [{ id: model, object: 'model', owned_by: 'atomic-engine', context_length: context }],
        })
      if (path !== '/v1/chat/completions' || req.method !== 'POST')
        throw notServed(req.method ?? 'GET', path ?? '/', 'Atomic Engine')
      const body = await readJsonBody(req)
      if (isRecord(body) && body.model !== undefined && body.model !== model)
        throw invalidRequest('Unknown Atomic Engine session model.', 'model')
      await lock.run(async () => {
        if (shutdown.signal.aborted || requestAborted(req, res)) return
        const { chat, ids, thinking } = (maya ? mayaPrompt : tokenizer.nano ? nanoPrompt : qwenPrompt)(
          body,
          caps,
          tokenizer
        )
        const abort = new AbortController()
        const signal = AbortSignal.any([abort.signal, shutdown.signal])
        const onClose = () => abort.abort()
        res.once('close', onClose)
        let pictures: Awaited<ReturnType<typeof mayaPictures>>
        try {
          if (maya && chat.images.length)
            pictures = await mayaPictures(maya, ids, chat.images, context, signal)
          const max = Math.min(chat.maxTokens ?? 2048, context - ids.length)
          if (max <= 0)
            throw new OpenAiRequestError(
              400,
              'Prompt exceeds the Atomic Engine context window.',
              'messages',
              'invalid_request_error',
              'context_length_exceeded'
            )
          const parser = new GeniexReplyParser(
            chat.stop,
            !!chat.tools,
            undefined,
            (b) => (maya ? mayaToolCalls : qwenToolCall)(b, chat.tools ?? []),
            maya ? dsml : undefined
          )
          if (thinking) parser.add('<think>')
          const framer = sseFramer('chatcmpl-' + randomUUID(), Math.floor(Date.now() / 1000), model)
          const open = () => {
            if (res.headersSent) return
            res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' })
            res.write(framer.delta({ role: 'assistant', content: '' }))
          }
          const write = (ds: Delta[]) => {
            if (chat.stream && !res.destroyed && ds.length) {
              open()
              for (const d of ds) res.write(framer.delta(d))
            }
          }
          const stop = () => {
            if (!res.writableFinished) abort.abort()
          }

          const watch = setInterval(() => {
            if (requestAborted(req, res)) stop()
          }, 50)
          const decoder = new TextDecoder()
          try {
            const result = await engine.generate(
              ids,
              max,
              chat.sampler,
              signal,
              (id) => {
                const text = decoder.decode(tokenizer.decode(id), { stream: true })
                if (text) write(parser.add(text))
                if (parser.stopped) abort.abort()
              },
              pictures?.file
            )
            if (res.destroyed || shutdown.signal.aborted) return
            const tail = decoder.decode()
            if (tail) write(parser.add(tail))
            write(parser.flush())
            const usage = {
              prompt_tokens: ids.length,
              completion_tokens: result.count,
              total_tokens: ids.length + result.count,
            }
            const finish = parser.finish(
              !parser.stopped && ['length', 'context', 'context_length'].includes(result.reason)
                ? 'length'
                : 'eos'
            )
            if (chat.stream) {
              open()
              res.write(framer.delta({}, finish))
              if (chat.includeUsage) res.write(framer.frame({ choices: [], usage }))
              res.end(SSE_DONE)
            } else sendJson(res, 200, completionBody(framer, model, parser.message(), finish, usage))
          } finally {
            clearInterval(watch)
          }
        } finally {
          res.off('close', onClose)
          await pictures?.cleanup()
        }
      })
    }
    void route().catch((e: unknown) => {
      if (res.destroyed) return
      const error =
        e instanceof OpenAiRequestError
          ? e
          : new OpenAiRequestError(500, e instanceof Error ? e.message : 'Atomic Engine generation failed.')
      if (res.headersSent) res.end('data: ' + JSON.stringify(error.body) + '\n\n' + SSE_DONE)
      else sendOpenAiError(res, error)
    })
  })
  await new Promise<void>((done, fail) => {
    server.once('error', fail)
    server.listen(0, '127.0.0.1', () => {
      server.off('error', fail)
      done()
    })
  })
  return {
    apiKey,
    port: (server.address() as AddressInfo).port,
    close: async () => {
      shutdown.abort()
      server.closeAllConnections()
      await new Promise<void>((done) => server.close(() => done()))
    },
  }
}
