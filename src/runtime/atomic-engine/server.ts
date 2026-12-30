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
import type { AtomicProcess, AtomicSampling } from './process.js'
import { defaultCompletionTokens, type DeepSeekAuto } from './deepseek-auto.js'
import { mayaPrompt, mayaToolCalls, dsml } from './maya-prompt.js'
import { mayaPictures, type MayaWorker } from './maya-image.js'
import { nanoPrompt } from './nano-prompt.js'
import { NanoReplyParser } from './nano-reply.js'
import { musePrompt } from './muse-prompt.js'
import { MuseReplyParser } from './muse-reply.js'
import { qwenPrompt, qwenToolCall } from './prompt.js'
import type { QwenTokenizer } from './tokenizer.js'

// Nano and Muse use r16's text GEN protocol. Resolve the no-cap sentinels
// before the shared OpenAI parser rounds nonpositive limits up to one.
function textGeneration(body: Record<string, unknown>, context: number) {
  function limit(key: string) {
    const raw = body[key]
    if (raw == null) return
    const value = typeof raw === 'string' && /^[+-]?\d+$/.test(raw) ? Number(raw) : raw
    if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < -1)
      throw invalidRequest('Expected a whole token limit of -1 or more.', key)
    return value
  }
  const completion = limit('max_completion_tokens')
  const legacy = limit('max_tokens')
  const max = completion || legacy || 0

  return { ...body, max_completion_tokens: max > 0 ? max : context }
}

function samplingFilters(body: Record<string, unknown>) {
  function parameter(key: string, alias?: string) {
    const raw = body[key] ?? (alias ? body[alias] : undefined)
    if (raw == null) return
    const value = typeof raw === 'string' && raw.trim() ? Number(raw) : raw
    if (typeof value !== 'number' || !Number.isFinite(Math.fround(value)))
      throw invalidRequest('Expected a numeric sampling parameter.', key)
    return value
  }
  const topP = parameter('top_p')
  const topK = parameter('top_k')
  const min = parameter('min_p')
  const repeatKey = body.repetition_penalty != null ? 'repetition_penalty' : 'repeat_penalty'
  const repeat = parameter(repeatKey)
  const frequency = parameter('frequency_penalty')
  const presence = parameter('presence_penalty')
  const window = parameter('penalty_last_n', 'repeat_last_n')
  if (topP !== undefined && (topP < 0 || topP > 1))
    throw invalidRequest('Expected a probability between 0 and 1.', 'top_p')
  if (min !== undefined && (min < 0 || min > 1))
    throw invalidRequest('Expected a probability between 0 and 1.', 'min_p')
  if (topK !== undefined && (!Number.isInteger(topK) || topK < 0 || topK > 2147483647))
    throw invalidRequest('Expected a nonnegative whole top_k.', 'top_k')
  // The worker parses a float and divides positive logits by this value.
  if (repeat !== undefined && Math.fround(repeat) <= 0)
    throw invalidRequest('Expected a positive repetition penalty.', repeatKey)
  if (window !== undefined && (!Number.isInteger(window) || window > 2147483647))
    throw invalidRequest('Expected a whole penalty window.', 'penalty_last_n')
  const sampler: AtomicSampling = {}
  if (min) sampler.minP = min
  if (repeat !== undefined && repeat !== 1) sampler.penaltyRepeat = repeat
  if (frequency) sampler.penaltyFreq = frequency
  if (presence) sampler.penaltyPresent = presence
  // The native default window is zero, which would disable all penalties.
  if (sampler.penaltyRepeat !== undefined || frequency || presence)
    sampler.penaltyLastN = window && window > 0 ? window : 64
  return sampler
}

export async function exposeAtomicEngine(
  engine: Pick<AtomicProcess, 'generate'>,
  tokenizer: QwenTokenizer,
  model: string,
  context: number,
  caps: StrataCapabilities,
  trustedHosts: string[],
  maya?: MayaWorker,
  auto?: DeepSeekAuto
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
          data: [
            {
              id: model,
              object: 'model',
              owned_by: 'atomic-engine',
              context_length: auto?.capacity ?? context,
            },
          ],
        })
      const count = auto && path === '/tokenize'
      if ((!count && path !== '/v1/chat/completions') || req.method !== 'POST')
        throw notServed(req.method ?? 'GET', path ?? '/', 'Atomic Engine')
      const body = await readJsonBody(req)
      if (isRecord(body) && body.model !== undefined && body.model !== model)
        throw invalidRequest('Unknown Atomic Engine session model.', 'model')
      // Measurement uses the same template and vocabulary without touching the GPU.
      if (count) return sendJson(res, 200, { count: mayaPrompt(body, caps, tokenizer).ids.length })
      await lock.run(async () => {
        if (shutdown.signal.aborted || requestAborted(req, res)) return
        const prompt =
          maya || auto ? mayaPrompt : tokenizer.nano ? nanoPrompt : tokenizer.muse ? musePrompt : qwenPrompt
        const request =
          (tokenizer.muse || tokenizer.nano) && isRecord(body) ? textGeneration(body, context) : body
        const filters =
          (tokenizer.muse || tokenizer.nano || auto || maya) && isRecord(body) ? samplingFilters(body) : {}
        const rendered = prompt(request, caps, tokenizer)
        const { chat, ids, thinking } = rendered
        const abort = new AbortController()
        const signal = AbortSignal.any([abort.signal, shutdown.signal])
        const onClose = () => abort.abort()
        res.once('close', onClose)
        // Bun does not always emit close before the first response byte. A worker
        // replacement and image preparation can both precede that first byte.
        const watch = setInterval(() => {
          if (!res.writableFinished && requestAborted(req, res)) abort.abort()
        }, 50)
        let pictures: Awaited<ReturnType<typeof mayaPictures>>
        try {
          if (
            auto &&
            chat.images.some(
              ({ mime, base64 }) => !['image/png', 'image/jpeg'].includes(mime) || base64.length > 22369624
            )
          )
            throw invalidRequest('Expected a PNG or JPEG up to 16 MiB.', 'messages')
          // R2 uses the remaining window for an absent or non-positive limit.
          const limit = auto && isRecord(body) ? (body.max_completion_tokens ?? body.max_tokens) : undefined
          const unlimited = typeof limit === 'number' && limit <= 0
          const requested = unlimited ? undefined : chat.maxTokens
          const prepareImages = async (active: MayaWorker, window: number) => {
            if (!active.vision) throw invalidRequest('This model does not take image input.', 'messages')
            pictures = await mayaPictures(active, ids, chat.images, window, signal)
            signal.throwIfAborted()
            if (ids.length >= window)
              throw new OpenAiRequestError(
                400,
                'Prompt exceeds the Atomic Engine context window.',
                'messages',
                'invalid_request_error',
                'context_length_exceeded'
              )
          }
          if (auto && isRecord(body))
            await auto.select(body, ids, chat.images.length, requested, prepareImages)
          else if (maya && chat.images.length) await prepareImages(maya, context)
          if (signal.aborted || requestAborted(req, res)) return
          const window = auto?.contextLength ?? context
          const r2 = auto?.runtime === 'ds41-r2'
          const available = window - ids.length - (r2 ? 8 : 0)
          const max = Math.min(
            requested ?? (r2 || unlimited ? available : defaultCompletionTokens),
            available
          )
          if (max <= 0)
            throw new OpenAiRequestError(
              400,
              'Prompt exceeds the Atomic Engine context window.',
              'messages',
              'invalid_request_error',
              'context_length_exceeded'
            )
          const parser =
            'nanoTools' in rendered
              ? new NanoReplyParser(chat.stop, rendered.nanoTools)
              : tokenizer.muse
                ? new MuseReplyParser(
                    chat.stop,
                    chat.tools ?? [],
                    !isRecord(body) || body.parallel_tool_calls !== false
                  )
                : new GeniexReplyParser(
                    chat.stop,
                    !!chat.tools,
                    undefined,
                    (b) => (maya || auto ? mayaToolCalls : qwenToolCall)(b, chat.tools ?? []),
                    maya || auto ? dsml : undefined
                  )
          if (thinking && !r2) parser.add('<think>')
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
          // DS41's reasoning boundary is a token ID. Quoted </think> and
          // tool markup inside reasoning must never enter the reply parser.
          let reasoning = ''
          let inReasoning = r2 && thinking
          const add = (text: string) => {
            if (!text || parser.stopped) return
            if (inReasoning) {
              if (!chat.stream) reasoning += text
              write([{ reasoning_content: text }])
            } else write(parser.add(text))
          }
          const decoder = new TextDecoder()
          const result = await engine.generate(
            ids,
            max,
            r2
              ? { temperature: 0, ...(chat.sampler.seed !== undefined ? { seed: chat.sampler.seed } : {}) }
              : { ...chat.sampler, ...filters },
            signal,
            (id) => {
              if (r2 && (id === 128821 || id === 128822)) {
                add(decoder.decode())
                inReasoning = id === 128821
                return
              }
              const marker = tokenizer.muse ? tokenizer.museControl(id) : tokenizer.nanoControl(id)
              if (marker && (parser instanceof NanoReplyParser || parser instanceof MuseReplyParser)) {
                add(decoder.decode())
                write(parser.control(marker))
              } else {
                add(decoder.decode(tokenizer.decode(id), { stream: true }))
              }
              if (parser.stopped) abort.abort()
            },
            pictures?.file
          )
          if (res.destroyed || shutdown.signal.aborted) return
          add(decoder.decode())
          write(parser.flush(result.reason === 'stop'))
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
          } else {
            const message: Record<string, unknown> = parser.message()
            if (reasoning) message.reasoning_content = reasoning
            sendJson(res, 200, completionBody(framer, model, message, finish, usage))
          }
        } finally {
          clearInterval(watch)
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
