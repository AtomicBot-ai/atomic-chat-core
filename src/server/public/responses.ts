/**
 * `POST /responses` for Responses-only clients such as Codex CLI.
 *
 * Backends that serve the Responses API natively — MLX and remote providers — get a passthrough.
 * llama.cpp only speaks Chat Completions, so its requests are translated on the way in and its
 * answers (whole or streamed) on the way out.
 *
 * Ported from: src-tauri/src/core/server/proxy.rs (`handle_responses_request`).
 */

import {
  ResponsesStreamConverter,
  chatResponseToResponses,
  namespacedToolNames,
  newResponseId,
  responsesRequestToChat,
  serdeToString,
} from '../shims/index.js'
import type { JsonValue, NamespacedToolNames } from '../shims/index.js'
import { MANAGED_PROVIDER_IDS } from '../../contracts/index.js'
import type { LocalProvider } from '../../router/index.js'
import { answer, clientGone, connectTimeoutMs } from './exchange.js'
import type { Exchange } from './exchange.js'
import {
  answerSelectedUnavailable,
  findSelectedLocalSession,
  outboundHeaders,
  readModelRequest,
  routedRemote,
  selectedRoute,
  sseEvent,
} from './forward.js'
import { policyRefusal } from './policy.js'
import { sessionWindow } from './context-window.js'
import { responsesRolesRefusal } from './validate.js'
import type { Backend } from './forward.js'
import type { LocalTarget } from './types.js'
import { SseLineReader } from './sse.js'
import { bodyIndicatesOom, isContextLimitError, modelNotFoundJson } from './errors.js'
import type { RequestTrace } from './trace.js'
import { pipeBody, readBody, readUpstreamText, relay, sendUpstream } from './wire.js'
import type { UpstreamResponse } from './wire.js'

/** The engines `/responses` serves, in the order they are asked. */
const RESPONSES_PROVIDERS: readonly LocalProvider[] = [
  'llamacpp',
  'llamacpp-upstream',
  'atomic-prism',
  'mlx',
  'atomic-engine',
]

export async function serveResponses(ex: Exchange): Promise<void> {
  const parsed = await readModelRequest(ex)
  if (!parsed) return
  const { raw, json, modelId, stream } = parsed

  const trace = ex.trace
  const selected = selectedRoute(ex, modelId)
  const remote = routedRemote(ex, modelId, selected)
  if (remote) {
    trace.backend = 'remote'
    trace.provider = remote.provider
    if (!remote.baseUrl) {
      trace.errorKind = 'proxy_internal'
      answer(ex, 500, 'Provider has no base_url')
      return
    }
    const url = `${remote.baseUrl.replace(/\/+$/, '')}/responses`
    await passthrough(ex, { kind: 'remote', provider: remote }, url, remote.apiKey ?? undefined, raw)
    return
  }

  // A model selected on a local engine stays local: that engine is asked first, then the others;
  // with no local session at all the answer is a 503, never a remote provider.
  if (selected?.kind === 'local' && !findSelectedLocalSession(ex, modelId, selected.provider)) {
    answerSelectedUnavailable(ex, modelId, selected.provider)
    return
  }
  const order = <P extends LocalProvider>(providers: readonly P[]): P[] =>
    selected?.kind === 'local'
      ? selected.provider === 'atomic-engine'
        ? providers.filter((p) => p === selected.provider)
        : [
            ...providers.filter((p) => p === selected.provider),
            ...providers.filter((p) => p !== selected.provider),
          ]
      : [...providers]
  // Unlike the chat routes, MLX is the passthrough here and llama.cpp is translated.
  const session = order(RESPONSES_PROVIDERS).reduce<LocalTarget | undefined>(
    (found, provider) => found ?? ex.deps.findLocal(provider, modelId),
    undefined
  )
  if (!session) {
    // A session that declares its routes and has no Responses API says so, rather than "not found":
    // every managed provider's, whichever loaded the model (change add-sglang-runtime, D1).
    const declared = order(MANAGED_PROVIDER_IDS).reduce<LocalTarget | undefined>(
      (found, provider) => found ?? ex.deps.findLocal(provider, modelId),
      undefined
    )
    const refused = declared?.policy && policyRefusal(declared.policy, ex.path, modelId, json)
    if (refused) {
      trace.errorKind = 'bad_request'
      answer(ex, refused.status, refused.body, [['Content-Type', 'application/json']])
      return
    }
    trace.errorKind = 'not_found'
    answer(ex, 404, modelNotFoundJson(modelId), [['Content-Type', 'application/json']])
    return
  }
  trace.backend = session.provider
  trace.recordWindow(() => sessionWindow(ex.deps, session))
  // The translation copies a message item's role into the chat messages, where a chat template drops
  // one it does not know; MLX gets the same answer.
  const malformed = responsesRolesRefusal(json)
  if (malformed !== undefined) {
    trace.errorKind = 'bad_request'
    answer(ex, 400, malformed, [['Content-Type', 'application/json']])
    return
  }
  const backend: Backend = { kind: 'local', session }
  if (session.provider === 'mlx') {
    await passthrough(ex, backend, `http://127.0.0.1:${session.port}/v1/responses`, session.apiKey, raw)
    return
  }
  await translate(
    ex,
    `http://127.0.0.1:${session.port}/v1/chat/completions`,
    session.apiKey,
    json,
    modelId,
    stream
  )
}

async function passthrough(
  ex: Exchange,
  backend: Backend,
  url: string,
  key: string | undefined,
  raw: Buffer
): Promise<void> {
  const signal = clientGone(ex)
  let response: UpstreamResponse
  try {
    response = await sendUpstream(url, {
      method: 'POST',
      headers: outboundHeaders(
        ex,
        ['host', 'authorization', 'content-length', 'content-type'],
        backend,
        key,
        [['Content-Type', 'application/json']]
      ),
      body: raw,
      connectTimeoutMs: connectTimeoutMs(ex),
      signal,
    })
  } catch (e) {
    ex.trace.errorKind = ex.trace.backend === 'remote' ? 'remote_provider_error' : 'local_model_unreachable'
    if (!signal.aborted) answer(ex, 502, `Proxy request to model failed: ${(e as Error).message}`)
    return
  }
  await relay(ex.res, response, ex.cors)
}

/** Only the translated body and the session key go to llama.cpp; the client's headers do not. */
async function translate(
  ex: Exchange,
  url: string,
  key: string,
  json: JsonValue,
  modelId: string,
  stream: boolean
): Promise<void> {
  const signal = clientGone(ex)
  let response: UpstreamResponse
  try {
    response = await sendUpstream(url, {
      method: 'POST',
      headers: [
        ['Content-Type', 'application/json'],
        ['Accept-Encoding', 'identity'],
        ['Authorization', `Bearer ${key}`],
      ],
      body: serdeToString(responsesRequestToChat(json)),
      connectTimeoutMs: connectTimeoutMs(ex),
      signal,
    })
  } catch (e) {
    ex.trace.errorKind = ex.trace.backend === 'remote' ? 'remote_provider_error' : 'local_model_unreachable'
    if (!signal.aborted) answer(ex, 502, `Proxy request to model failed: ${(e as Error).message}`)
    return
  }

  if (response.status < 200 || response.status >= 300) {
    const errorBody = await readUpstreamText(response)
    ex.trace.errorKind = 'local_model_error'
    ex.trace.upstreamStatus = response.status
    ex.trace.oomDetected = bodyIndicatesOom(errorBody)
    ex.trace.ctxOverflowDetected = isContextLimitError(response.status, errorBody)
    answer(ex, response.status, errorBody)
    return
  }

  const responseId = newResponseId()
  // Codex runs a call to one of its MCP tools only in the namespace it offered the tool in.
  const names = namespacedToolNames(json)
  if (!stream) {
    const bytes = await readBody(response.body).catch(() => Buffer.alloc(0))
    let chat: JsonValue = null
    try {
      chat = JSON.parse(bytes.toString('utf8')) as JsonValue
    } catch {
      chat = null
    }
    answer(ex, 200, serdeToString(chatResponseToResponses(chat, responseId, modelId, names)), [
      ['Content-Type', 'application/json'],
    ])
    return
  }

  ex.res.writeHead(
    200,
    [['Content-Type', 'text/event-stream'], ['Cache-Control', 'no-cache'], ...ex.cors].flat()
  )
  await pipeBody(ex.res, responsesEvents(response, responseId, modelId, names, ex.trace), () =>
    response.body.destroy()
  )
}

async function* responsesEvents(
  upstream: UpstreamResponse,
  responseId: string,
  modelId: string,
  names: NamespacedToolNames,
  trace: RequestTrace
): AsyncGenerator<string> {
  const telemetry = trace.startTelemetry()
  const conv = new ResponsesStreamConverter(responseId, modelId, names)
  yield sseEvent(conv.createdEvent())
  const reader = new SseLineReader()
  let usage: JsonValue | undefined
  for await (const chunk of upstream.body) {
    reader.push(chunk as Buffer)
    for (let line = reader.nextLine(); line; line = reader.nextLine()) {
      if (line.kind !== 'data') continue
      const payload = line.payload
      if (payload.kind === 'done') {
        for (const event of conv.finish(usage)) yield sseEvent(event)
        upstream.body.destroy()
        return
      }
      if (payload.kind === 'json') {
        const u =
          payload.json !== null && typeof payload.json === 'object' && !Array.isArray(payload.json)
            ? payload.json['usage']
            : undefined
        if (u !== undefined && u !== null) usage = u
        telemetry?.onJson(payload.json, performance.now())
        for (const event of conv.onChunk(payload.json)) yield sseEvent(event)
        trace.progress()
      }
    }
  }
  // The upstream closed without `[DONE]`: close the response anyway.
  for (const event of conv.finish(usage)) yield sseEvent(event)
}
