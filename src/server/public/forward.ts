/**
 * The model-bearing POST routes: `/chat/completions`, `/completions`, `/embeddings`,
 * `/messages/count_tokens` and Anthropic `/messages`. Picks the backend from the body's `model`,
 * forwards the request, and handles what can go wrong on the way back.
 *
 * Ported from: src-tauri/src/core/server/proxy.rs (`inner_proxy_request` from the model lookup to
 * the end, `retry_local_upstream`, `transform_and_forward_stream`, `forward_non_streaming`).
 *
 * The recovery paths, in the order they are tried:
 * - `/messages` that the engine rejects is retried as `/chat/completions` and the answer translated
 *   back, because most local engines do not speak the Anthropic API;
 * - a local context overflow asks the runtime for a larger context and replays the request once;
 * - a poisoned compute backend (a Metal OOM) gets a same-context reload and a clear, non-retryable
 *   400 — replaying the request would only poison the fresh backend again;
 * - a non-streamed 200 cut off by the context window (`finish_reason: length` with no client cap)
 *   is grown and replayed like an overflow;
 * - a local `/chat/completions` that does not fit its session's window has its oldest turns
 *   summarized by the same model (`server/compaction`): before it is sent, when the one overflow rule
 *   says to compact rather than grow, or once after an overflow or a cut-off that growing did not fix
 *   (a session that declares its routes is never grown, so it is only compacted);
 * - a local engine's unstructured error is wrapped in an OpenAI error envelope.
 *
 * One deliberate difference from the Rust: a remote provider's configured custom headers are sent.
 * The app stored them but the proxy never applied them (recorded as `known_divergence` in the
 * proxy-http fixtures).
 */

import {
  AnthropicStreamConverter,
  anthropicRequestToChat,
  chatResponseToAnthropic,
  isJsonObject,
  serdeToString,
} from '../shims/index.js'
import type { JsonObject, JsonValue } from '../shims/index.js'
import { RESUMABLE_REQUEST_HEADER } from '../../contracts/index.js'
import { LOCAL_SEARCH_ORDER, resolveRemoteProvider, resolveSelectedRoute } from '../../router/index.js'
import type { LocalProvider, RemoteProvider, SelectedRoute } from '../../router/index.js'
import { captureReport, inferenceFailureReport } from '../../telemetry/index.js'
import { COMPACTED_RESPONSE_HEADER, COMPACTION_REQUEST_HEADER } from '../../contracts/index.js'
import {
  HistoryCompactor,
  RequestCompaction,
  compactionDisabledByHeader,
  isContextLengthExceeded,
} from '../compaction/index.js'
import type { CompactedChat } from '../compaction/index.js'
import { autoIncreaseCtx } from './ctx.js'
import { sessionWindow } from './context-window.js'
import { SseLineReader } from './sse.js'
import { StreamTelemetry, isUsageOnlyChunk, maybeInjectStreamUsage } from './telemetry.js'
import { endpointFromPath } from './trace.js'
import {
  anthropicPromptTooLong,
  bodyIndicatesOom,
  computeErrorEnvelope,
  emptyMessagesRefusal,
  isComputeBackendError,
  isContextLimitError,
  isLlamaContextOverflow,
  isContextOverflowFinishLength,
  modelNotFoundJson,
  selectedProviderUnavailableJson,
  structureBackendErrorBody,
  structuredErrorJson,
} from './errors.js'
import { answer, clientGone, connectTimeoutMs, header, invalidJsonMessage } from './exchange.js'
import { policyRefusal } from './policy.js'
import { pendingRun, relayAsRun } from './runs.js'
import { placedSystemMessages } from './system-messages.js'
import { isLlamaCppServer, noThinkingTemplateKwargs } from './thinking.js'
import { embeddingInputRefusal, messageRolesRefusal } from './validate.js'
import type { Exchange } from './exchange.js'
import type { LocalTarget, PublicServerDeps } from './types.js'
import {
  forwardableHeaders,
  pipeBody,
  readBody,
  readUpstreamText,
  relay,
  relayedHeaders,
  sendUpstream,
} from './wire.js'
import type { HeaderPairs, UpstreamResponse } from './wire.js'

export type Backend = { kind: 'remote'; provider: RemoteProvider } | { kind: 'local'; session: LocalTarget }

const NO_SELECTION: ReadonlyMap<string, string> = new Map()

/**
 * The provider the app selected to serve `modelId`, when the core can route to it; `undefined`
 * leaves the id to the rules without a selection (remote first, then the local search order).
 */
export function selectedRoute(ex: Exchange, modelId: string): SelectedRoute | undefined {
  return resolveSelectedRoute(modelId, ex.deps.selection?.() ?? NO_SELECTION, ex.deps.providers())
}

/**
 * The remote provider a request for `modelId` goes to: the selected one, or with no selection the
 * one that owns the id. A selected local engine means no remote provider at all.
 */
export function routedRemote(
  ex: Exchange,
  modelId: string,
  selected: SelectedRoute | undefined
): RemoteProvider | undefined {
  if (selected) return selected.kind === 'remote' ? selected.provider : undefined
  return resolveRemoteProvider(modelId, ex.deps.providers())
}

/**
 * The session a request for a model selected on a local engine goes to: that engine's, or else any
 * other local engine's in search order — the app and the core may name the engine differently (both
 * llama.cpp providers list one models folder). `undefined` only when no local engine has it; it never
 * goes to a remote provider.
 */
export function findSelectedLocalSession(
  ex: Exchange,
  modelId: string,
  provider: LocalProvider
): LocalTarget | undefined {
  return (
    ex.deps.findLocal(provider, modelId) ??
    (provider === 'atomic-engine' ? undefined : findLocalSession(ex, modelId))
  )
}

/** The 503 for a model selected on a local engine that no local engine has a session of. */
export function answerSelectedUnavailable(ex: Exchange, modelId: string, provider: LocalProvider): void {
  ex.trace.errorKind = 'not_found'
  answer(ex, 503, selectedProviderUnavailableJson(modelId, provider), [['Content-Type', 'application/json']])
}

/** The first local session serving `modelId`, in the proxy's provider order. */
export function findLocalSession(ex: Exchange, modelId: string): LocalTarget | undefined {
  for (const provider of LOCAL_SEARCH_ORDER) {
    const session = ex.deps.findLocal(provider, modelId)
    if (session) return session
  }
  return undefined
}

/** The request body parsed, with the `model` it names; `undefined` once an error has been answered. */
export async function readModelRequest(
  ex: Exchange
): Promise<{ raw: Buffer; json: JsonValue; modelId: string; stream: boolean } | undefined> {
  const trace = ex.trace
  trace.endpoint = endpointFromPath(ex.path)
  let raw: Buffer
  try {
    raw = ex.body ?? (await readBody(ex.req))
  } catch {
    trace.errorKind = 'bad_request'
    answer(ex, 500, 'Failed to read request body')
    return undefined
  }
  let json: JsonValue
  try {
    json = JSON.parse(raw.toString('utf8')) as JsonValue
  } catch (e) {
    trace.errorKind = 'bad_request'
    answer(ex, 400, invalidJsonMessage(e))
    return undefined
  }
  const model = isJsonObject(json) ? json['model'] : undefined
  const stream = isJsonObject(json) && json['stream'] === true
  trace.stream = stream
  trace.modelId = typeof model === 'string' ? model : null
  trace.announce(json, raw)
  if (typeof model !== 'string') {
    trace.errorKind = 'bad_request'
    answer(ex, 400, "Request body must contain a 'model' field")
    return undefined
  }
  return { raw, json, modelId: model, stream }
}

/**
 * Headers for a request to a remote provider or a local engine: the client's own minus `exclude`,
 * then the provider's custom headers (replacing a client header of the same name), then the bearer.
 * `key === undefined` sends no `Authorization` at all; a local session always has a key, even an
 * empty one, and the proxy sends it as-is.
 */
export function outboundHeaders(
  ex: Exchange,
  exclude: readonly string[],
  backend: Backend,
  key: string | undefined,
  leading: HeaderPairs = []
): HeaderPairs {
  let headers: HeaderPairs = [...leading, ...forwardableHeaders(ex.req, exclude)]
  if (backend.kind === 'remote') {
    for (const { header, value } of backend.provider.customHeaders) {
      const lower = header.toLowerCase()
      headers = headers.filter(([name]) => name.toLowerCase() !== lower)
      headers.push([header, value])
    }
  }
  if (key !== undefined) {
    headers = headers.filter(([name]) => name.toLowerCase() !== 'authorization')
    headers.push(['Authorization', `Bearer ${key}`])
  }
  return headers
}

function isSuccess(status: number): boolean {
  return status >= 200 && status < 300
}

/** One SSE frame named after the event's `type`, as the proxy writes Anthropic events. */
export function sseEvent(event: JsonValue): string {
  const type = isJsonObject(event) && typeof event['type'] === 'string' ? event['type'] : 'message'
  return `event: ${type}\ndata: ${serdeToString(event)}\n\n`
}

export async function serveForward(ex: Exchange): Promise<void> {
  const isMessages = ex.path === '/messages'
  const parsed = await readModelRequest(ex)
  if (!parsed) return
  const { json, modelId, stream } = parsed
  let raw = parsed.raw

  let backend: Backend
  let url: string | undefined
  let key: string | undefined
  const selected = selectedRoute(ex, modelId)
  const remote = routedRemote(ex, modelId, selected)
  const trace = ex.trace
  if (remote) {
    backend = { kind: 'remote', provider: remote }
    trace.backend = 'remote'
    trace.provider = remote.provider
    key = remote.apiKey ?? undefined
    if (remote.baseUrl) {
      url = isMessages ? `${remote.baseUrl.replace(/\/+$/, '')}/messages` : `${remote.baseUrl}${ex.path}`
    }
  } else {
    let session: LocalTarget | undefined
    if (selected?.kind === 'local') {
      session = findSelectedLocalSession(ex, modelId, selected.provider)
      if (!session) {
        answerSelectedUnavailable(ex, modelId, selected.provider)
        return
      }
    } else {
      // "Nothing is loaded" (503) and "that model is not loaded" (404) are told apart so a client can
      // tell a cold server from a typo. `/messages` has always answered 404 for both.
      const hasEmbeddingModel = ex.path === '/embeddings' && ex.deps.embedding?.modelId() != null
      if (!isMessages && !hasEmbeddingModel && ex.deps.listLocal().length === 0) {
        trace.errorKind = 'not_found'
        answer(ex, 503, 'No models are available')
        return
      }
      session = findLocalSession(ex, modelId)
      if (!session) {
        trace.errorKind = 'not_found'
        answer(ex, 404, modelNotFoundJson(modelId), [['Content-Type', 'application/json']])
        return
      }
    }
    backend = { kind: 'local', session }
    trace.backend = session.provider
    trace.recordWindow(() => sessionWindow(ex.deps, session))
    const refused = session.policy && policyRefusal(session.policy, ex.path, modelId, json)
    if (refused) {
      trace.errorKind = 'bad_request'
      answer(ex, refused.status, refused.body, [['Content-Type', 'application/json']])
      return
    }
    // A local engine answers an empty conversation with a completion nobody asked for; a remote
    // provider validates its own requests.
    const empty = ex.path === '/chat/completions' || isMessages ? emptyMessagesRefusal(json) : undefined
    if (empty !== undefined) {
      trace.errorKind = 'bad_request'
      answer(ex, 400, empty, [['Content-Type', 'application/json']])
      return
    }
    // A chat template drops a message whose role it does not know and answers the rest; llama.cpp
    // reads a mixed embeddings `input` (`["a", 7]`) as one prompt. Neither reaches an engine.
    const malformed =
      ex.path === '/chat/completions'
        ? messageRolesRefusal(json)
        : ex.path === '/embeddings'
          ? embeddingInputRefusal(json)
          : undefined
    if (malformed !== undefined) {
      trace.errorKind = 'bad_request'
      answer(ex, 400, malformed, [['Content-Type', 'application/json']])
      return
    }
    key = session.apiKey
    url = `http://127.0.0.1:${session.port}/v1${ex.path}`
  }
  if (url === undefined) {
    trace.errorKind = 'proxy_internal'
    answer(ex, 500, 'Internal routing error')
    return
  }

  // A local chat that does not fit its session's window is compacted before it is sent.
  const compaction = backend.kind === 'local' ? chatCompaction(ex, backend.session, json) : undefined
  const compacted = await compaction?.beforeSend().catch(() => undefined)
  if (compacted && backend.kind === 'local') raw = compactedBody(ex, backend.session, compacted)

  // An Anthropic request that asks for no thinking gets none from a llama.cpp chat template either
  // (QA B08): on `/v1/messages` and on the chat-completions fallback alike.
  const noThinking =
    isMessages && backend.kind === 'local'
      ? noThinkingTemplateKwargs(backend.session.provider, json)
      : undefined
  // System messages inside the conversation stay where they are, as reminders in a user turn, before a
  // strict llama.cpp template sees them (QA B08, audit S1): on `/v1/messages` and on the fallback.
  const placed =
    isMessages && backend.kind === 'local' ? placedSystemMessages(backend.session.provider, json) : undefined
  const messagesJson: JsonValue = placed !== undefined && isJsonObject(json) ? { ...json, ...placed } : json

  // A session that declares its routes and has no `/v1/messages` of its own goes straight to the
  // chat-completions translation: asking it first would only be refused (findings-2.14-r1.md item 4).
  if (
    isMessages &&
    backend.kind === 'local' &&
    backend.session.policy &&
    !backend.session.policy.routes.some((r) => r.method === 'POST' && r.path === '/v1/messages')
  ) {
    await messagesFallback(ex, backend, url, key, messagesJson, noThinking)
    return
  }

  // While the inspector watches, a local streaming chat is asked for real token counts. Only local
  // backends: a remote provider that rejects unknown fields would turn diagnostics into an outage.
  const injected =
    trace.inspecting && stream && ex.path === '/chat/completions' && backend.kind === 'local'
      ? maybeInjectStreamUsage(raw)
      : undefined
  const rewritten =
    (noThinking !== undefined || placed !== undefined) && isJsonObject(messagesJson)
      ? Buffer.from(
          serdeToString({
            ...messagesJson,
            ...(noThinking !== undefined ? { chat_template_kwargs: noThinking } : {}),
          })
        )
      : undefined

  // A resumable chat stream outlives its client once the engine answers; until then it is a request
  // like any other, which the client leaving stops (ADR 2026-11-23-resumable-chat-completion-runs).
  const resumable = pendingRun(ex, stream)
  const signal = resumable?.signal ?? clientGone(ex)
  let response: UpstreamResponse
  try {
    response = await sendUpstream(url, {
      method: ex.method,
      // The opt-in is addressed to this core: an upstream that is another core must not keep a run too.
      headers: outboundHeaders(ex, ['host', 'authorization', RESUMABLE_REQUEST_HEADER], backend, key),
      body: injected ?? rewritten ?? raw,
      connectTimeoutMs: connectTimeoutMs(ex),
      signal,
    })
  } catch (e) {
    if (signal.aborted) return
    answerUnreachable(ex, backend, e as Error)
    return
  }

  if (!isSuccess(response.status)) {
    if (isMessages) await messagesFallback(ex, backend, url, key, messagesJson, noThinking, response)
    else await upstreamError(ex, backend, modelId, raw, response, compaction)
    return
  }

  if (!stream && backend.kind === 'local') {
    await inspectFinish(ex, backend.session, modelId, raw, response, compaction)
    return
  }
  // A run is followed to its end or until the client leaves, so its prompt count, once the engine
  // reported it, calibrates the compactor like a plain stream's.
  if (!(resumable && (await relayAsRun(ex, response, resumable, injected !== undefined))))
    await relayObserved(ex, response, injected !== undefined)
  compaction?.observe(trace.telemetry?.promptTokens)
}

/** The compactor of a host that brought none: one per server, so its cache outlives the request. */
const ownCompactors = new WeakMap<PublicServerDeps, HistoryCompactor>()

/**
 * History compaction for this request: a local `/chat/completions` to a chat session, unless the host
 * turned compaction off or the client sent `x-atomic-compaction: off`. `/messages` and `/responses`
 * are never compacted: the agents that speak them compact their own conversations.
 */
function chatCompaction(ex: Exchange, session: LocalTarget, json: JsonValue): RequestCompaction | undefined {
  const setup = ex.deps.compaction
  if (setup === false || ex.path !== '/chat/completions' || session.isEmbedding || !isJsonObject(json))
    return undefined
  if (setup?.enabled?.() === false) return undefined
  if (compactionDisabledByHeader(header(ex.req, COMPACTION_REQUEST_HEADER))) return undefined
  let compactor = setup?.compactor ?? ownCompactors.get(ex.deps)
  if (!compactor) {
    compactor = new HistoryCompactor(ex.deps.fetch ? { fetch: ex.deps.fetch } : {})
    ownCompactors.set(ex.deps, compactor)
  }
  const maxWindow = setup?.maxWindow
  return new RequestCompaction(session, json, {
    compactor,
    window: () => sessionWindow(ex.deps, session),
    ...(maxWindow ? { maxWindow: () => maxWindow(session) } : {}),
    signal: () => clientGone(ex),
  })
}

/** Say what compaction did: `x-atomic-compacted` on the answer, and `session:history-compacted`. */
function announceCompaction(ex: Exchange, session: LocalTarget, compacted: CompactedChat): void {
  const { result } = compacted
  if (!ex.res.headersSent) ex.res.setHeader(COMPACTED_RESPONSE_HEADER, String(result.summarizedCount))
  ex.deps.emit?.('session:history-compacted', {
    provider: session.provider,
    modelId: session.modelId,
    summarizedMessages: result.summarizedCount,
    tokensBefore: result.tokensBefore,
    tokensAfter: result.tokensAfter,
    cached: result.cached,
    source: 'api',
  })
}

function compactedBody(ex: Exchange, session: LocalTarget, compacted: CompactedChat): Buffer {
  announceCompaction(ex, session, compacted)
  return Buffer.from(serdeToString(compacted.body as JsonValue))
}

/**
 * Compact a request the engine refused for its size, or cut off at the window, and replay it once to
 * the session as it is now. `false` when there is nothing to compact or the replay failed as well:
 * the client then gets the engine's first answer.
 */
async function compactAndRetry(
  ex: Exchange,
  session: LocalTarget,
  compaction: RequestCompaction | undefined,
  errorBody?: string
): Promise<boolean> {
  if (!compaction) return false
  const current = ex.deps.findLocal(session.provider, session.modelId) ?? session
  const compacted = await compaction.afterOverflow(current, errorBody).catch(() => undefined)
  if (!compacted) return false
  const retry = await retryLocal(
    ex,
    current.port,
    current.apiKey,
    Buffer.from(serdeToString(compacted.body as JsonValue))
  )
  if (!retry) return false
  announceCompaction(ex, current, compacted)
  await relay(ex.res, retry, ex.cors)
  return true
}

/** The largest non-SSE body kept for telemetry: a chat completion envelope, not an arbitrary file. */
const NON_SSE_CAPTURE_LIMIT = 256 * 1024

/**
 * Relay the upstream answer, folding what streams past into telemetry whenever the request is
 * reported (time to first token, token counts from `usage` or llama.cpp's final `timings`; the reply
 * text only while the inspector watches), and drop the usage-only trailer this proxy asked for
 * itself — the client never opted into an extra chunk with empty `choices`, and some clients throw on
 * one. The bytes otherwise pass unchanged.
 */
async function relayObserved(
  ex: Exchange,
  upstream: UpstreamResponse,
  stripUsageTrailer: boolean
): Promise<void> {
  const telemetry = ex.trace.startTelemetry()
  if (!telemetry) return relay(ex.res, upstream, ex.cors)
  const trace = ex.trace
  const sse = (upstream.contentType ?? '').startsWith('text/event-stream')
  ex.res.writeHead(upstream.status, relayedHeaders(upstream, ex.cors).flat())

  async function* observed(): AsyncGenerator<Buffer> {
    const reader = new SseLineReader()
    let captured = 0
    let droppingTrailer = false
    for await (const chunk of upstream.body as AsyncIterable<Buffer>) {
      if (!sse) {
        if (captured < NON_SSE_CAPTURE_LIMIT) {
          const take = chunk.subarray(0, NON_SSE_CAPTURE_LIMIT - captured)
          reader.push(take)
          captured += take.length
        }
        yield chunk
        continue
      }
      reader.push(chunk)
      const forward: Buffer[] = []
      for (let line = reader.nextLine(); line; line = reader.nextLine()) {
        if (line.kind === 'data' && line.payload.kind === 'json') {
          telemetry?.onJson(line.payload.json, performance.now())
          if (stripUsageTrailer && isUsageOnlyChunk(line.payload.json)) {
            droppingTrailer = true
            continue
          }
        }
        if (droppingTrailer) {
          droppingTrailer = false
          // Also swallow the blank line that ended the dropped event.
          if (line.kind === 'other' && line.raw.toString('utf8').trim() === '') continue
        }
        forward.push(line.raw)
      }
      if (forward.length > 0) yield Buffer.concat(forward)
      trace.progress()
    }
    const tail = reader.takeTail()
    if (tail.length === 0) return
    if (sse) {
      yield tail
    } else {
      try {
        // Non-SSE: the buffer holds the whole document, which has no time to first token.
        telemetry?.onJson(JSON.parse(tail.toString('utf8')) as JsonValue, performance.now())
        if (telemetry) telemetry.firstContentAt = undefined
      } catch {
        // not a JSON document
      }
    }
  }
  await pipeBody(ex.res, observed(), () => upstream.body.destroy())
}

/**
 * A local engine that cannot be reached is down, crashed or still starting: 503 with `Retry-After`,
 * which clients treat as transient. A remote one that cannot be reached is a real gateway failure.
 */
function answerUnreachable(ex: Exchange, backend: Backend, e: Error): void {
  const local = backend.kind === 'local'
  ex.trace.errorKind = local ? 'local_model_unreachable' : 'remote_provider_error'
  const body = structuredErrorJson(
    `The model backend is not reachable: ${e.message}`,
    'server_error',
    local ? 'backend_unavailable' : 'upstream_unreachable'
  )
  const extra: HeaderPairs = [['Content-Type', 'application/json']]
  if (local) extra.push(['Retry-After', '1'])
  answer(ex, local ? 503 : 502, body, extra)
}

/** Replay a request against a reloaded local session; the bearer is omitted when the key is empty. */
async function retryLocal(
  ex: Exchange,
  port: number,
  apiKey: string,
  raw: Buffer
): Promise<UpstreamResponse | undefined> {
  const headers = forwardableHeaders(ex.req, ['host', 'authorization'])
  if (apiKey) headers.push(['Authorization', `Bearer ${apiKey}`])
  try {
    const retry = await sendUpstream(`http://127.0.0.1:${port}/v1${ex.path}`, {
      method: ex.method,
      headers,
      body: raw,
      connectTimeoutMs: connectTimeoutMs(ex),
      signal: clientGone(ex),
    })
    if (isSuccess(retry.status)) return retry
    retry.body.resume()
  } catch {
    // The original error is what the client gets.
  }
  return undefined
}

async function growAndRetry(
  ex: Exchange,
  provider: LocalProvider,
  modelId: string,
  raw: Buffer,
  trigger: 'error' | 'finish_length'
): Promise<boolean> {
  const reloaded = await autoIncreaseCtx(ex.deps, provider, modelId, trigger)
  if (!reloaded) return false
  const retry = await retryLocal(ex, reloaded.port, reloaded.apiKey, raw)
  if (!retry) return false
  await relay(ex.res, retry, ex.cors)
  return true
}

/** Only a terminal failure from a local engine belongs to this core. Inspect its body here only. */
function reportInferenceFailure(ex: Exchange, backend: Backend, status: number, body: string): void {
  if (backend.kind !== 'local' || status < 500) return
  const oom = bodyIndicatesOom(body)
  const compute = isComputeBackendError(status, body)
  if (!oom && !compute && isLlamaContextOverflow(body)) return
  captureReport(
    ex.deps.errors,
    inferenceFailureReport({
      provider: backend.session.provider,
      modelId: backend.session.modelId,
      status,
      compute,
      oom,
    })
  )
}

async function upstreamError(
  ex: Exchange,
  backend: Backend,
  modelId: string,
  raw: Buffer,
  response: UpstreamResponse,
  compaction?: RequestCompaction
): Promise<void> {
  const errorBody = await readUpstreamText(response)
  const status = response.status
  const trace = ex.trace
  const recordFailure = () => {
    trace.errorKind = backend.kind === 'local' ? 'local_model_error' : 'remote_provider_error'
    trace.upstreamStatus = status
    trace.oomDetected = bodyIndicatesOom(errorBody)
    trace.ctxOverflowDetected = isContextLimitError(status, errorBody)
  }

  if (backend.kind === 'local') {
    const provider = backend.session.provider
    const policy = backend.session.policy
    if (policy) {
      // A session that declares its routes is never grown or recreated: its context was fixed when
      // it started, so an overflow is compacted and replayed once. An error it knows (a context
      // overflow) gets its own OpenAI body; any other is wrapped like every local engine's.
      const mapped = policy.mapError(status, errorBody)
      const overflow =
        isContextLimitError(status, errorBody) ||
        isContextLengthExceeded(mapped) ||
        isContextLengthExceeded(errorBody)
      // The mapped wording names the window when the engine's own does not (TensorRT-LLM's).
      const named = mapped === null ? errorBody : `${errorBody}\n${serdeToString(mapped as JsonValue)}`
      if (overflow && (await compactAndRetry(ex, backend.session, compaction, named))) return
      recordFailure()
      reportInferenceFailure(ex, backend, status, errorBody)
      if (mapped !== null) {
        answer(ex, status, serdeToString(mapped as JsonValue), [['Content-Type', 'application/json']])
        return
      }
      // Always a JSON error body here, so say so (final review M-4): the session gateway may already
      // have mapped the engine's error, which then reaches this branch unmapped.
      answer(ex, status, structureBackendErrorBody(errorBody, trace.oomDetected, trace.ctxOverflowDetected), [
        ['Content-Type', 'application/json'],
      ])
      return
    }
    // An overflow grows the window when the runtime can; one that did not grow is compacted.
    if (isContextLimitError(status, errorBody)) {
      if (await growAndRetry(ex, provider, modelId, raw, 'error')) return
      if (await compactAndRetry(ex, backend.session, compaction, errorBody)) return
    }

    if (isComputeBackendError(status, errorBody)) {
      // Only the llama.cpp upstream runtime understands a same-context reload; the others would
      // read the request as "grow the context". The outcome does not change this answer.
      if (provider === 'llamacpp-upstream') {
        await autoIncreaseCtx(ex.deps, provider, modelId, 'compute_error_recovery')
      }
      recordFailure()
      trace.oomDetected = true
      trace.ctxOverflowDetected = false
      const oom = bodyIndicatesOom(errorBody)
      reportInferenceFailure(ex, backend, status, errorBody)
      answer(ex, 400, computeErrorEnvelope(oom))
      return
    }

    recordFailure()
    reportInferenceFailure(ex, backend, status, errorBody)
    answer(ex, status, structureBackendErrorBody(errorBody, trace.oomDetected, trace.ctxOverflowDetected))
    return
  }
  // Remote providers already answer with their own structured errors.
  recordFailure()
  answer(ex, status, errorBody)
}

/**
 * A non-streamed local answer is read whole so a context-window cut-off can be caught and replayed.
 * The upstream's headers are consumed with it; the client gets the minimal set for a JSON reply.
 */
async function inspectFinish(
  ex: Exchange,
  session: LocalTarget,
  modelId: string,
  raw: Buffer,
  response: UpstreamResponse,
  compaction?: RequestCompaction
): Promise<void> {
  const bytes = await readBody(response.body).catch(() => Buffer.alloc(0))
  let parsed: JsonValue | undefined
  try {
    parsed = JSON.parse(bytes.toString('utf8')) as JsonValue
  } catch {
    parsed = undefined
  }
  if (parsed !== undefined) {
    // Already parsed for the cut-off check: its usage and timings cost nothing more to report.
    const telemetry = new StreamTelemetry({ previews: ex.trace.inspecting })
    telemetry.onJson(parsed, performance.now())
    ex.trace.stash(telemetry.finishFields(0))
    compaction?.observe(telemetry.promptTokens)
  }
  if (parsed !== undefined && cutAtWindow(session, parsed, raw)) {
    // A session with a fixed context (a route policy) is never grown: only compacted.
    if (
      session.policy === undefined &&
      (await growAndRetry(ex, session.provider, modelId, raw, 'finish_length'))
    )
      return
    if (await compactAndRetry(ex, session, compaction)) return
  }
  answer(ex, response.status, bytes, [['Content-Type', 'application/json']])
}

/**
 * A non-streamed answer the window cut off rather than an output cap. A session that declares its
 * routes caps output itself: only a stop clearly short of its known cap is the window's.
 */
function cutAtWindow(session: LocalTarget, parsed: JsonValue, raw: Buffer): boolean {
  if (session.policy === undefined) return isContextOverflowFinishLength(parsed, raw)
  const cap = session.policy.maxOutputTokens
  return cap !== undefined && isContextOverflowFinishLength(parsed, raw, cap)
}

/**
 * `/messages` was rejected: retry it as Chat Completions at the same base and translate the answer
 * back into Anthropic's shape. If the fallback cannot be attempted or cannot be reached, the client
 * gets the original error; if it answers with an error, the client gets that one.
 */
async function messagesFallback(
  ex: Exchange,
  backend: Backend,
  url: string,
  key: string | undefined,
  json: JsonValue,
  /** `chat_template_kwargs` that keep a llama.cpp template from thinking the request did not ask for. */
  noThinking: JsonObject | undefined,
  /** The engine's own answer to `/messages`; absent when the session is known not to serve it. */
  response?: UpstreamResponse
): Promise<void> {
  const errorBody = response === undefined ? undefined : await readUpstreamText(response)
  const trace = ex.trace
  const errorKind = backend.kind === 'local' ? 'local_model_error' : 'remote_provider_error'
  // A prompt the engine's window cannot hold would not fit as chat completions either: the client is
  // told in the Anthropic API's own words, which make Claude Code compact the conversation (audit X1).
  if (
    response !== undefined &&
    errorBody !== undefined &&
    answeredPromptTooLong(ex, backend, response.status, errorBody)
  )
    return
  trace.anthropicFallback = true
  const chat = anthropicRequestToChat(json, {
    forwardToolChoice: backend.kind === 'local' && backend.session.provider === 'foundry-local',
  })
  if (isJsonObject(chat) && noThinking !== undefined) chat['chat_template_kwargs'] = noThinking
  // llama.cpp's own `/v1/messages` stops at the request's `max_tokens`; the translation keeps that
  // cap, or an engine started with `n_predict -1` writes until its context is full. Other engines
  // keep the translation as the Rust proxy shipped it, without the cap.
  const maxTokens = isJsonObject(json) ? json['max_tokens'] : undefined
  if (
    isJsonObject(chat) &&
    backend.kind === 'local' &&
    isLlamaCppServer(backend.session.provider) &&
    typeof maxTokens === 'number' &&
    maxTokens > 0
  ) {
    chat['max_tokens'] = maxTokens
  }
  if (chat !== null) {
    let base = url
    while (base.endsWith('/messages')) base = base.slice(0, -'/messages'.length)
    base = base.replace(/\/+$/, '')
    const signal = clientGone(ex)
    try {
      const fallback = await sendUpstream(`${base}/chat/completions`, {
        method: 'POST',
        headers: outboundHeaders(
          ex,
          ['host', 'authorization', 'content-type', 'content-length', 'accept-encoding'],
          backend,
          key,
          [
            ['Content-Type', 'application/json'],
            ['Accept-Encoding', 'identity'],
          ]
        ),
        body: serdeToString(chat),
        connectTimeoutMs: connectTimeoutMs(ex),
        signal,
      })
      if (!isSuccess(fallback.status)) {
        const fallbackError = await readUpstreamText(fallback)
        if (answeredPromptTooLong(ex, backend, fallback.status, fallbackError)) return
        trace.errorKind = errorKind
        trace.upstreamStatus = fallback.status
        trace.oomDetected = bodyIndicatesOom(fallbackError)
        trace.ctxOverflowDetected = isContextLimitError(fallback.status, fallbackError)
        reportInferenceFailure(ex, backend, fallback.status, fallbackError)
        // A declared session's own error wording (its context overflow) reads the same here as on
        // the chat route itself.
        const policy = backend.kind === 'local' ? backend.session.policy : undefined
        const mapped = policy?.mapError(fallback.status, fallbackError)
        if (mapped) {
          answer(ex, fallback.status, serdeToString(mapped as JsonValue), [
            ['Content-Type', 'application/json'],
          ])
          return
        }
        if (policy !== undefined) {
          // The session gateway may already have mapped it (final review M-4): an OpenAI error body,
          // wrapped like the chat route's own and answered as the JSON it is.
          answer(
            ex,
            fallback.status,
            structureBackendErrorBody(fallbackError, trace.oomDetected, trace.ctxOverflowDetected),
            [['Content-Type', 'application/json']]
          )
          return
        }
        answer(ex, fallback.status, fallbackError)
        return
      }
      ex.res.writeHead(fallback.status, relayedHeaders(fallback, ex.cors).flat())
      const streaming = isJsonObject(chat) && chat['stream'] === true
      await pipeBody(ex.res, streaming ? anthropicStream(fallback) : anthropicWhole(fallback), () =>
        fallback.body.destroy()
      )
      return
    } catch (e) {
      if (signal.aborted) return
      if (response === undefined) {
        answerUnreachable(ex, backend, e as Error)
        return
      }
    }
  }
  if (response === undefined || errorBody === undefined) {
    // Nothing was asked of the engine, and the request cannot be put as chat completions either.
    trace.errorKind = 'bad_request'
    answer(
      ex,
      400,
      structuredErrorJson(
        'This request cannot be sent to the model as chat completions.',
        'invalid_request_error',
        'invalid_request_error'
      ),
      [['Content-Type', 'application/json']]
    )
    return
  }
  trace.errorKind = errorKind
  trace.upstreamStatus = response.status
  trace.oomDetected = bodyIndicatesOom(errorBody)
  trace.ctxOverflowDetected = isContextLimitError(response.status, errorBody)
  reportInferenceFailure(ex, backend, response.status, errorBody)
  answer(ex, response.status, errorBody)
}

/**
 * Answer a local engine's context overflow on `/messages` as Anthropic's `prompt is too long`; `false`
 * for any other error, which the caller handles as before. A remote provider words its own errors.
 */
function answeredPromptTooLong(ex: Exchange, backend: Backend, status: number, errorBody: string): boolean {
  if (backend.kind !== 'local') return false
  const tooLong = anthropicPromptTooLong(status, errorBody)
  if (tooLong === undefined) return false
  const trace = ex.trace
  trace.errorKind = 'local_model_error'
  trace.upstreamStatus = status
  trace.oomDetected = false
  trace.ctxOverflowDetected = true
  answer(ex, 400, tooLong, [['Content-Type', 'application/json']])
  return true
}

async function* anthropicStream(upstream: UpstreamResponse): AsyncGenerator<string> {
  const conv = new AnthropicStreamConverter()
  const decoder = new TextDecoder()
  for await (const chunk of upstream.body) {
    for (const event of conv.onNetworkChunk(decoder.decode(chunk as Buffer, { stream: true })))
      yield sseEvent(event)
    if (conv.done) {
      upstream.body.destroy()
      return
    }
  }
  const tail = decoder.decode()
  for (const event of [...conv.onNetworkChunk(tail), ...conv.finish()]) yield sseEvent(event)
}

async function* anthropicWhole(upstream: UpstreamResponse): AsyncGenerator<Buffer | string> {
  const bytes = await readBody(upstream.body)
  let parsed: JsonValue
  try {
    parsed = JSON.parse(bytes.toString('utf8')) as JsonValue
  } catch {
    yield bytes
    return
  }
  yield serdeToString(chatResponseToAnthropic(parsed))
}
