/**
 * `POST /agui`: this listener as an AG-UI agent (ag-ui.com). A run is one streamed chat completion,
 * asked of this same listener over loopback, so routing, providers, policy, compaction and telemetry
 * are those of `/chat/completions`.
 */

import { once } from 'node:events'
import { request } from 'node:http'
import type { IncomingMessage } from 'node:http'
import { AgUiRun, agUiToChatRequest, isJsonObject } from '../shims/index.js'
import type { JsonObject, JsonValue } from '../shims/index.js'
import { answer, clientGone, header } from './exchange.js'
import type { Exchange } from './exchange.js'
import { SseLineReader } from './sse.js'
import { readBody } from './wire.js'

const ERROR_DETAIL_CHARS = 500
/** What the inner request is checked and attributed by; `origin` is left out on purpose. */
const CALLER_HEADERS = ['host', 'authorization', 'x-api-key', 'user-agent']

function refuse(ex: Exchange, status: number, message: string): void {
  answer(ex, status, JSON.stringify({ error: { message } }), [['Content-Type', 'application/json']])
}

/** The model the caller names, else a local one that is running: never a cloud model by itself. */
function modelFor(ex: Exchange, input: JsonValue): string | undefined {
  const forwarded = isJsonObject(input) ? input['forwardedProps'] : undefined
  const named = isJsonObject(forwarded) ? forwarded['model'] : undefined
  if (typeof named === 'string' && named !== '') return named
  return ex.deps.listLocal().find((session) => !session.isEmbedding)?.modelId
}

function askOwnChat(ex: Exchange, body: string, signal: AbortSignal): Promise<IncomingMessage> {
  const headers: Record<string, string | number> = {
    'content-type': 'application/json',
    'content-length': Buffer.byteLength(body),
  }
  for (const name of CALLER_HEADERS) {
    const value = header(ex.req, name)
    if (value) headers[name] = value
  }
  return new Promise((resolve, reject) => {
    const inner = request(
      {
        host: ex.req.socket.localAddress,
        port: ex.req.socket.localPort,
        path: `${ex.config.prefix}/chat/completions`,
        method: 'POST',
        headers,
        agent: false,
        signal,
      },
      resolve
    )
    inner.on('error', reject)
    inner.end(body)
  })
}

/** Writes each event of the answer as it arrives; ends the run whatever happens to the answer. */
async function relayAnswer(
  run: AgUiRun,
  upstream: IncomingMessage,
  send: (events: JsonObject[]) => Promise<void>
): Promise<void> {
  const status = upstream.statusCode ?? 0
  if (status < 200 || status >= 300) {
    const detail = (await readBody(upstream)).toString('utf8').slice(0, ERROR_DETAIL_CHARS)
    await send([run.error(`HTTP ${status}: ${detail}`)])
    return
  }
  const reader = new SseLineReader()
  for await (const chunk of upstream) {
    reader.push(chunk as Buffer)
    for (let line = reader.nextLine(); line; line = reader.nextLine()) {
      if (line.kind !== 'data') continue
      if (line.payload.kind === 'json') await send(run.chunk(line.payload.json))
      else if (line.payload.kind === 'done') await send(run.done())
    }
  }
}

const OPENAPI_PATH: JsonObject = {
  post: {
    summary: 'Run the model as an AG-UI agent',
    description:
      'Takes an AG-UI `RunAgentInput` and streams the run as server-sent events (ag-ui.com). The model is ' +
      '`forwardedProps.model`, else a running local model. Tool calls come back to the caller to run. Only ' +
      'text content is accepted, and there are no interrupts.',
    operationId: 'runAgUiAgent',
    tags: ['AG-UI'],
    requestBody: {
      required: true,
      content: {
        'application/json': {
          schema: { type: 'object', required: ['threadId', 'runId', 'messages'] },
        },
      },
    },
    responses: {
      '200': { description: 'The run', content: { 'text/event-stream': {} } },
      '400': { description: 'Not a run this agent can do' },
      '401': { description: 'Invalid or missing API key' },
      '503': { description: 'No local model is running and none was named' },
    },
  },
}

/** Adds the route to the served OpenAPI document; a description already there is left as it is. */
export function withAgUiRoute(spec: JsonValue): void {
  if (!isJsonObject(spec)) return
  const paths = isJsonObject(spec['paths']) ? spec['paths'] : (spec['paths'] = {})
  if (!Object.hasOwn(paths, '/agui')) paths['/agui'] = structuredClone(OPENAPI_PATH)
}

export async function serveAgUi(ex: Exchange): Promise<void> {
  // The inner chat request is the one telemetry counts.
  ex.trace.skipEmit = true
  let input: JsonValue
  try {
    input = JSON.parse((await readBody(ex.req)).toString('utf8')) as JsonValue
  } catch {
    return refuse(ex, 400, 'The body is not RunAgentInput JSON.')
  }
  const model = modelFor(ex, input)
  let chat: JsonObject
  try {
    chat = agUiToChatRequest(input, model ?? '')
  } catch (e) {
    return refuse(ex, 400, (e as Error).message)
  }
  if (model === undefined)
    return refuse(ex, 503, 'No local model is running. Start one, or name it in forwardedProps.model.')

  const { threadId, runId } = input as { threadId: string; runId: string }
  const run = new AgUiRun(threadId, runId)
  const gone = clientGone(ex)
  const send = async (events: JsonObject[]): Promise<void> => {
    for (const event of events) {
      if (gone.aborted) return
      if (!ex.res.write(`data: ${JSON.stringify(event)}\n\n`)) await once(ex.res, 'drain', { signal: gone })
    }
  }
  ex.res.writeHead(200, {
    ...Object.fromEntries(ex.cors),
    'Content-Type': 'text/event-stream',
    'Cache-Control': 'no-cache',
  })
  try {
    await send([run.started()])
    await relayAnswer(run, await askOwnChat(ex, JSON.stringify(chat), gone), send)
    if (!run.finished) await send([run.error("The model's answer stopped early.")])
  } catch (e) {
    if (!gone.aborted && !run.finished) await send([run.error((e as Error).message)])
  }
  ex.res.end()
}
