/**
 * The Local API Server: the OpenAI- and Anthropic-compatible listener (`:1337/v1` by default) that
 * external agents and the app's own chat talk to. Separate from the control listener on purpose: it
 * can be started, stopped and rebound without touching control, sessions or the event stream
 * (PLAN.md §3.6, risk 1).
 *
 * Ported from: src-tauri/src/core/server/proxy.rs (`inner_proxy_request`, `start_server_internal`).
 * Contract: test/fixtures/app/proxy-http, replayed by test/contract/proxy-http.test.ts.
 *
 * A request passes, in this order: CORS preflight (answered outright), prefix removal, the
 * host/key/hidden-path gates, then routing. The trusted hosts those gates read are the configured
 * ones plus a group that is only known per request (the live tunnel name, the accepted socket's
 * address); it is appended to a copy, so the gates themselves and the listener's identity stay as
 * they were. Per-session engine keys never leave the server:
 * clients authenticate with the server's own key and the upstream key is attached on the way out.
 */

import { createServer } from 'node:http'
import type { IncomingMessage, Server, ServerResponse } from 'node:http'
import { AtomicCoreError } from '../../contracts/index.js'
import type { LocalApiServerState } from '../../contracts/index.js'
import { captureReport, internalErrorReport } from '../../telemetry/index.js'
import { serveAudioSpeech } from './audio-speech.js'
import { DECISION_ROUTES, serveDecision } from './decision.js'
import { serveEmbeddingIfOwned } from './embedding.js'
import { serveAgUi } from './agui.js'
import { answer, newExchange } from './exchange.js'
import { serveForward } from './forward.js'
import { serveImagesEdits, serveImagesGenerations } from './images.js'
import { serveVideos } from './videos.js'
import { matchVideoPath } from './videos-params.js'
import { serveSubscriptionIfOwned } from './subscription.js'
import { gate, preflight, removePrefix } from './gates.js'
import { serveMetrics, serveModels, serveMuseCatalog } from './listing.js'
import { serveResponses } from './responses.js'
import { ChatRunRegistry } from './run-registry.js'
import { matchRunPath, serveRun } from './runs.js'
import { serveStatic } from './static.js'
import { RequestTrace, endpointFromPath } from './trace.js'
import type { PublicServerConfig, PublicServerDeps } from './types.js'
import { sendWhole } from './wire.js'

export type {
  AudioSpeechBackend,
  CtxIncreaseOutcome,
  DecisionBackend,
  DecisionTarget,
  EmbeddingBackend,
  EmbeddingTarget,
  ImagesBackend,
  LocalTarget,
  PublicCompaction,
  PublicServerConfig,
  PublicServerDeps,
  VideosBackend,
} from './types.js'
export { hostAndKeyGate, isValidHost, removePrefix } from './gates.js'
export type { HostAndKeyConfig } from './gates.js'
export { DynamicTrustedHosts, socketAddressLiteral } from './dynamic-hosts.js'
export {
  ChatRunRegistry,
  RUN_MAX_AGE_MS,
  RUN_MAX_BUFFER_BYTES,
  RUN_MAX_RETAINED,
  RUN_TTL_AFTER_FINISH_MS,
} from './run-registry.js'
export type { RunLimits } from './run-registry.js'
export { withRunRoutes } from './runs-openapi.js'
export { withAgUiRoute } from './agui.js'
export { SessionWindows, sessionWindow } from './context-window.js'
export { isLlamaCppServer } from './thinking.js'
export {
  forwardableHeaders,
  pipeBody,
  readBody,
  relay,
  relayedHeaders,
  sendUpstream,
  sendWhole,
} from './wire.js'
export type { HeaderPairs, UpstreamResponse } from './wire.js'

export const DEFAULT_PUBLIC_PORT = 1337
export const DEFAULT_PUBLIC_HOST = '127.0.0.1'
export const DEFAULT_PUBLIC_PREFIX = '/v1'
/** The app's default for "proxy timeout", in seconds. */
export const DEFAULT_PROXY_TIMEOUT_SECS = 600

export interface PublicServerOptions {
  host?: string
  port?: number
  prefix?: string
  /** Key clients must present; empty means the server is open (host checks still apply). */
  apiKey?: string
  /** Hosts accepted besides the built-in loopback names; `*` accepts every host. */
  trustedHosts?: string[]
  proxyTimeoutSecs?: number
  /**
   * When the requested port cannot be bound, take any free port instead of failing — what the app's
   * own server has always done (ATO-189: a port held by another process, or inside a Windows
   * excluded range). The bound port is reported back. Only a failure to bind even a free port fails.
   */
  fallbackPort?: boolean
}

/** Routes the server knows, and the only method each accepts: anything else there is a 405. */
const ALLOWED_METHODS: Record<string, string> = {
  '/': 'GET',
  '/openapi.json': 'GET',
  '/docs/swagger-ui.css': 'GET',
  '/docs/swagger-ui-bundle.js': 'GET',
  '/models': 'GET',
  '/metrics': 'GET',
  '/muse-code/models': 'GET',
  '/messages': 'POST',
  '/chat/completions': 'POST',
  '/responses': 'POST',
  '/completions': 'POST',
  '/embeddings': 'POST',
  '/messages/count_tokens': 'POST',
  '/images/generations': 'POST',
  '/images/edits': 'POST',
  '/audio/speech': 'POST',
  '/systemone': 'POST',
  '/router/score': 'POST',
  '/agui': 'POST',
}

const FORWARDED = new Set([
  '/messages',
  '/chat/completions',
  '/completions',
  '/embeddings',
  '/messages/count_tokens',
])

export function normalizePrefix(prefix: string): string {
  const trimmed = prefix.trim()
  if (!trimmed || trimmed === '/') return ''
  const withSlash = trimmed.startsWith('/') ? trimmed : `/${trimmed}`
  return withSlash.endsWith('/') ? withSlash.slice(0, -1) : withSlash
}

/** The path of a request target, whether origin-form (`/v1/models?x`) or absolute-form. */
function requestPath(url: string | undefined): string {
  let target = url ?? '/'
  const scheme = /^[a-z][a-z0-9+.-]*:\/\/[^/]*/i.exec(target)
  if (scheme) target = target.slice(scheme[0].length) || '/'
  const q = target.indexOf('?')
  return q >= 0 ? target.slice(0, q) : target
}

/**
 * The keys one request may present, read for every request so a revoked key is refused on the next
 * one; `undefined` leaves the listener's own `apiKey` as the only check. The host's keyring wins
 * outright. Otherwise the extra client keys join a keyed listener's own key, and are ignored on an
 * open listener: adding keys must never start refusing clients that needed none.
 */
function acceptedKeys(listener: PublicServerConfig, deps: PublicServerDeps): readonly string[] | undefined {
  const keyring = deps.apiKeys?.()
  if (keyring !== undefined) return keyring
  if (listener.apiKey === '') return undefined
  const extra = deps.clientKeys?.() ?? []
  return extra.length === 0 ? undefined : [listener.apiKey, ...extra]
}

/** The configuration one request is checked against: the listener's, plus what is trusted just for it. */
function configFor(
  req: IncomingMessage,
  listener: PublicServerConfig,
  deps: PublicServerDeps
): PublicServerConfig {
  const keys = acceptedKeys(listener, deps)
  const keyed = keys === undefined ? listener : { ...listener, apiKeys: keys }
  const dynamic = deps.dynamicTrustedHosts?.(req.socket.localAddress) ?? []
  return dynamic.length === 0 ? keyed : { ...keyed, trustedHosts: [...keyed.trustedHosts, ...dynamic] }
}

export async function handlePublicRequest(
  req: IncomingMessage,
  res: ServerResponse,
  listener: PublicServerConfig,
  deps: PublicServerDeps
): Promise<void> {
  const trace = new RequestTrace(req.method ?? 'GET', deps)
  trace.attach(res)
  const config = configFor(req, listener, deps)

  if (req.method === 'OPTIONS') {
    // Preflight is browser bookkeeping, not a product signal, whatever its outcome.
    trace.skipEmit = true
    const r = preflight(req, config)
    sendWhole(res, r.status, r.headers, r.body)
    return
  }

  const path = removePrefix(requestPath(req.url), config.prefix)
  const refused = gate(req, path, config)
  if (refused) {
    if (refused.kind === 'hidden') trace.skipEmit = true
    else {
      trace.endpoint = endpointFromPath(path)
      trace.errorKind = refused.kind ?? null
    }
    sendWhole(res, refused.status, refused.headers, refused.body)
    return
  }

  const ex = newExchange(req, res, path, config, deps, trace)
  // Resuming or cancelling a resumable chat stream; POST only (ADR 2026-11-23-resumable-chat-completion-runs).
  const run = matchRunPath(path)
  if (run) return serveRun(ex, run)
  if (ex.method === 'POST') {
    if (path === '/responses') return serveResponses(ex)
    if (path === '/agui') return serveAgUi(ex)
    // A model served by the ChatGPT subscription speaks another protocol and takes other headers,
    // so it is answered in full here and never reaches the generic forwarder.
    if (path === '/chat/completions' && deps.chatgpt && (await serveSubscriptionIfOwned(ex, deps.chatgpt)))
      return
    // The embedding module's model is served by its own process; any other `model` goes on as before.
    if (path === '/embeddings' && deps.embedding && (await serveEmbeddingIfOwned(ex, deps.embedding))) return
    if (FORWARDED.has(path)) return serveForward(ex)
    // Served here, never forwarded: the image model is the core's own, and it is not in `/models`.
    if (path === '/images/generations') {
      trace.endpoint = endpointFromPath(path)
      return serveImagesGenerations(ex)
    }
    // Only a cloud or self-hosted provider's model edits; the local model is reached from the Images page.
    if (path === '/images/edits') {
      trace.endpoint = endpointFromPath(path)
      return serveImagesEdits(ex)
    }
    // Served here, never forwarded: the audio model is the core's own, and it is not in `/models`.
    if (path === '/audio/speech') {
      trace.endpoint = endpointFromPath(path)
      return serveAudioSpeech(ex)
    }
    // Served by the decision module's own process, byte for byte; never a chat session.
    if (Object.hasOwn(DECISION_ROUTES, path)) {
      trace.endpoint = endpointFromPath(path)
      return serveDecision(ex)
    }
  }
  if (ex.method === 'GET') {
    // Model polling, metrics scraping and the docs are client bookkeeping: never reported.
    if (path === '/models' || path === '/muse-code/models' || path === '/metrics') {
      trace.endpoint = endpointFromPath(path)
      trace.skipEmit = true
    }
    if (path === '/models') return serveModels(ex)
    if (path === '/muse-code/models') return serveMuseCatalog(ex)
    if (path === '/metrics') return serveMetrics(ex)
    if (serveStatic(ex)) {
      trace.skipEmit = true
      return
    }
  }

  // Served here, never forwarded: the video model is the core's own, and it is not in `/models`.
  const video = matchVideoPath(path)
  if (video) {
    trace.endpoint = endpointFromPath(path)
    return serveVideos(ex, video)
  }

  const allowed = ALLOWED_METHODS[path]
  if (allowed) {
    trace.endpoint = endpointFromPath(path)
    trace.errorKind = 'method_not_allowed'
    answer(ex, 405, 'Method Not Allowed', [['Allow', allowed]])
    return
  }
  // Catch-all 404s are mostly scanners and misconfigured clients: no product signal.
  trace.skipEmit = true
  answer(ex, 404, 'Not Found')
}

export class PublicServer {
  private constructor(
    private readonly server: Server,
    private readonly config: PublicServerConfig,
    private readonly runs: ChatRunRegistry,
    private readonly keyring?: () => readonly string[] | undefined
  ) {}

  static async start(given: PublicServerDeps, options: PublicServerOptions = {}): Promise<PublicServer> {
    // The listener's own resumable runs: they stop with it, as every stream to it does.
    const runs = given.runs ?? new ChatRunRegistry()
    const deps: PublicServerDeps = { ...given, runs }
    const host = options.host ?? DEFAULT_PUBLIC_HOST
    const port = options.port ?? DEFAULT_PUBLIC_PORT
    // The OpenAPI document advertises the bound port, so the config is completed after listening.
    const config: PublicServerConfig = {
      host,
      port,
      prefix: normalizePrefix(options.prefix ?? DEFAULT_PUBLIC_PREFIX),
      apiKey: options.apiKey ?? '',
      trustedHosts: [...(options.trustedHosts ?? [])],
      proxyTimeoutSecs: options.proxyTimeoutSecs ?? DEFAULT_PROXY_TIMEOUT_SECS,
    }
    // `requireHostHeader: false` lets a request without `Host` reach the gate, which answers it with
    // the proxy's own 400 instead of Node's bare one.
    const server = createServer({ requireHostHeader: false }, (req, res) => {
      handlePublicRequest(req, res, config, deps).catch((e: unknown) => {
        captureReport(deps.errors, internalErrorReport({ source: 'public_server', error: e, status: 500 }))
        if (res.headersSent) res.destroy(e as Error)
        else sendWhole(res, 500, [], 'Internal server error')
      })
    })
    const listen = (bindPort: number) =>
      new Promise<void>((resolve, reject) => {
        const onError = (e: NodeJS.ErrnoException) => {
          reject(
            e.code === 'EADDRINUSE'
              ? new AtomicCoreError('IO_ERROR', `Port ${bindPort} is already in use.`, `${host}:${bindPort}`)
              : e
          )
        }
        server.once('error', onError)
        server.listen(bindPort, host, () => {
          server.off('error', onError)
          resolve()
        })
      })
    try {
      await listen(port)
    } catch (e) {
      if (!options.fallbackPort || port === 0) throw e
      await listen(0).catch((fallback: Error) => {
        throw new AtomicCoreError(
          'IO_ERROR',
          `Cannot listen on ${host}:${port}, nor on any free port there.`,
          `${(e as Error).message}; fallback: ${fallback.message}`
        )
      })
    }
    const address = server.address()
    if (typeof address === 'object' && address) config.port = address.port
    return new PublicServer(server, config, runs, deps.apiKeys)
  }

  get host(): string {
    return this.config.host
  }

  get port(): number {
    return this.config.port
  }

  get prefix(): string {
    return this.config.prefix
  }

  get url(): string {
    return `http://${this.host}:${this.port}${this.prefix}`
  }

  state(): LocalApiServerState {
    return {
      running: true,
      host: this.host,
      port: this.port,
      prefix: this.prefix,
      requires_api_key: this.keyring?.() !== undefined || this.config.apiKey.length > 0,
      pid: process.pid,
    }
  }

  async close(): Promise<void> {
    this.runs.close()
    this.server.closeAllConnections?.()
    await new Promise<void>((resolve) => this.server.close(() => resolve()))
  }
}

export function stoppedState(previous?: LocalApiServerState): LocalApiServerState {
  return {
    running: false,
    host: previous?.host ?? DEFAULT_PUBLIC_HOST,
    port: previous?.port ?? DEFAULT_PUBLIC_PORT,
    prefix: previous?.prefix ?? DEFAULT_PUBLIC_PREFIX,
    requires_api_key: previous?.requires_api_key ?? false,
    pid: null,
  }
}
export { requestAborted } from './exchange.js'
export { contextLengthExceededError } from './errors.js'
