/**
 * The little bit of HTTP the core needs: a path router, JSON body reading with a cap, the shared
 * error envelope `{error:{code,message,details?}}` that the app already parses, and the loopback
 * checks the control listener relies on (PLAN.md §3.6).
 *
 * Deliberately not a framework: the control surface is a dozen routes, and a dependency here would
 * have to be audited for the signed binary.
 */

import type { IncomingMessage, ServerResponse } from 'node:http'
import { AtomicCoreError } from '../contracts/index.js'
import type { ErrorCode } from '../contracts/index.js'

export const MAX_JSON_BODY_BYTES = 8 * 1024 * 1024

export interface RouteMatch {
  params: Record<string, string>
}

export type Handler = (req: IncomingMessage, res: ServerResponse, match: RouteMatch) => void | Promise<void>

export interface Route {
  method: string
  /** `/atomic/v1/models/:provider/*rest/load` — `:name` matches one segment, `*name` the rest. */
  pattern: string
  handler: Handler
}

interface CompiledRoute extends Route {
  segments: string[]
}

export class Router {
  private readonly routes: CompiledRoute[] = []

  add(method: string, pattern: string, handler: Handler): this {
    this.routes.push({ method, pattern, handler, segments: splitPath(pattern) })
    return this
  }

  get(pattern: string, handler: Handler): this {
    return this.add('GET', pattern, handler)
  }

  post(pattern: string, handler: Handler): this {
    return this.add('POST', pattern, handler)
  }

  put(pattern: string, handler: Handler): this {
    return this.add('PUT', pattern, handler)
  }

  patch(pattern: string, handler: Handler): this {
    return this.add('PATCH', pattern, handler)
  }

  delete(pattern: string, handler: Handler): this {
    return this.add('DELETE', pattern, handler)
  }

  /** The matching route, or `undefined`; `methodMismatch` distinguishes 404 from 405. */
  find(
    method: string,
    path: string
  ): { route: Route; match: RouteMatch } | { methodMismatch: true } | undefined {
    const segments = splitPath(path)
    let methodMismatch = false
    for (const route of this.routes) {
      const raw = matchSegments(route.segments, segments)
      if (!raw) continue
      if (route.method !== method) {
        methodMismatch = true
        continue
      }
      return { route, match: { params: decodeParams(raw) } }
    }
    return methodMismatch ? { methodMismatch: true } : undefined
  }
}

function splitPath(path: string): string[] {
  return path.split('/').filter((s) => s.length > 0)
}

/**
 * The raw (still percent-encoded) segments of each parameter: one for `:param`, every segment it took
 * for `*rest`. Matching runs on raw segments, so a `%2F` inside one never shifts the boundary with the
 * fixed segments after a rest parameter.
 */
function matchSegments(pattern: string[], actual: string[]): Record<string, string[]> | undefined {
  const params: Record<string, string[]> = {}
  let p = 0
  let a = 0
  while (p < pattern.length) {
    const seg = pattern[p] as string
    if (seg.startsWith('*')) {
      // Greedy rest-parameter, leaving room for the fixed segments that follow it.
      const remainingFixed = pattern.length - p - 1
      const take = actual.length - a - remainingFixed
      if (take < 1) return undefined
      params[seg.slice(1)] = actual.slice(a, a + take)
      a += take
      p++
      continue
    }
    if (a >= actual.length) return undefined
    const value = actual[a] as string
    if (seg.startsWith(':')) params[seg.slice(1)] = [value]
    else if (seg !== value) return undefined
    p++
    a++
  }
  return a === actual.length ? params : undefined
}

/**
 * Each segment decoded on its own, then a rest parameter's joined with `/` (change close-cli-core-gaps,
 * design D4). A broken percent sequence is the caller's mistake: `INVALID_ARGUMENT` (400), not a 500.
 * So is a segment whose decoding produced a path step — `.`, `..` or an empty piece between `/` or
 * `\` (`%2E%2E`, `a%2F..%2Fb`, `%2Fx`): ids reach `join` (`modelDirFromId`), and an encoding must not
 * walk one out of its folder. A segment without `%` is passed on as it came.
 */
function decodeParams(raw: Record<string, string[]>): Record<string, string> {
  const params: Record<string, string> = {}
  for (const [name, segments] of Object.entries(raw)) {
    params[name] = segments.map((segment) => decodeSegment(name, segment)).join('/')
  }
  return params
}

function decodeSegment(name: string, segment: string): string {
  let decoded: string
  try {
    decoded = decodeURIComponent(segment)
  } catch (error) {
    if (!(error instanceof URIError)) throw error
    throw new AtomicCoreError(
      'INVALID_ARGUMENT',
      `The path parameter ${name} is not valid percent-encoding.`,
      segment
    )
  }
  if (
    decoded !== segment &&
    decoded.split(/[\\/]/).some((piece) => piece === '' || piece === '.' || piece === '..')
  )
    throw new AtomicCoreError(
      'INVALID_ARGUMENT',
      `The path parameter ${name} encodes a path step (".", ".." or an empty segment).`,
      segment
    )
  return decoded
}

export function sendJson(res: ServerResponse, status: number, body: unknown): void {
  const payload = JSON.stringify(body)
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(payload),
    'cache-control': 'no-store',
  })
  res.end(payload)
}

/**
 * HTTP status for a core error code. Anything unmapped is a 500: an unknown failure is not the
 * caller's fault.
 *
 * The managed runtime's conflicts are all 409: somebody else is changing it, the caller computed
 * their request from a state it has left, consent is missing or no longer covers the plan, or the
 * machine is not in a position to continue yet. An engine this build has no adapter for is 422 — the
 * request was understood and well formed, and the answer is still no.
 */
export function statusForCode(code: ErrorCode): number {
  switch (code) {
    case 'UNAUTHORIZED':
    case 'AUTH_REQUIRED':
      return 401
    case 'FORBIDDEN_HOST':
      return 403
    case 'MODEL_NOT_FOUND':
    case 'MODEL_FILE_NOT_FOUND':
    case 'PROVIDER_NOT_FOUND':
    case 'MODEL_NOT_LOADED':
    case 'NO_MODEL_LOADED':
    case 'JOB_NOT_FOUND':
    case 'FASTFLOWLM_ENGINE_NOT_INSTALLED':
    case 'ENGINE_MISSING':
    case 'MODEL_MISSING':
    case 'SIDE_FILE_MISSING':
    case 'MANAGED_OPERATION_NOT_FOUND':
      return 404
    case 'CORE_ALREADY_RUNNING':
    case 'AUTH_CANCELLED':
    case 'MODEL_LOAD_CANCELLED':
    case 'REMOTE_ACCESS_SERVER_STOPPED':
    case 'REMOTE_ACCESS_OPERATION_IN_PROGRESS':
    case 'ENGINE_INSTALL_IN_PROGRESS':
    case 'FOUNDRY_LOCAL_ACCELERATOR_NOT_PREPARED':
    case 'LITERT_LM_ACCELERATOR_NOT_PREPARED':
    case 'LITERT_LM_MODEL_REQUIRES_NEWER_ENGINE':
    case 'GENIEX_MODEL_REQUIRES_NEWER_ENGINE':
    case 'REMOTE_ACCESS_STOP_FAILED':
    case 'JOB_BUSY':
    case 'BACKEND_IN_USE':
    case 'NOT_CONFIGURED':
    case 'CANCELLED':
    case 'ENGINE_UPDATE_REQUIRED':
    case 'SPLASH_OPERATION_CONFLICT':
    case 'MANAGED_OPERATION_CONFLICT':
    case 'MANAGED_REVISION_CONFLICT':
    case 'MANAGED_CONSENT_REQUIRED':
    case 'MANAGED_PLAN_CHANGED':
    case 'MANAGED_RECEIPT_CONFLICT':
    case 'MANAGED_RESOURCE_IN_USE':
    case 'MANAGED_IDENTITY_MISMATCH':
    case 'MANAGED_STOP_UNCONFIRMED':
    case 'MANAGED_ELEVATION_DECLINED':
    case 'MANAGED_PREREQUISITE_BLOCKED':
    case 'MANAGED_RELOGIN_REQUIRED':
    case 'MANAGED_REBOOT_REQUIRED':
    case 'FASTFLOWLM_DEVICE_BUSY':
    case 'FASTFLOWLM_ENVIRONMENT_NOT_READY':
    case 'GPU_BUSY':
    case 'UNSUPPORTED_MODE':
    case 'SESSION_GENERATION_STALE':
    case 'DECISION_NOT_CONFIGURED':
    case 'DECISION_ENGINE_UNSUPPORTED':
    case 'DECISION_CHECKPOINT_INCOMPLETE':
    case 'DECISION_MODEL_NOT_CHAT':
    case 'EMBEDDING_NOT_CONFIGURED':
    case 'EMBEDDING_ENGINE_UNSUPPORTED':
    case 'EMBEDDING_MODEL_NOT_EMBEDDING':
      return 409
    case 'QUEUE_FULL':
    case 'REMOTE_RATE_LIMITED':
      return 429
    case 'DISK_FULL':
      return 507
    // A provider's answer, not the caller's credentials: never a 401 the app would take for its own token.
    case 'REMOTE_AUTH_FAILED':
    case 'REMOTE_UNAVAILABLE':
      return 502
    case 'REMOTE_TIMEOUT':
      return 504
    case 'REMOTE_QUOTA':
      return 402
    case 'REMOTE_REJECTED':
    case 'REQUEST_REJECTED':
    case 'REMOTE_CONTENT_BLOCKED':
    case 'REMOTE_UNSUPPORTED':
    case 'FOUNDRY_LOCAL_VARIANT_UNSUPPORTED':
    case 'LITERT_LM_VARIANT_UNSUPPORTED':
    case 'FASTFLOWLM_INVALID_INSTALLATION':
    case 'FASTFLOWLM_LOCAL_ONLY_MISMATCH':
    case 'GENIEX_VARIANT_UNSUPPORTED':
      return 422
    case 'REMOTE_NOT_CONFIGURED':
      return 409
    case 'AUTH_FAILED':
    case 'UPSTREAM_ERROR':
      return 502
    // `MANAGED_HOST_STEP_INVALID`/`MANAGED_METADATA_INVALID` are a descriptor or plan this core
    // refused because a *caller* sent it something malformed
    // (`src/runtime/environment/descriptor.ts`'s parser). Deliberately not shared with an on-disk
    // operation record this core itself cannot read: that is never the caller's fault, so
    // `OperationStore`'s own corruption case (`store.ts`'s `corrupt()`) raises `IO_ERROR` instead
    // and falls through to the 500 below, rather than answering a client mistake and this store's
    // own corruption with the same 400.
    case 'INVALID_ARGUMENT':
    case 'INVALID_REQUEST':
    case 'INVALID_DIMENSIONS':
    case 'UNSUPPORTED_WORKFLOW':
    case 'UNSUPPORTED_BACKEND':
    case 'MODEL_INCOMPATIBLE':
    case 'MANAGED_HOST_STEP_INVALID':
    case 'MANAGED_METADATA_INVALID':
      return 400
    // Understood, well-formed, and asking for an engine this build has no adapter for, asking a
    // provider to run a file it cannot (or a file nothing runs any more), or for an engine build that
    // meets a file's requirements when none on offer does.
    case 'MANAGED_ADAPTER_UNAVAILABLE':
    case 'MODEL_ENGINE_INCOMPATIBLE':
    case 'MODEL_FORMAT_LEGACY':
    case 'BACKEND_BUILD_UNAVAILABLE':
      return 422
    case 'CORE_NOT_RUNNING':
    case 'FOUNDATION_MODELS_UNAVAILABLE':
    case 'DECISION_UNAVAILABLE':
    case 'EMBEDDING_UNAVAILABLE':
      return 503
    case 'MODEL_LOAD_TIMED_OUT':
    case 'FASTFLOWLM_TIMEOUT':
    case 'SERVER_START_TIMED_OUT':
      return 504
    default:
      return 500
  }
}

export function toCoreError(error: unknown): AtomicCoreError {
  if (error instanceof AtomicCoreError) return error
  const e = error as { code?: unknown; message?: unknown }
  const code = typeof e?.code === 'string' ? (e.code as ErrorCode) : 'INTERNAL_ERROR'
  return new AtomicCoreError(code, typeof e?.message === 'string' ? e.message : String(error))
}

export function sendError(res: ServerResponse, error: unknown, status?: number): void {
  const coreError = toCoreError(error)
  sendJson(res, status ?? statusForCode(coreError.code), { error: coreError.toJSON() })
}

/**
 * Past the limit the rest of the body is read and discarded, up to this many times the limit, before
 * the refusal is written: Bun's `node:http` (1.3.10) delivers an answer written while the request
 * body is still arriving as an empty 200, Node delivers the refusal either way (ADR
 * 2026-09-22-detect-a-client-that-hangs-up-before-the-answer-under-bun). Beyond the ceiling the
 * connection is dropped instead of read on.
 */
export const OVERSIZE_DRAIN_FACTOR = 8

export async function readJsonBody<T = unknown>(
  req: IncomingMessage,
  limit = MAX_JSON_BODY_BYTES
): Promise<T> {
  const chunks: Buffer[] = []
  let size = 0
  for await (const chunk of req) {
    const buf = chunk as Buffer
    size += buf.length
    if (size > limit) {
      if (size > limit * OVERSIZE_DRAIN_FACTOR) {
        req.destroy()
        break
      }
      chunks.length = 0
      continue
    }
    chunks.push(buf)
  }
  if (size > limit)
    throw new AtomicCoreError('INVALID_ARGUMENT', 'Request body is too large.', `> ${limit} bytes`)
  if (size === 0) return {} as T
  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8')) as T
  } catch (e) {
    throw new AtomicCoreError('INVALID_ARGUMENT', 'Request body is not valid JSON.', (e as Error).message)
  }
}

const LOOPBACK_HOSTNAMES = new Set(['localhost', '127.0.0.1', '::1', '0:0:0:0:0:0:0:1'])

/** Peer address check: the control listener answers only to processes on this machine. */
export function isLoopbackAddress(address: string | undefined | null): boolean {
  if (!address) return false
  const clean = address.startsWith('::ffff:') ? address.slice('::ffff:'.length) : address
  return clean === '127.0.0.1' || clean.startsWith('127.') || clean === '::1' || clean === '0:0:0:0:0:0:0:1'
}

/**
 * Host-header check, which is what stops a browser page from posting to the control port through
 * DNS rebinding: the name must itself be loopback, not merely resolve to it today.
 */
export function hostHeaderIsLoopback(host: string | undefined | null): boolean {
  if (!host) return false
  const value = host.trim().toLowerCase()
  const hostname = value.startsWith('[') ? value.slice(1, value.indexOf(']')) : (value.split(':')[0] ?? '')
  return LOOPBACK_HOSTNAMES.has(hostname)
}

/** `?name=value` for a request path. */
export function queryOf(req: IncomingMessage): URLSearchParams {
  const raw = req.url ?? '/'
  const q = raw.indexOf('?')
  return new URLSearchParams(q >= 0 ? raw.slice(q + 1) : '')
}

export function pathOf(req: IncomingMessage): string {
  const raw = req.url ?? '/'
  const q = raw.indexOf('?')
  return q >= 0 ? raw.slice(0, q) : raw
}
