import { lookup } from 'node:dns/promises'
import { setTimeout as delay } from 'node:timers/promises'
import { createPolicyFetch } from '../downloads/index.js'
import type { ProxyPolicy } from '../downloads/index.js'

export const PROBE_PATH = '/openapi.json'
export const PROBE_MARKER = 'Atomic Chat API Server Endpoints'
export const PROBE_BODY_CAP = 256 * 1024

export interface ProbeTimings {
  edgeWaitMaxMs: number
  edgeRetryDelayMs: number
  hostnameRetryDelayMs: number
  attemptTimeoutMs: number
}

export const DEFAULT_PROBE_TIMINGS: ProbeTimings = {
  edgeWaitMaxMs: 15_000,
  edgeRetryDelayMs: 750,
  hostnameRetryDelayMs: 1_500,
  attemptTimeoutMs: 3_000,
}

export interface EdgeAddress {
  host: string
  port: number
}

export type ProbeAnswer = 'ours' | 'foreign' | 'unreachable'

export interface Prober {
  verify(url: string, budgetMs: number, signal?: AbortSignal): Promise<boolean>
}

export interface PublicProberDeps {
  edgeAddresses?: () => Promise<EdgeAddress[]>
  fetchFor?: (policy: ProxyPolicy) => typeof fetch
  timings?: Partial<ProbeTimings>
  ca?: ProxyPolicy['ca']
  now?: () => number
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>
}

export function bodyIsOurs(body: string): boolean {
  try {
    const doc = JSON.parse(body) as { info?: { title?: unknown } } | null
    return doc?.info?.title === PROBE_MARKER
  } catch {
    return false
  }
}

// DNS lookup has no cancellation API. Stop awaiting it on timeout, and also pass
// the signal through to transports that can actively tear down their sockets.
async function within<T>(
  ms: number,
  parent: AbortSignal | undefined,
  run: (signal: AbortSignal) => Promise<T>
): Promise<T> {
  parent?.throwIfAborted()
  if (!(ms > 0)) throw new Error('Probe deadline elapsed')
  const timer = new AbortController()
  const signal = parent ? AbortSignal.any([parent, timer.signal]) : timer.signal
  const timeout = setTimeout(() => timer.abort(), ms)
  try {
    return await new Promise<T>((resolve, reject) => {
      const onAbort = () => reject(signal.reason)
      signal.addEventListener('abort', onAbort, { once: true })
      run(signal)
        .then(resolve, reject)
        .finally(() => signal.removeEventListener('abort', onAbort))
    })
  } finally {
    clearTimeout(timeout)
  }
}

async function checkResponse(response: Response, signal: AbortSignal): Promise<ProbeAnswer> {
  const reader = response.body?.getReader()
  if (!reader) return 'foreign'
  const cancel = () => void reader.cancel().catch(() => {})
  signal.addEventListener('abort', cancel, { once: true })
  try {
    if (response.status !== 200 || Number(response.headers.get('content-length')) > PROBE_BODY_CAP)
      return 'foreign'
    const bytes = Buffer.alloc(PROBE_BODY_CAP)
    let size = 0
    while (!signal.aborted) {
      const { done, value } = await reader.read()
      if (done) return bodyIsOurs(bytes.toString('utf8', 0, size)) ? 'ours' : 'foreign'
      if (size + value.byteLength > bytes.length) return 'foreign'
      bytes.set(value, size)
      size += value.byteLength
    }
    return 'unreachable'
  } catch {
    return 'foreign'
  } finally {
    signal.removeEventListener('abort', cancel)
    cancel()
  }
}

export async function probeOnce(
  fetchImpl: typeof fetch,
  baseUrl: string,
  timeoutMs: number,
  signal?: AbortSignal
): Promise<ProbeAnswer> {
  try {
    const url = new URL(PROBE_PATH, baseUrl)
    if (url.username || url.password) return 'unreachable'
    return await within(timeoutMs, signal, async (attempt) => {
      const response = await fetchImpl(url.href, {
        signal: attempt,
        redirect: 'manual',
        credentials: 'omit',
        headers: { 'user-agent': 'atomic-chat-remote-access-probe', 'accept': 'application/json' },
      })
      return checkResponse(response, attempt)
    })
  } catch {
    return 'unreachable'
  }
}

export async function resolveEdgeAddresses(
  resolve: (host: string) => Promise<Array<{ address: string; family: number }>> = (host) =>
    lookup(host, { all: true })
): Promise<EdgeAddress[]> {
  try {
    // Look up an established name in the same zone. A premature lookup of the
    // newly allocated name could leave a negative answer in the OS resolver.
    const addresses = await resolve('trycloudflare.com')
    const hosts = new Set(addresses.toSorted((a, b) => a.family - b.family).map((a) => a.address))
    return [...hosts].slice(0, 2).map((host) => ({ host, port: 443 }))
  } catch {
    return []
  }
}

export class PublicProber implements Prober {
  private readonly timings: ProbeTimings
  private readonly now: () => number

  constructor(private readonly deps: PublicProberDeps = {}) {
    this.timings = { ...DEFAULT_PROBE_TIMINGS, ...deps.timings }
    this.now = deps.now ?? (() => performance.now())
  }

  async verify(url: string, budgetMs: number, signal?: AbortSignal): Promise<boolean> {
    try {
      const target = new URL(url)
      if (target.protocol !== 'https:' || target.username || target.password) return false
      const start = this.now()
      // Even for small budgets, leave time for ordinary DNS if pinning fails.
      const edgeMs = Math.min(this.timings.edgeWaitMaxMs, (budgetMs * 2) / 3)
      const lookupMs = Math.min(this.timings.attemptTimeoutMs, edgeMs)
      const addresses = await within(lookupMs, signal, () =>
        (this.deps.edgeAddresses ?? resolveEdgeAddresses)()
      ).catch(() => [])
      if (addresses.length && (await this.poll(url, addresses, start + edgeMs, signal))) return true
      return await this.poll(url, [undefined], start + budgetMs, signal)
    } catch {
      return false
    }
  }

  private async poll(
    url: string,
    routes: (EdgeAddress | undefined)[],
    end: number,
    signal?: AbortSignal
  ): Promise<boolean> {
    const { attemptTimeoutMs, edgeRetryDelayMs, hostnameRetryDelayMs } = this.timings
    const fetchFor = this.deps.fetchFor ?? createPolicyFetch
    const pinned = routes[0] !== undefined
    let silentRounds = 0
    while (!signal?.aborted && this.now() < end) {
      let answered = false
      for (const connectTo of routes) {
        const remaining = end - this.now()
        if (signal?.aborted || remaining <= 0) return false
        const fetchImpl: typeof fetch = (input, init) =>
          fetchFor({ connectTo, ca: this.deps.ca })(input, init)
        const answer = await probeOnce(fetchImpl, url, Math.min(remaining, attemptTimeoutMs), signal)
        if (answer === 'ours') return !signal?.aborted && this.now() < end
        if (answer === 'foreign') answered = true
      }
      // A Cloudflare error page is evidence that the route works while the
      // registration propagates. Two silent rounds suggest the route is blocked.
      silentRounds = answered ? 0 : silentRounds + 1
      if (pinned && silentRounds >= 2) return false
      const wait = Math.min(end - this.now(), pinned ? edgeRetryDelayMs : hostnameRetryDelayMs)
      if (signal?.aborted || wait <= 0) return false
      if (this.deps.sleep) await this.deps.sleep(wait, signal)
      else await delay(wait, undefined, { signal })
    }
    return false
  }
}
