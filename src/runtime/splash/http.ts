import { AtomicCoreError } from '../../contracts/index.js'
import { generateGatewayKey, startManagedGateway } from '../managed-text/index.js'
import type { SessionRoutePolicy } from '../shared/index.js'
import { contextLengthExceededError } from '../../server/public/errors.js'

interface Identity {
  pid: number
  model: string
  port: number
  apiKey: string
  instanceId?: string
}

export interface SplashReady {
  instanceId: string
  contextLength: number
  vision: boolean
  reasoning: boolean
  tools: boolean
  structuredOutput: boolean
  trainedContext?: number
  contextBound?: 'model' | 'memory' | 'disk'
  metalBytes?: number
  parallelRequests?: number
}

export interface SplashServeProgress {
  phase: 'starting' | 'loading' | 'warming' | 'ready' | 'recovering' | 'failed'
  completed?: number
  total?: number
  failure?: string
}

const positive = (n: unknown): n is number => typeof n === 'number' && Number.isSafeInteger(n) && n > 0
const object = (value: unknown) => value !== null && typeof value === 'object' && !Array.isArray(value)

export function splashServeProgress(raw: unknown, pid: number): SplashServeProgress | null {
  const value = raw as {
    pid?: number
    phase?: string
    warmup?: { steps_done?: number; steps?: number }
    failure?: { kind?: string }
  } | null
  if (value?.pid !== pid) return null
  switch (value.phase) {
    case 'starting':
    case 'loading':
    case 'recovering':
    case 'ready':
      return { phase: value.phase }
    case 'warming': {
      const completed = value.warmup?.steps_done,
        total = value.warmup?.steps
      return positive(total) && (completed === 0 || positive(completed)) && completed <= total
        ? { phase: 'warming', completed, total }
        : { phase: 'warming' }
    }
    case 'failed': {
      const kind = value.failure?.kind
      return typeof kind === 'string' && /^[a-z][a-z0-9_]{0,40}$/.test(kind)
        ? { phase: 'failed', failure: kind }
        : { phase: 'failed' }
    }
    default:
      return null
  }
}

/** The launcher record is progress. Ready still requires HTTP and the identity of this launch. */
export async function splashReady(
  identity: Identity,
  signal: AbortSignal,
  fetcher: typeof fetch = fetch
): Promise<SplashReady | null> {
  const base = `http://127.0.0.1:${identity.port}`
  const options = {
    headers: { authorization: `Bearer ${identity.apiKey}` },
    redirect: 'error' as const,
    signal: AbortSignal.any([signal, AbortSignal.timeout(6000)]),
  }
  try {
    const response = await fetcher(base + '/ready', options)
    await response.body?.cancel()
    if (!response.ok) return null
    const status = await fetcher(base + '/status', options)
    if (!status.ok) {
      await status.body?.cancel()
      return null
    }
    const raw = (await status.json()) as {
      instance?: {
        id?: string
        model?: string
        pid?: number
        host?: string
        port?: number
      }
      capabilities?: { max_context_tokens?: number }
      vision?: boolean
      reasoning_switch?: boolean
      tool_calls?: unknown
      structured_output?: unknown
      memory_actual?: { current_bytes?: number }
      memory_plan?: {
        budget?: {
          concurrent_requests?: number
          context_bounds?: { window?: number; bound?: 'model' | 'memory' | 'disk' }
        }
      }
    } | null
    const instance = raw?.instance
    const contextLength = raw?.capabilities?.max_context_tokens
    if (
      !instance ||
      typeof instance.id !== 'string' ||
      !/^[a-f0-9]{24}$/.test(instance.id) ||
      instance.pid !== identity.pid ||
      instance.model !== identity.model ||
      instance.host !== '127.0.0.1' ||
      instance.port !== identity.port ||
      (identity.instanceId !== undefined && instance.id !== identity.instanceId) ||
      !positive(contextLength)
    )
      return null
    const budget = raw?.memory_plan?.budget
    const cap = budget?.context_bounds
    const bound = cap?.bound
    const metal = raw?.memory_actual?.current_bytes
    return {
      instanceId: instance.id,
      contextLength,
      vision: raw?.vision === true,
      reasoning: raw?.reasoning_switch === true,
      tools: object(raw?.tool_calls),
      structuredOutput: object(raw?.structured_output),
      ...(positive(cap?.window) && { trainedContext: cap.window }),
      ...((bound === 'model' || bound === 'memory' || bound === 'disk') && { contextBound: bound }),
      ...(positive(metal) && { metalBytes: metal }),
      ...(positive(budget?.concurrent_requests) && { parallelRequests: budget.concurrent_requests }),
    }
  } catch {
    return null
  }
}

const chat = { method: 'POST', path: '/v1/chat/completions' }
const routes = [chat, { method: 'GET', path: '/v1/models' }]

export function splashRoutePolicy(facts: SplashReady): SessionRoutePolicy {
  return {
    routes,
    tools: facts.tools,
    structuredOutput: facts.structuredOutput,
    contextLength: facts.contextLength,
    mapError: contextLengthExceededError,
  }
}

export async function splashGateway(
  upstream: { port: number; apiKey: string; launchModel?: string; servedModel?: string },
  allowedHosts: string[],
  available: () => SplashReady | undefined
) {
  const apiKey = generateGatewayKey()
  const gateway = await startManagedGateway({
    apiKey,
    allowedHosts,
    trackTransportDisconnect: true,
    routes,
    upstream: { host: '127.0.0.1', port: upstream.port, apiKey: upstream.apiKey },
    rewritableRoutes: [chat],
    rewriteRequestBody(_route, value) {
      const ready = available()
      if (!ready) throw new AtomicCoreError('MODEL_NOT_LOADED', 'Splash is recovering.')
      const request = value as {
        model?: unknown
        tools?: unknown
        response_format?: { type?: string }
        messages?: unknown
      } | null
      if (!request || !object(request))
        throw new AtomicCoreError('INVALID_ARGUMENT', 'Splash requires a chat request object.')
      if (!ready.tools && request?.tools !== undefined)
        throw new AtomicCoreError('INVALID_ARGUMENT', 'The Splash session has no tool support.')
      if (
        !ready.structuredOutput &&
        request?.response_format?.type &&
        request.response_format.type !== 'text'
      )
        throw new AtomicCoreError('INVALID_ARGUMENT', 'The Splash session has no structured output support.')
      if (
        !ready.vision &&
        Array.isArray(request?.messages) &&
        request.messages.some(
          (message) =>
            Array.isArray(message?.content) &&
            message.content.some(
              (part: { type?: string } | null) => part?.type === 'image_url' || part?.type === 'input_image'
            )
        )
      )
        throw new AtomicCoreError('INVALID_ARGUMENT', 'The Splash session is text-only.')
      return upstream.servedModel && request.model === upstream.launchModel
        ? { ...request, model: upstream.servedModel }
        : request
    },
  })
  return { port: gateway.port, apiKey, close: gateway.close }
}
