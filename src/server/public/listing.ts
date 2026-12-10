/**
 * What the server can route to: the OpenAI model list, Muse Code's catalogue, and llama-server's
 * Prometheus metrics for one loaded model.
 *
 * Ported from: src-tauri/src/core/server/proxy.rs (`collect_served_models`, `muse_catalog_entry`,
 * the `/models`, `/muse-code/models` and `/metrics` arms).
 */

import { serdeToString } from '../shims/index.js'
import type { JsonValue } from '../shims/index.js'
import { answer, connectTimeoutMs, header } from './exchange.js'
import type { Exchange } from './exchange.js'
import { readBody, sendUpstream } from './wire.js'
import { EMBEDDING_OWNED_BY } from './embedding.js'
import { findLocalSession, findSelectedLocalSession, routedRemote, selectedRoute } from './forward.js'
import { sessionWindow } from './context-window.js'
import type { LocalTarget } from './types.js'
import type { LocalProvider } from '../../router/index.js'

/**
 * Advertised to Muse Code, which compacts a conversation as it nears the advertised context, when the
 * server does not know a session's real window (`context-window.ts`). These under-estimate on
 * purpose: guessing low costs an earlier compaction, guessing high costs hard overflow errors mid-run.
 */
const MUSE_LOCAL_CONTEXT_LIMIT = 32_768
const MUSE_REMOTE_CONTEXT_LIMIT = 200_000
const MUSE_OUTPUT_LIMIT = 32_768

/** `owned_by` is the label this endpoint has always used, not the provider id. */
const OWNED_BY: Record<LocalProvider, string> = {
  'llamacpp': 'llama.cpp',
  'llamacpp-upstream': 'llama.cpp-upstream',
  'mlx': 'mlx',
  'tensorrt-llm': 'tensorrt-llm',
  'atomic-prism': 'prism-llama.cpp',
  'vllm': 'vllm',
  'sglang': 'sglang',
  'foundry-local': 'foundry-local',
  'litert-lm': 'litert-lm',
  'geniex': 'geniex',
  'fastflowlm': 'fastflowlm',
  'atomic-engine': 'atomic-engine',
  'strata': 'strata',
  'splash': 'splash',
}

/** What a declared session (`LocalTarget.policy`) says about itself, for `/muse-code/models`. */
interface MuseFacts {
  toolCall?: boolean
  context?: number
  output?: number
}

/**
 * Every model a request can reach, each named once by the backend a request for it goes to: a local
 * session is left out when its id is routed elsewhere (a selected remote provider, a remote provider
 * that owns an unselected id, the selected or an earlier local engine), and so is a remote provider's
 * model routed to another provider.
 */
export function servedModels(
  ex: Exchange
): Array<{ id: string; ownedBy: string; muse: MuseFacts; session?: LocalTarget }> {
  const routedLocally = (s: { provider: LocalProvider; modelId: string }): boolean => {
    const selected = selectedRoute(ex, s.modelId)
    if (routedRemote(ex, s.modelId, selected)) return false
    const owner =
      selected?.kind === 'local'
        ? findSelectedLocalSession(ex, s.modelId, selected.provider)?.provider
        : findLocalSession(ex, s.modelId)?.provider
    return owner === s.provider
  }
  const models = ex.deps
    .listLocal()
    .filter(routedLocally)
    .map((s) => ({
      id: s.modelId,
      ownedBy: OWNED_BY[s.provider],
      muse: s.policy
        ? {
            toolCall: s.policy.tools,
            ...(s.policy.contextLength === undefined ? {} : { context: s.policy.contextLength }),
            ...(s.policy.maxOutputTokens === undefined ? {} : { output: s.policy.maxOutputTokens }),
          }
        : {},
      session: s,
    }))
  const remote: Array<{ id: string; ownedBy: string; muse: MuseFacts }> = []
  for (const provider of ex.deps.providers().values()) {
    for (const id of provider.models) {
      if (routedRemote(ex, id, selectedRoute(ex, id))?.provider === provider.provider)
        remote.push({ id, ownedBy: 'remote', muse: {} })
    }
  }
  return [...models, ...remote]
}

/** Each served model with the window its session serves, where that is known. */
async function servedModelsWithWindows(
  ex: Exchange
): Promise<Array<{ id: string; ownedBy: string; muse: MuseFacts; window: number | undefined }>> {
  return Promise.all(
    servedModels(ex).map(async (m) => ({
      ...m,
      window: m.session ? await sessionWindow(ex.deps, m.session) : undefined,
    }))
  )
}

/**
 * The OpenAI model list. A local model whose window is known says so the way llama-server's own list
 * does (`meta.n_ctx`) and as `context_length`, which OpenAI-compatible agents read to size their
 * context and compact before the engine refuses a prompt.
 */
export async function serveModels(ex: Exchange): Promise<void> {
  const data: JsonValue[] = (await servedModelsWithWindows(ex)).map((m) => ({
    id: m.id,
    object: 'model',
    created: 1,
    owned_by: m.ownedBy,
    ...(m.window === undefined ? {} : { context_length: m.window, meta: { n_ctx: m.window } }),
  }))
  // The embedding module's model, while it is turned on: OpenAI clients pick their embedding model from
  // this list. Not in `servedModels`, which also feeds Muse Code's catalogue of chat models.
  const embedding = ex.deps.embedding?.modelId() ?? null
  if (embedding !== null && !data.some((m) => (m as { id: string }).id === embedding))
    data.push({ id: embedding, object: 'model', created: 1, owned_by: EMBEDDING_OWNED_BY })
  answer(ex, 200, serdeToString({ object: 'list', data }), [['Content-Type', 'application/json']])
}

export async function serveMuseCatalog(ex: Exchange): Promise<void> {
  const data = (await servedModelsWithWindows(ex)).map((m) =>
    museCatalogEntry(m.id, m.ownedBy, m.window === undefined ? m.muse : { context: m.window, ...m.muse })
  )
  answer(ex, 200, serdeToString({ object: 'list', data }), [['Content-Type', 'application/json']])
}

/**
 * One row of Muse Code's catalogue. `modalities.input` claims text only and `reasoning` is false,
 * because the server cannot know either per model and the safe answer never sends a text-only model
 * an image or a reasoning parameter. `tool_call` stays true unless the session itself says otherwise:
 * without it Muse has no agent loop, but a session that declares it has no tool-call parser
 * (`tensorrt-llm`) would refuse every agent request, so it says so here too. A session that knows the
 * context and output cap it was started with advertises those instead of the guesses above.
 */
export function museCatalogEntry(modelId: string, ownedBy: string, facts: MuseFacts = {}): JsonValue {
  const context =
    facts.context ?? (ownedBy === 'remote' ? MUSE_REMOTE_CONTEXT_LIMIT : MUSE_LOCAL_CONTEXT_LIMIT)
  return {
    id: modelId,
    object: 'model',
    created: 1,
    owned_by: ownedBy,
    metadata: {
      'muse-code': {
        name: modelId,
        family: ownedBy,
        release_date: '2026-01-01',
        is_hidden: false,
        attachment: false,
        reasoning: false,
        temperature: false,
        tool_call: facts.toolCall ?? true,
        modalities: { input: ['text'], output: ['text'] },
        limit: { context, output: facts.output ?? MUSE_OUTPUT_LIMIT },
        options: { include: [], temperature: 0.9, top_p: 0.9 },
        variants: {},
        description: `${modelId} via Atomic Chat`,
        cost: { input: '0', output: '0', cached: '0', currency: 'USD' },
      },
    },
  }
}

/**
 * `GET /metrics?model=<id>` (or `X-Model`). llama.cpp is the only engine with a Prometheus exporter,
 * so MLX sessions are deliberately not considered. llama-server serves it at its root, not under
 * `/v1`, and behind the session key.
 */
export async function serveMetrics(ex: Exchange): Promise<void> {
  // The query value is taken as sent, not percent-decoded, as the proxy did. An empty `model=` is
  // still "given" and does not fall back to the header.
  const fromQuery = ex.query
    ?.split('&')
    .map((pair) => {
      const eq = pair.indexOf('=')
      return eq < 0 ? undefined : pair.slice(0, eq) === 'model' ? pair.slice(eq + 1) : undefined
    })
    .find((v) => v !== undefined)
  const modelId = fromQuery ?? header(ex.req, 'x-model')
  if (!modelId) {
    answer(ex, 400, "Missing 'model' query parameter (use ?model=<model_id>)")
    return
  }

  const session =
    ex.deps.findLocal('llamacpp', modelId) ??
    ex.deps.findLocal('llamacpp-upstream', modelId) ??
    ex.deps.findLocal('atomic-prism', modelId)
  if (!session) {
    answer(ex, 404, `No running llama.cpp session for model '${modelId}'`)
    return
  }

  const headers: Array<[string, string]> = session.apiKey
    ? [['Authorization', `Bearer ${session.apiKey}`]]
    : []
  try {
    const upstream = await sendUpstream(`http://127.0.0.1:${session.port}/metrics`, {
      method: 'GET',
      headers,
      connectTimeoutMs: connectTimeoutMs(ex),
    })
    const bytes = await readBody(upstream.body).catch(() => Buffer.alloc(0))
    answer(ex, upstream.status, bytes, [
      ['Content-Type', upstream.contentType ?? 'text/plain; version=0.0.4'],
    ])
  } catch (e) {
    answer(ex, 502, `Failed to fetch metrics from llama-server: ${(e as Error).message}`)
  }
}
