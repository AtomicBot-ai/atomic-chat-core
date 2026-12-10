import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { fakeSidecarSpawn } from '../../../test/helpers/fake-sidecar-server.js'
import type { FakeSidecarOptions } from '../../../test/helpers/fake-sidecar-server.js'
import { scriptSpawn } from '../../../test/helpers/script-spawn.js'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import type { TmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { ProcessJournal } from '../../lock/index.js'
import { ModelRegistry } from '../../models/index.js'
import { hostPid } from '../shared/index.js'
import type { GpuClaim } from '../shared/index.js'
import { MlxRuntime } from './runtime.js'
import type { MlxRuntimeOptions } from './runtime.js'
import { classifyFailure, diagnosticTags } from '../../telemetry/index.js'

let data: TmpDataFolder
let journal: ProcessJournal
let registry: ModelRegistry
let events: Array<{ name: string; payload: Record<string, unknown> }>
let argvFile: string
const runtimes: MlxRuntime[] = []

beforeEach(async () => {
  data = await makeTmpDataFolder('atomic-core-mlx-')
  journal = await ProcessJournal.open(data.layout)
  registry = new ModelRegistry(data.layout, 'mlx')
  events = []
  argvFile = join(data.root, 'argv.jsonl')
})
afterEach(async () => {
  await Promise.all(runtimes.splice(0).map((r) => r.shutdown().catch(() => {})))
  await data.cleanup()
})

/** An MLX model as the extension downloads it: weights and config.json beside model.yml. */
async function writeMlxModel(
  id: string,
  config: Record<string, unknown> = { max_position_embeddings: 40960 }
) {
  const dir = join(data.root, 'mlx', 'models', id)
  await mkdir(dir, { recursive: true })
  await writeFile(join(dir, 'model.safetensors'), 'weights')
  await writeFile(join(dir, 'config.json'), JSON.stringify(config))
  await registry.write(id, { model_path: `mlx/models/${id}/model.safetensors`, name: id, size_bytes: 7 })
  return dir
}

function runtime(
  settings: Record<string, unknown> = {},
  fake: Partial<FakeSidecarOptions> = {},
  extra: Partial<MlxRuntimeOptions> = {}
) {
  const r = new MlxRuntime({
    layout: data.layout,
    registry,
    instanceId: 'test-instance',
    resourcesDir: '/resources/bin',
    readSettings: async () => settings,
    journal,
    emit: (name, payload) => events.push({ name, payload: payload as Record<string, unknown> }),
    exists: (path) => path === '/resources/bin/mlx-server' || !path.startsWith('/resources'),
    spawn: fakeSidecarSpawn({ kind: 'mlx', argvFile, ...fake }),
    ...extra,
  })
  runtimes.push(r)
  return r
}

async function argvs(): Promise<string[][]> {
  const text = await readFile(argvFile, 'utf8').catch(() => '')
  return text
    .trim()
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line) as string[])
}

async function waitFor(predicate: () => boolean, timeoutMs = 5000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error('condition not met in time')
    await new Promise((r) => setTimeout(r, 20))
  }
}

describe('MlxRuntime', () => {
  it('starts mlx-server on the model folder with the context capped at the default and no key', async () => {
    const dir = await writeMlxModel('qwen')
    const r = runtime()
    const session = await r.load('qwen')

    expect(session).toMatchObject({ model_id: 'qwen', model_path: dir, api_key: '', is_embedding: false })
    expect(await argvs()).toEqual([
      ['--model', dir, '--host', '127.0.0.1', '--port', String(session.port), '--max-kv-size', '32768'],
    ])
    expect(r.getCtxSize('qwen')).toBe(32768)
    const res = await fetch(`http://127.0.0.1:${session.port}/v1/chat/completions`, {
      method: 'POST',
      body: JSON.stringify({ model: dir, messages: [] }),
    })
    expect(res.status).toBe(200)
    expect(journal.list().map((record) => record.provider)).toEqual(['mlx'])
  })

  it('keeps the session loading after uvicorn starts until /health confirms model readiness', async () => {
    await writeMlxModel('m')
    const probes: Array<{ url: string; sessions: number }> = []
    const r = runtime(
      {},
      {},
      {
        fetch: async (url) => {
          probes.push({ url: String(url), sessions: r.list().length })
          return Response.json({ status: 'healthy', model_ready: probes.length >= 2 })
        },
      }
    )
    const session = await r.load('m')
    const loading = { url: `http://127.0.0.1:${session.port}/health`, sessions: 0 }
    expect(probes).toEqual([loading, loading])
    expect(r.list()).toHaveLength(1)
  })

  it('gives mlx-server the llama.cpp answer cap inside the window, and keeps a cap the user set', async () => {
    await writeMlxModel('long')
    await writeMlxModel('short', { max_position_embeddings: 8192 })
    await writeMlxModel('own')
    const envs: Array<Record<string, string> | undefined> = []
    const spawn = fakeSidecarSpawn({ kind: 'mlx' })
    const load = (id: string, baseEnv: Record<string, string> = {}) =>
      runtime(
        {},
        {},
        {
          baseEnv,
          spawn: (spec, opts) => {
            envs.push(spec.env)
            return spawn(spec, opts)
          },
        }
      ).load(id)
    await load('long')
    await load('short')
    await load('own', { MLX_VLM_MAX_TOKENS: '4096' })
    // Without it mlx-server ends an answer that sends no max_tokens at 2048 tokens (Atomic-Chat#384).
    expect(envs.map((env) => env?.['MLX_VLM_MAX_TOKENS'])).toEqual(['16384', '8192', '4096'])
    expect(envs.map((env) => env?.['MLX_VLM_SINGLE_MODEL'])).toEqual(['1', '1', '1'])
  })

  it('defaults to the largest window half of RAM holds: below 16 GiB at most 32K, never below 16K', async () => {
    const GiB = 2 ** 30
    // 28 layers × 8 KV heads × 128 at 16 bits: 112 KiB a token.
    const shape = {
      max_position_embeddings: 131_072,
      num_hidden_layers: 28,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      head_dim: 128,
    }
    const ctxOn = async (id: string, totalMemoryBytes: number, settings: Record<string, unknown> = {}) => {
      await writeMlxModel(id, shape)
      const r = runtime(settings, {}, { unifiedMemory: async () => ({ totalMemoryBytes }) })
      await r.load(id)
      return r.getCtxSize(id)
    }
    // 8 GiB: half of it less the 1 GiB reserve is 3072 MiB, 28086 tokens — 27904 in steps of 256.
    expect(await ctxOn('m8', 8 * GiB)).toBe(27_904)
    // 16 GiB and up: no 32K cap — 7168 MiB less the small weights, 65280 tokens; 36 GiB holds the
    // trained 131072.
    expect(await ctxOn('m16', 16 * GiB)).toBe(65_280)
    expect(await ctxOn('m36', 36 * GiB)).toBe(131_072)
    // A quantized KV cache (4 bits) fits the whole 32K ceiling on a small Mac.
    expect(await ctxOn('q8', 8 * GiB, { kv_quant_scheme: 'uniform', kv_bits: 4 })).toBe(32_768)
    // 4 GiB: 1024 MiB left, 9362 tokens — the previous 16K default holds as the floor.
    expect(await ctxOn('m4', 4 * GiB)).toBe(16_384)
  })

  it('keeps the previous default when config.json gives no KV shape', async () => {
    const GiB = 2 ** 30
    const shapeless = { max_position_embeddings: 131_072 }
    const ctxOn = async (id: string, totalMemoryBytes: number) => {
      await writeMlxModel(id, shapeless)
      const r = runtime({}, {}, { unifiedMemory: async () => ({ totalMemoryBytes }) })
      await r.load(id)
      return r.getCtxSize(id)
    }
    expect(await ctxOn('shapeless8', 8 * GiB)).toBe(16_384)
    expect(await ctxOn('shapeless36', 36 * GiB)).toBe(32_768)
  })

  it('writes the start line to log before spawning', async () => {
    const dir = await writeMlxModel('qwen')
    const logged: string[] = []
    const r = runtime({}, {}, { log: (level, message) => logged.push(`${level}: ${message}`) })
    const session = await r.load('qwen')

    expect(logged).toContainEqual(
      `info: starting mlx-server for mlx/qwen: --model ${dir} --host 127.0.0.1 --port ${session.port} --max-kv-size 32768`
    )
  })

  // Same regression guard as the llama.cpp runtime's equivalent test: a Windows-style exe path
  // (backslashes, drive letter) must reduce to just the file name in the start line, regardless of
  // which OS actually runs this suite.
  it('reduces a Windows-style executable path to its basename in the start line', async () => {
    const dir = await writeMlxModel('qwen-win')
    const logged: string[] = []
    const r = runtime({}, {}, { log: (level, message) => logged.push(`${level}: ${message}`) })
    const session = await r.load('qwen-win', {
      exePath: 'C:\\Users\\me\\AppData\\Local\\atomic\\bin\\mlx-server.exe',
    })

    expect(logged).toContainEqual(
      `info: starting mlx-server.exe for mlx/qwen-win: --model ${dir} --host 127.0.0.1 --port ${session.port} --max-kv-size 32768`
    )
  })

  it('passes quantization, the drafter and a pinned context from settings and overrides', async () => {
    const dir = await writeMlxModel('gemma', { text_config: { max_position_embeddings: '8192' } })
    const r = runtime({
      kv_quant_scheme: 'turboquant',
      kv_bits: '3.5',
      mtp_enabled: true,
      mtp_block_size: '4',
    })
    const session = await r.load('gemma', { overrides: { ctx_size: 32768, draft_model_path: '/drafts/mtp' } })
    expect((await argvs())[0]).toEqual([
      '--model',
      dir,
      '--host',
      '127.0.0.1',
      '--port',
      String(session.port),
      '--max-kv-size',
      '8192',
      '--draft-model',
      '/drafts/mtp',
      '--draft-kind',
      'mtp',
      '--draft-block-size',
      '4',
      '--kv-bits',
      '3.5',
      '--kv-quant-scheme',
      'turboquant',
    ])
  })

  it('restores a switched-on drafter already on disk, and loads without one otherwise', async () => {
    await writeMlxModel('mlx-community/gemma-4-e4b-it-bf16')
    const draftDir = join(data.root, 'mlx', 'draft-models', 'found', 'drafter')
    const resolved: string[] = []
    const r = runtime(
      { mtp_enabled: true },
      {},
      {
        resolveDraft: async (kind, modelId) => {
          resolved.push(`${kind} ${modelId}`)
          return resolved.length === 1 ? draftDir : undefined
        },
      }
    )
    await r.load('mlx-community/gemma-4-e4b-it-bf16')
    expect((await argvs())[0]).toContain(draftDir)
    await r.unload('mlx-community/gemma-4-e4b-it-bf16')
    await r.load('mlx-community/gemma-4-e4b-it-bf16')
    expect((await argvs())[1]).not.toContain('--draft-model')
    expect(resolved).toEqual([
      'mtp mlx-community/gemma-4-e4b-it-bf16',
      'mtp mlx-community/gemma-4-e4b-it-bf16',
    ])
    expect(
      events.some(
        (e) => e.name === 'core:log' && String(e.payload['msg']).includes('loading without drafter')
      )
    ).toBe(true)
  })

  it('finds a drafter on disk through the registries by default', async () => {
    const r = runtime()
    const local = (
      r as unknown as { localDraft: (kind: string, id: string) => Promise<string | undefined> }
    ).localDraft.bind(r)
    expect(await local('mtp', 'not-a-known-model')).toBeUndefined()
    expect(await local('eagle3', 'not-a-known-model')).toBeUndefined()
    expect(await local('dflash', 'not-a-known-model')).toBeUndefined()
  })

  it('unloads other models first unless told not to, and keeps them for an embedding load', async () => {
    await writeMlxModel('a')
    await writeMlxModel('b')
    await writeMlxModel('c')
    const r = runtime()
    await r.load('a')
    await r.load('b')
    expect(r.getLoadedModels()).toEqual(['b'])
    await r.load('c', { bypassAutoUnload: true })
    expect(r.getLoadedModels().sort()).toEqual(['b', 'c'])
    const keep = runtime({ auto_unload: false })
    await writeMlxModel('d')
    await keep.load('d')
    await keep.load('a', { isEmbedding: true })
    expect(keep.getLoadedModels().sort()).toEqual(['a', 'd'])
  })

  it('grows the context up the ladder, keeping the drafter, and stops at the trained maximum', async () => {
    await writeMlxModel('small', { max_position_embeddings: 32768 })
    const r = runtime({}, { minCtx: 30000 })
    await r.load('small', { overrides: { ctx_size: 4096, draft_model_path: '/d', dflash_enabled: true } })
    const grown = await r.autoIncreaseCtx('small', 'error')
    expect(grown).toMatchObject({ ok: true, new_ctx_len: 8192 })
    expect((await argvs())[1]).toEqual(
      expect.arrayContaining(['--max-kv-size', '8192', '--draft-model', '/d'])
    )
    expect(events.find((e) => e.name === 'session:ctx-increased')?.payload).toEqual({
      provider: 'mlx',
      modelId: 'small',
      oldCtx: 4096,
      newCtx: 8192,
      reason: 'error',
    })
    expect(await r.autoIncreaseCtx('small')).toMatchObject({ ok: true, new_ctx_len: 32768 })
    expect(await r.autoIncreaseCtx('small')).toEqual({
      ok: false,
      reason: 'at_max',
      current_ctx_len: 32768,
      max_ctx_len: 32768,
    })
    expect(await r.autoIncreaseCtx('missing')).toEqual({ ok: false, reason: 'not-loaded' })
    const recreated = await r.recreateSession('small')
    expect(recreated.ok && r.getCtxSize('small')).toBe(32768)
    expect(await r.recreateSession('missing')).toEqual({ ok: false, reason: 'not-loaded' })
  })

  it('reports an unknown trained context as at_max only once the ladder is exhausted', async () => {
    await writeMlxModel('nocfg', {})
    const r = runtime()
    await r.load('nocfg')
    expect(r.getCtxSize('nocfg')).toBe(4096)
    expect(await r.autoIncreaseCtx('nocfg')).toMatchObject({ ok: true, new_ctx_len: 8192 })
  })

  it('explains a missing binary, a missing model file and an unknown model', async () => {
    await writeMlxModel('m')
    await expect(runtime({}, {}, { resourcesDir: undefined }).load('m')).rejects.toMatchObject({
      code: 'BINARY_NOT_FOUND',
    })
    const binary = join('/resources/bin', 'mlx-server')
    // Spec `engine-builds`: the error names installing the engine, not a path inside the app.
    const missing = await runtime({}, {}, { exists: () => false })
      .load('m')
      .then(
        () => ({ code: '', message: '' }),
        (e: unknown) => e as { code: string; message: string }
      )
    expect(missing).toMatchObject({
      code: 'BINARY_NOT_FOUND',
      message: expect.stringMatching(/MLX is not installed/),
    })
    expect(missing.message).toMatch(/install the MLX engine/i)
    expect(missing.message).not.toContain('/resources')
    await expect(runtime({}, {}, { exists: (path) => path === binary }).load('m')).rejects.toMatchObject({
      code: 'MODEL_FILE_NOT_FOUND',
      message: expect.stringContaining('Model file not found at: '),
    })
    await expect(runtime().load('nope')).rejects.toMatchObject({ code: 'MODEL_NOT_FOUND' })
  })

  it.each([
    { source: 'unresolved', resourcesDir: undefined, resolved: undefined, explicit: undefined },
    { source: 'resources', resourcesDir: '/private/resources', resolved: undefined, explicit: undefined },
    {
      source: 'resolved',
      resourcesDir: undefined,
      resolved: '/private/installed/mlx-server',
      explicit: undefined,
    },
    {
      source: 'explicit',
      resourcesDir: undefined,
      resolved: undefined,
      explicit: '/private/override/mlx-server',
    },
  ])('records the $source binary lookup without exposing a path', async (lookup) => {
    await writeMlxModel('m')
    const error = await runtime(
      {},
      {},
      {
        resourcesDir: lookup.resourcesDir,
        resolveBinary: async () => lookup.resolved,
        exists: () => false,
      }
    )
      .load('m', lookup.explicit ? { exePath: lookup.explicit } : {})
      .catch((e: unknown) => e)
    const tags = diagnosticTags(error, classifyFailure(error, { component: 'runtime', operation: 'load' }))
    expect(tags).toMatchObject({
      operation_detail:
        lookup.source === 'unresolved' ? 'mlx_binary_unresolved' : `mlx_${lookup.source}_binary_missing`,
      failure_stage: 'validate',
      failure_category: 'operational',
    })
    expect(JSON.stringify(tags)).not.toContain('/private')
  })

  it('starts the build the resolver names, asking again on every load', async () => {
    await writeMlxModel('m')
    const exes: string[] = []
    const spawn = fakeSidecarSpawn({ kind: 'mlx' })
    const names = ['/data/mlx/backends/a/macos-arm64/mlx-server', '/resources/bin/mlx-server']
    const r = runtime(
      {},
      {},
      {
        resolveBinary: async () => names.shift(),
        spawn: (spec, opts) => {
          exes.push(spec.exe)
          return spawn(spec, opts)
        },
      }
    )
    await r.load('m')
    await r.unload('m')
    await r.load('m')
    expect(exes).toEqual(['/data/mlx/backends/a/macos-arm64/mlx-server', '/resources/bin/mlx-server'])
    // Nothing left to resolve and nothing in the resources folder: not installed.
    await r.unload('m')
    await expect(
      runtime({}, {}, { resolveBinary: async () => undefined, resourcesDir: undefined }).load('m')
    ).rejects.toMatchObject({
      code: 'BINARY_NOT_FOUND',
      message: expect.stringMatching(/MLX is not installed/),
    })
  })

  it('lends the engine-builds module its load queue, the builds sessions run from, and an activation that unloads the others', async () => {
    await writeMlxModel('a')
    await writeMlxModel('b')
    const r = runtime({ auto_unload: false })
    const host = r.engineHost()
    await r.load('a')
    await r.load('b', { exePath: '/data/mlx/backends/t/macos-arm64/mlx-server' })
    // The resources path is joined with the platform's separator (`\\resources\\bin` on Windows).
    expect((await host.inUse()).sort()).toEqual(
      ['/data/mlx/backends/t/macos-arm64', dirname(join('/resources/bin', 'mlx-server'))].sort()
    )

    // A load asked for while the host holds the queue starts only after it.
    const order: string[] = []
    let release!: () => void
    const held = host.exclusive(async () => {
      order.push('exclusive')
      await new Promise<void>((resolve) => (release = resolve))
      order.push('released')
    })
    await waitFor(() => order.length === 1)
    await writeMlxModel('c')
    const loading = r.load('c').then(() => order.push('loaded c'))
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(order).toEqual(['exclusive'])
    release()
    await held
    await loading
    expect(order).toEqual(['exclusive', 'released', 'loaded c'])

    await host.exclusive(() => host.activate('/data/mlx/backends/t/macos-arm64', false))
    expect(r.getLoadedModels()).toEqual(['b'])
  })

  it('classifies a crash during load and a server that never comes up', async () => {
    await writeMlxModel('m')
    await expect(runtime({}, { mode: 'oom' }).load('m')).rejects.toMatchObject({ code: 'OUT_OF_MEMORY' })
    await expect(runtime({}, { mode: 'exit-clean' }).load('m')).rejects.toMatchObject({
      code: 'MLX_PROCESS_ERROR',
    })
    await expect(runtime({ timeout: '0.3' }, { mode: 'hang' }).load('m')).rejects.toMatchObject({
      code: 'MODEL_LOAD_TIMED_OUT',
      message: 'The MLX model took too long to load and timed out.',
      details: expect.stringContaining('Timeout: 0.3s'),
    })
  })

  it('kills a server that is still coming up when the user cancels, and keeps the models that were loaded', async () => {
    await writeMlxModel('resident')
    await writeMlxModel('huge')
    const r = runtime({ auto_unload: false })
    await r.load('resident')
    const hanging = new MlxRuntime({
      layout: data.layout,
      registry,
      instanceId: 'test-instance',
      resourcesDir: '/resources/bin',
      readSettings: async () => ({ auto_unload: false }),
      journal,
      emit: (name, payload) => events.push({ name, payload: payload as Record<string, unknown> }),
      exists: (path) => path === '/resources/bin/mlx-server' || !path.startsWith('/resources'),
      spawn: fakeSidecarSpawn({ kind: 'mlx', mode: 'hang', argvFile }),
    })
    runtimes.push(hanging)
    const before = (await argvs()).length
    const cancel = new AbortController()
    const load = hanging.load('huge', { signal: cancel.signal })
    // The fake records its argv on startup: a new line means the child is running.
    while ((await argvs()).length === before) await new Promise((resolve) => setTimeout(resolve, 10))
    expect(hanging.isLoading('huge')).toBe(true)

    cancel.abort()
    await expect(load).rejects.toMatchObject({
      code: 'MODEL_LOAD_CANCELLED',
      message: 'The model load was cancelled.',
    })
    expect(hanging.list()).toEqual([])
    expect(hanging.isLoading('huge')).toBe(false)
    expect(journal.list().map((entry) => entry.model_id)).toEqual(['resident'])
    expect(events.filter((e) => e.name === 'session:started').map((e) => e.payload['model_id'])).toEqual([
      'resident',
    ])
  })

  it('does not unload anything for a load that was cancelled before it started', async () => {
    await writeMlxModel('resident')
    await writeMlxModel('never')
    const r = runtime()
    await r.load('resident')
    await expect(r.load('never', { signal: AbortSignal.abort() })).rejects.toMatchObject({
      code: 'MODEL_LOAD_CANCELLED',
    })
    // Auto-unload is on by default; a cancelled load must not have evicted the resident model.
    expect(r.getLoadedModels()).toEqual(['resident'])
  })

  it('heals a mis-named first shard before loading', async () => {
    const dir = await writeMlxModel('sharded')
    await writeFile(
      join(dir, 'model.safetensors.index.json'),
      JSON.stringify({
        weight_map: { a: 'model-00001-of-00002.safetensors', b: 'model-00002-of-00002.safetensors' },
      })
    )
    await writeFile(join(dir, 'model-00002-of-00002.safetensors'), 'w2')
    await runtime().load('sharded')
    expect((await registry.read('sharded')).model_path).toBe(
      'mlx/models/sharded/model-00001-of-00002.safetensors'
    )
  })

  // Windows has no signals: a killed process there exits with code 1 and no signal to name.
  it.skipIf(process.platform === 'win32')(
    'drops a session whose server died, with the external-kill diagnosis',
    async () => {
      await writeMlxModel('m')
      const r = runtime()
      const session = await r.load('m')
      process.kill(hostPid(session), 'SIGKILL')
      await expect.poll(() => r.list().length).toBe(0)
      await expect
        .poll(() => events.find((e) => e.name === 'session:died')?.payload['message'])
        .toBe('MLX server terminated by signal SIGKILL — an external process killed it.')
    }
  )

  it('writes a log file and relays lines when verbose', async () => {
    await writeMlxModel('m')
    const logPath = join(data.root, 'logs', 'mlx.log')
    await runtime().load('m', { logPath, verbose: true })
    expect(await readFile(logPath, 'utf8')).toContain('Uvicorn running on')
    expect(events.some((e) => e.name === 'core:log' && String(e.payload['msg']).startsWith('[mlx/m]'))).toBe(
      true
    )
  })

  it('relays every line to backendOutput before and after readiness, in addition to logPath and verbose', async () => {
    await writeMlxModel('m')
    const logPath = join(data.root, 'logs', 'mlx.log')
    const received: Array<{ provider: string; model: string; stream: string; line: string }> = []
    const script = [
      "console.error('Loading model')",
      "console.error('INFO:     Uvicorn running on http://127.0.0.1:1 (Press CTRL+C to quit)')",
      `require('node:fs').watchFile(${JSON.stringify(join(data.root, 'emit-late-line'))}, { interval: 20 }, (stat) => {
        if (stat.size > 0) console.log('INFO:     127.0.0.1:50000 - POST /v1/chat/completions 200 OK')
      })`,
      'setInterval(() => {}, 1000)',
    ].join('; ')
    const r = runtime(
      {},
      {},
      {
        fetch: async () => Response.json({ status: 'healthy' }),
        backendOutput: (line) => received.push(line),
        spawn: scriptSpawn(script),
      }
    )

    await r.load('m', { logPath, verbose: true })
    await writeFile(join(data.root, 'emit-late-line'), 'ready')
    await waitFor(() => received.length === 3)

    const tagged = { provider: 'mlx', model: 'm' }
    expect(received).toEqual([
      { ...tagged, stream: 'stderr', line: 'Loading model' },
      {
        ...tagged,
        stream: 'stderr',
        line: 'INFO:     Uvicorn running on http://127.0.0.1:1 (Press CTRL+C to quit)',
      },
      { ...tagged, stream: 'stdout', line: 'INFO:     127.0.0.1:50000 - POST /v1/chat/completions 200 OK' },
    ])
    // In addition to logPath and verbose, never instead of them: both get the late line too.
    await waitFor(() => readFileSync(logPath, 'utf8').includes('[stdout] INFO:     127.0.0.1:50000'))
    expect(events).toContainEqual({
      name: 'core:log',
      payload: {
        level: 'debug',
        msg: '[mlx/m][stdout] INFO:     127.0.0.1:50000 - POST /v1/chat/completions 200 OK',
      },
    })
  })

  it('loads despite a backendOutput sink that throws, and warns about it once', async () => {
    const dir = await writeMlxModel('m')
    const logged: string[] = []
    const r = runtime(
      {},
      {},
      {
        backendOutput: () => {
          throw new Error('sink boom')
        },
        log: (level, message) => logged.push(`${level}: ${message}`),
      }
    )
    const session = await r.load('m')
    expect(logged).toEqual([
      `info: starting mlx-server for mlx/m: --model ${dir} --host 127.0.0.1 --port ${session.port} --max-kv-size 32768`,
      'warn: backendOutput sink threw: sink boom; further sink errors for this session are ignored',
    ])
  })

  it('delivers every line printed before a crash during load to backendOutput', async () => {
    const dir = await writeMlxModel('m')
    const received: Array<{ provider: string; model: string; stream: string; line: string }> = []
    const r = runtime({}, { mode: 'oom' }, { backendOutput: (line) => received.push(line) })
    await expect(r.load('m')).rejects.toMatchObject({ code: 'OUT_OF_MEMORY' })

    const tagged = { provider: 'mlx', model: 'm', stream: 'stderr' }
    expect(received).toEqual([
      { ...tagged, line: `Loading model from ${dir}` },
      { ...tagged, line: expect.stringContaining('[metal::malloc] Attempting to allocate') },
    ])
  })
})

describe('MlxRuntime: GPU residency', () => {
  it('asks core for every GPU before it spawns, and holds them as loading, then ready', async () => {
    await writeMlxModel('qwen')
    const order: string[] = []
    const claims: Array<{ claim: GpuClaim; signal: AbortSignal | undefined }> = []
    const base = fakeSidecarSpawn({ kind: 'mlx', argvFile })
    const r = runtime(
      {},
      {},
      {
        claimGpu: async (claim, signal) => {
          order.push('claim')
          claims.push({ claim, signal })
          expect(r.gpuOccupancy()).toEqual([])
        },
        spawn: async (spec, opts) => {
          order.push('spawn')
          expect(r.gpuOccupancy()).toEqual([
            { model_id: 'qwen', cards: 'all', auxiliary: false, state: 'loading' },
          ])
          return base(spec, opts)
        },
      }
    )
    const controller = new AbortController()
    await r.load('qwen', { signal: controller.signal })
    expect(order).toEqual(['claim', 'spawn'])
    expect(claims).toEqual([
      { claim: { model_id: 'qwen', cards: 'all', auxiliary: false }, signal: controller.signal },
    ])
    expect(r.gpuOccupancy()).toEqual([{ model_id: 'qwen', cards: 'all', auxiliary: false, state: 'ready' }])
  })

  it('keeps a session it is stopping on the GPU as stopping until its process has exited', async () => {
    await writeMlxModel('qwen')
    let release!: () => void
    const gate = new Promise<void>((resolve) => (release = resolve))
    const base = fakeSidecarSpawn({ kind: 'mlx', argvFile })
    const r = runtime(
      {},
      {},
      {
        spawn: async (spec, opts) => {
          const started = await base(spec, opts)
          const terminate = started.process.terminate
          started.process.terminate = async (graceMs) => {
            await gate
            return terminate(graceMs)
          }
          return started
        },
      }
    )
    const session = await r.load('qwen')
    const unloading = r.unload('qwen')
    await new Promise((resolve) => setImmediate(resolve))
    expect(r.gpuOccupancy()).toEqual([
      { model_id: 'qwen', cards: 'all', auxiliary: false, state: 'stopping' },
    ])
    release()
    expect(await unloading).toEqual({ success: true })
    expect(r.gpuOccupancy()).toEqual([])
    expect(session.pid).toBeGreaterThan(0)
  })

  it('reports an embedding session as auxiliary, and starts nothing when core refuses the GPU', async () => {
    await writeMlxModel('emb')
    await writeMlxModel('chat')
    // MLX's own auto-unload is off: what is under test is only what residency is told.
    const r = runtime(
      { auto_unload: false },
      {},
      {
        claimGpu: async (claim) => {
          if (!claim.auxiliary) throw new Error('GPU_BUSY')
        },
      }
    )
    await r.load('emb', { isEmbedding: true })
    await expect(r.load('chat')).rejects.toThrow('GPU_BUSY')
    expect(r.gpuOccupancy()).toEqual([{ model_id: 'emb', cards: 'all', auxiliary: true, state: 'ready' }])
    expect(await argvs()).toHaveLength(1)
  })
})
