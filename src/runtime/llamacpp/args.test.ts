import { describe, expect, it } from 'vitest'
import { AtomicCoreError } from '../../contracts/index.js'
import type { LlamacppConfig } from '../../contracts/index.js'
import { REASONING_BUDGET_MESSAGE } from './generation-limits.js'
import {
  CACHE_RAM_MIN_BUILD,
  REASONING_BUDGET_TOKENS_MIN_BUILD,
  buildLlamaArgs,
  fitCtxText,
  fitCtxTokens,
  isTurboquantVersion,
  parseBuildNumber,
  parsePrismBuildNumber,
  parseExtraArgs,
  parseVersionBackend,
  planLlamaArgs,
  resolveFitCtx,
  withLlamacppDefaults,
} from './args.js'

const base = (): LlamacppConfig =>
  withLlamacppDefaults({
    version_backend: 'v1.0/standard',
    auto_unload: false,
    timeout: 120,
    llamacpp_env: '',
    fit: false,
    fit_ctx: '',
    fit_target: '',
    chat_template: '',
    n_gpu_layers: 100,
    offload_mmproj: true,
    cpu_moe: false,
    n_cpu_moe: 0,
    override_tensor_buffer_t: '',
    ctx_size: 2048,
    threads: 0,
    threads_batch: 0,
    n_predict: 0,
    batch_size: 0,
    ubatch_size: 0,
    device: '',
    split_mode: 'layer',
    main_gpu: 0,
    flash_attn: 'auto',
    cont_batching: false,
    no_mmap: false,
    mlock: false,
    no_kv_offload: false,
    cache_type_k: 'f16',
    cache_type_v: 'f16',
    defrag_thold: 0.1,
    rope_scaling: 'none',
    rope_scale: 1.0,
    rope_freq_base: 0.0,
    rope_freq_scale: 1.0,
    ctx_shift: false,
  })

const input = {
  provider: 'llamacpp-upstream' as const,
  isEmbedding: false,
  modelId: 'm',
  modelPath: '/p',
  port: 8080,
}

describe('argument-type guard', () => {
  it('treats a missing string field as absent instead of emitting the word "null"', () => {
    const argv = planLlamaArgs({ ...base(), override_tensor_buffer_t: null as unknown as string }, input).argv
    expect(argv).not.toContain('--override-tensor')
    expect(argv.every((a) => typeof a === 'string')).toBe(true)
  })

  it('refuses a value that is neither absent nor a string, instead of spawning with it', () => {
    // Rust's types made this impossible; the port has to check, or llama.cpp receives "123".
    try {
      planLlamaArgs({ ...base(), device: 123 as unknown as string }, input)
      throw new Error('expected a rejection')
    } catch (e) {
      expect((e as AtomicCoreError).code).toBe('INVALID_ARGUMENT')
      expect((e as AtomicCoreError).details).toContain('--device')
    }
  })

  it('fills the per-model string fields the app carries outside its settings file', () => {
    const filled = withLlamacppDefaults({
      ...base(),
      chat_template: undefined,
      override_tensor_buffer_t: undefined,
    } as never)
    expect(filled.chat_template).toBe('')
    expect(filled.override_tensor_buffer_t).toBe('')
    expect(planLlamaArgs(filled, input).argv).not.toContain('--override-tensor')
    expect(planLlamaArgs(filled, input).argv).not.toContain('--chat-template')
  })
})

describe('parseVersionBackend', () => {
  it.each([
    ['b6325/macos-arm64', 'b6325', 'macos-arm64'],
    [' b6325 / macos-arm64 ', 'b6325', 'macos-arm64'],
    ['﻿b6325/macos-arm64', 'b6325', 'macos-arm64'],
    ['b1/a/b', 'b1', 'a/b'],
  ])('%s → %s + %s', (raw, version, backend) => {
    expect(parseVersionBackend(raw)).toEqual({ version, backend })
  })
  it('throws INVALID_ARGUMENT without a slash', () => {
    expect(() => parseVersionBackend('b1234')).toThrowError(AtomicCoreError)
    try {
      parseVersionBackend('b1234')
    } catch (e) {
      expect((e as AtomicCoreError).code).toBe('INVALID_ARGUMENT')
      expect((e as AtomicCoreError).details).toBe('Invalid version_backend format')
    }
  })
})

describe('parseBuildNumber / isTurboquantVersion', () => {
  it.each([
    ['b6325', 6325],
    ['b10018-1.3.0', 10018],
    ['v1.0', undefined],
    ['turboquant-abc', undefined],
    ['b', undefined],
    ['bx1', undefined],
  ])('parseBuildNumber(%s) = %s', (v, n) => expect(parseBuildNumber(v)).toBe(n))
  it.each([
    ['turboquant-macos-arm64-abc', true],
    ['b10018-1.3.0', true],
    ['b10018-1.3', false],
    ['b10018-1.3.0.1', false],
    ['b10018', false],
    ['bx-1.0.0', false],
    ['v1.0', false],
  ])('isTurboquantVersion(%s) = %s', (v, ok) => expect(isTurboquantVersion(v)).toBe(ok))
})

describe('parseExtraArgs', () => {
  it.each([
    ['', []],
    ['   ', []],
    ['--a b', ['--a', 'b']],
    ['--a "b c"', ['--a', 'b c']],
    ["--a 'b c'", ['--a', 'b c']],
    ['a\\ b', ['a b']],
    ['"a\\"b"', ['a"b']],
    ['"a\\\\b"', ['a\\b']],
    ['"a\\nb"', ['a\\nb']],
    ['""', ['']],
    ['\'x\'"y"', ['xy']],
    ['a\\b', ['a\\b']],
  ])('%j → %j', (raw, expected) => expect(parseExtraArgs(raw)).toEqual(expected))
  it('throws on an unterminated quote', () => {
    expect(() => parseExtraArgs('--a "b')).toThrow('unterminated " quote')
    expect(() => parseExtraArgs("'b")).toThrow("unterminated ' quote")
  })
})

describe('planLlamaArgs', () => {
  it('emits the basic required arguments in order', () => {
    expect(buildLlamaArgs(base(), input)).toEqual([
      '--no-webui',
      '--jinja',
      '-m',
      '/p',
      '-a',
      'm',
      '--port',
      '8080',
      '-ngl',
      '-1',
      '--no-cont-batching',
      '--parallel',
      '1',
      '-kvu',
      '--ctx-size',
      '2048',
      '--fit',
      'off',
    ])
  })

  it('records warnings for skipped gates and sanitised values', () => {
    const cfg = {
      ...base(),
      version_backend: 'b9179/macos-arm64',
      mtp: true,
      cache_type_k: 'turbo3',
      flash_attn: 'on' as const,
    }
    const plan = planLlamaArgs(cfg, input)
    expect(plan.warnings.some((w) => w.includes('predates upstream MTP merge'))).toBe(true)
    expect(plan.warnings.some((w) => w.includes("Cache type 'turbo3'"))).toBe(true)
    expect(plan.argv).toContain('q8_0')
  })

  it('allows turbo* cache types only for the llamacpp provider on a fork tag', () => {
    const cfg = {
      ...base(),
      version_backend: 'b10018-1.3.0/macos-arm64',
      flash_attn: 'on' as const,
      cache_type_k: 'turbo3',
    }
    expect(buildLlamaArgs(cfg, { ...input, provider: 'llamacpp' })).toContain('turbo3')
    expect(buildLlamaArgs(cfg, { ...input, provider: 'llamacpp-upstream' })).not.toContain('turbo3')
    expect(
      buildLlamaArgs({ ...cfg, version_backend: 'b10405/macos-arm64' }, { ...input, provider: 'llamacpp' })
    ).not.toContain('turbo3')
  })

  describe('model loading mode', () => {
    const loadArgs = (version_backend: string, no_mmap: boolean, mlock: boolean) => {
      const argv = buildLlamaArgs({ ...base(), version_backend, no_mmap, mlock }, input)
      const at = argv.indexOf('--load-mode')
      return {
        loadMode: at >= 0 ? argv[at + 1] : undefined,
        legacy: argv.filter((a) => a === '--no-mmap' || a === '--mlock'),
      }
    }

    it.each([
      [true, false, 'none'],
      [false, true, 'mmap+mlock'],
      [true, true, 'mlock'],
    ])('no_mmap=%s mlock=%s → --load-mode %s from b10875 on', (noMmap, mlock, mode) => {
      expect(loadArgs('b10875/macos-arm64', noMmap, mlock)).toEqual({ loadMode: mode, legacy: [] })
      expect(loadArgs('b11344/win-cuda-13-arm64', noMmap, mlock)).toEqual({ loadMode: mode, legacy: [] })
    })

    it('leaves the default loading mode alone when neither is set', () => {
      expect(loadArgs('b11344/macos-arm64', false, false)).toEqual({ loadMode: undefined, legacy: [] })
    })

    it('keeps the removed flags for builds that still accept them', () => {
      expect(loadArgs('b10874/macos-arm64', true, true)).toEqual({
        loadMode: undefined,
        legacy: ['--no-mmap', '--mlock'],
      })
      // TurboQuant's fork is based on b10269.
      expect(loadArgs('b10269-1.7.0/macos-arm64', true, false).legacy).toEqual(['--no-mmap'])
      expect(loadArgs('b11344/ik-cuda', false, true).legacy).toEqual(['--mlock'])
    })
  })

  it('sends --defrag-thold only to builds that still defragment the KV cache', () => {
    const defrag = (version_backend: string) =>
      buildLlamaArgs({ ...base(), version_backend, defrag_thold: 0.5 }, input).join(' ')
    expect(defrag('b6244/linux-cpu-x64')).toContain('--defrag-thold 0.5')
    expect(defrag('b11344/ik-cuda')).toContain('--defrag-thold 0.5')
    // ggml-org/llama.cpp#15473: from b6245 the flag only prints a deprecation warning.
    expect(defrag('b6245/linux-cpu-x64')).not.toContain('--defrag-thold')
    expect(defrag('b11617/macos-arm64')).not.toContain('--defrag-thold')
    expect(defrag('b10269-1.7.0/macos-arm64')).not.toContain('--defrag-thold')
  })

  it('drops the whole extra_args string on an unterminated quote and warns', () => {
    const plan = planLlamaArgs({ ...base(), extra_args: '--x "y' }, input)
    expect(plan.argv.at(-1)).toBe('off')
    expect(plan.warnings.at(-1)).toContain('unterminated')
  })

  it('withLlamacppDefaults fills only the serde-default fields', () => {
    const cfg = base()
    expect(cfg.parallel).toBe(1)
    expect(cfg.concurrent_slots).toBe(8)
    expect(cfg.extra_args).toBe('')
    expect(cfg.ctx_size).toBe(2048)
  })
})

/**
 * The context arguments of a chat load, for every provider that offers "Fit context to device
 * memory". llama.cpp's `--fit` adjusts only arguments left unset (`llama-server -h`: "whether to
 * adjust unset arguments to fit in device memory"), and `common_params_fit_impl` skips its context
 * step once `n_ctx` is set. So `--ctx-size N --fit on` would pin the window at N, not cap it: under
 * fit no `--ctx-size` goes out, llama.cpp picks the window from the trained context down, and the
 * app shows the one the server reports (QA 2.2.25: 16K on screen, `n_ctx_slot = 128000` running).
 * The one exception is the load plan's ceiling on a unified-memory Mac below 16 GiB: there pinning
 * the window is the point (QA 2.2.29 B05), and fit still places the layers under it.
 */
describe('context size and fit', () => {
  const CONTEXT_FLAGS = new Set(['--ctx-size', '--fit', '--fit-ctx', '--fit-target'])
  /** Each context flag with its value, in emission order. */
  const contextArgs = (argv: string[]) =>
    argv.flatMap((arg, i) => (CONTEXT_FLAGS.has(arg) ? [arg, argv[i + 1] ?? ''] : []))

  const PROVIDERS = [
    ['llamacpp-upstream', 'b11463/macos-arm64'],
    ['llamacpp', 'b10269-1.7.0/macos-arm64'],
    ['atomic-prism', 'prism-b10754-2459f68/macos-arm64'],
  ] as const

  const CASES: Array<[string, Partial<LlamacppConfig>, boolean, string[]]> = [
    ['fit on: no window, not even the 16K default', { fit: true, ctx_size: 16384 }, false, ['--fit', 'on']],
    [
      'fit on with a widened unified-memory margin',
      { fit: true, ctx_size: 16384, fit_target: '1364' },
      false,
      ['--fit', 'on', '--fit-target', '1364'],
    ],
    [
      'fit on with a raised floor',
      { fit: true, ctx_size: 16384, fit_ctx: '8192' },
      false,
      ['--fit', 'on', '--fit-ctx', '8192'],
    ],
    [
      "fit on with llama.cpp's own floor and margin",
      { fit: true, ctx_size: 16384, fit_ctx: '4096', fit_target: '1024' },
      false,
      ['--fit', 'on'],
    ],
    [
      'fit off: the chosen window is sent',
      { fit: false, ctx_size: 4096 },
      false,
      ['--ctx-size', '4096', '--fit', 'off'],
    ],
    ['fit off with no window: the model default', { fit: false, ctx_size: 0 }, false, ['--fit', 'off']],
    ['an embedding load never sends a window', { fit: false, ctx_size: 4096 }, true, ['--fit', 'off']],
  ]

  const CEILING_CASES: Array<[string, Partial<LlamacppConfig>, boolean, string[]]> = [
    [
      'fit on under the small-Mac ceiling: the window is pinned there, beside the margin',
      { fit: true, ctx_size: 32768, fit_target: '1365' },
      false,
      ['--ctx-size', '6144', '--fit', 'on', '--fit-target', '1365'],
    ],
    [
      'fit off: the chosen window, never the ceiling',
      { fit: false, ctx_size: 4096 },
      false,
      ['--ctx-size', '4096', '--fit', 'off'],
    ],
    ['an embedding load never sends a window', { fit: true, ctx_size: 4096 }, true, ['--fit', 'on']],
  ]

  describe.each(PROVIDERS)('%s', (provider, version_backend) => {
    it.each(CASES)('%s', (_name, cfg, isEmbedding, expected) => {
      const argv = buildLlamaArgs({ ...base(), version_backend, ...cfg }, { ...input, provider, isEmbedding })
      expect(contextArgs(argv)).toEqual(expected)
    })

    it.each(CEILING_CASES)('%s', (_name, cfg, isEmbedding, expected) => {
      const argv = buildLlamaArgs(
        { ...base(), version_backend, ...cfg },
        { ...input, provider, isEmbedding, fitCtxCeiling: 6144 }
      )
      expect(contextArgs(argv)).toEqual(expected)
    })
  })

  it('sends a model fit_ctx that arrived as a number as its decimal text', () => {
    const argv = buildLlamaArgs(
      { ...base(), version_backend: 'b11463/macos-arm64', fit: true, fit_ctx: 16384 as unknown as string },
      input
    )
    expect(contextArgs(argv)).toEqual(['--fit', 'on', '--fit-ctx', '16384'])
    const atDefault = buildLlamaArgs(
      { ...base(), version_backend: 'b11463/macos-arm64', fit: true, fit_ctx: 4096 as unknown as string },
      input
    )
    expect(contextArgs(atDefault)).toEqual(['--fit', 'on'])
  })

  it('never sends a ceiling below fit_ctx, so raising the floor under fit widens the window', () => {
    const argv = (fit_ctx: unknown) =>
      contextArgs(
        buildLlamaArgs(
          { ...base(), version_backend: 'b11463/macos-arm64', fit: true, fit_ctx: fit_ctx as string },
          { ...input, fitCtxCeiling: 6144 }
        )
      )
    expect(argv('16384')).toEqual(['--ctx-size', '16384', '--fit', 'on', '--fit-ctx', '16384'])
    expect(argv(32_768)).toEqual(['--ctx-size', '32768', '--fit', 'on', '--fit-ctx', '32768'])
    expect(argv('2048')).toEqual(['--ctx-size', '6144', '--fit', 'on', '--fit-ctx', '2048'])
    expect(argv('')).toEqual(['--ctx-size', '6144', '--fit', 'on'])
  })

  it('sends no ceiling to an ik build, which takes no fit flags at all', () => {
    const argv = buildLlamaArgs(
      { ...base(), version_backend: 'b6000/ik-cpu', fit: true, ctx_size: 32768 },
      { ...input, fitCtxCeiling: 6144 }
    )
    expect(contextArgs(argv)).toEqual([])
  })
})

/** Integrations audit 2026-11-03: S3 (slots), P3 (continuous batching), X6 (answer and thinking caps), S5 (cache). */
describe('agent-friendly serving flags', () => {
  const at = (cfg: Partial<LlamacppConfig>, extra: Partial<typeof input> & { cacheRamMiB?: number } = {}) =>
    planLlamaArgs({ ...base(), version_backend: 'b11463/macos-arm64', ...cfg }, { ...input, ...extra })
  const valueOf = (argv: string[], flag: string) =>
    argv.includes(flag) ? argv[argv.indexOf(flag) + 1] : undefined

  it('always shares one KV pool between the slots, whatever their number', () => {
    for (const parallel of [1, 2, 4]) {
      const { argv } = at({ parallel })
      expect(valueOf(argv, '--parallel')).toBe(String(parallel))
      expect(argv.filter((a) => a === '-kvu')).toHaveLength(1)
    }
    // 0 leaves the slot count to llama.cpp (4 on b12019); the pool is still one.
    const auto = at({ parallel: 0 }).argv
    expect(auto).not.toContain('--parallel')
    expect(auto).toContain('-kvu')
    expect(valueOf(at({ parallel: 1, concurrent_mode: true, concurrent_slots: 6 }).argv, '--parallel')).toBe(
      '6'
    )
  })

  it('says continuous batching both ways, since llama.cpp has it on unless told otherwise', () => {
    expect(at({ cont_batching: true }).argv).toContain('--cont-batching')
    expect(at({ cont_batching: true }).argv).not.toContain('--no-cont-batching')
    expect(at({ cont_batching: false }).argv).toContain('--no-cont-batching')
    // ik builds keep the old form.
    expect(at({ cont_batching: false, version_backend: 'b7000/ik-cuda-x64' }).argv).not.toContain(
      '--no-cont-batching'
    )
  })

  it('caps thinking with a budget and the message that ends it, from the build that takes a token count', () => {
    const { argv } = at({ reasoning_budget: 8192 })
    expect(valueOf(argv, '--reasoning-budget')).toBe('8192')
    expect(valueOf(argv, '--reasoning-budget-message')).toBe(REASONING_BUDGET_MESSAGE)
    // 0 ends thinking at once: no message to inject.
    expect(valueOf(at({ reasoning_budget: 0 }).argv, '--reasoning-budget')).toBe('0')
    expect(at({ reasoning_budget: 0 }).argv).not.toContain('--reasoning-budget-message')
    // -1, the serde default of a config written before the setting: llama.cpp's own unbounded thinking.
    expect(at({ reasoning_budget: -1 }).argv).not.toContain('--reasoning-budget')
    expect(base().reasoning_budget).toBe(-1)
    expect(at({ reasoning_budget: 8192 }, { isEmbedding: true }).argv).not.toContain('--reasoning-budget')
  })

  it('skips the budget, with a warning, on builds whose flag takes only -1 or 0', () => {
    const edge = REASONING_BUDGET_TOKENS_MIN_BUILD
    expect(at({ reasoning_budget: 8192, version_backend: `b${edge}/macos-arm64` }).argv).toContain(
      '--reasoning-budget'
    )
    const old = at({ reasoning_budget: 8192, version_backend: `b${edge - 1}/macos-arm64` })
    expect(old.argv).not.toContain('--reasoning-budget')
    expect(old.warnings.some((w) => w.includes('predates token budgets'))).toBe(true)
    expect(at({ reasoning_budget: 8192, version_backend: 'b11463/ik-cuda' }).argv).not.toContain(
      '--reasoning-budget'
    )
  })

  it('passes the load plan’s answer cap and prompt cache size, the cache only to builds that have one', () => {
    expect(valueOf(at({ n_predict: 16_384 }).argv, '--n-predict')).toBe('16384')
    expect(at({ n_predict: -1 }).argv).not.toContain('--n-predict')
    expect(valueOf(at({}, { cacheRamMiB: 0 }).argv, '--cache-ram')).toBe('0')
    expect(valueOf(at({}, { cacheRamMiB: 1024 }).argv, '--cache-ram')).toBe('1024')
    expect(at({}).argv).not.toContain('--cache-ram')
    expect(
      at({ version_backend: `b${CACHE_RAM_MIN_BUILD - 1}/macos-arm64` }, { cacheRamMiB: 1024 }).argv
    ).not.toContain('--cache-ram')
    expect(at({}, { cacheRamMiB: 1024, isEmbedding: true }).argv).not.toContain('--cache-ram')
  })
})

describe('TurboQuant provider', () => {
  const input = (provider: 'llamacpp' | 'llamacpp-upstream') => ({
    provider,
    isEmbedding: false,
    modelId: 'm',
    modelPath: '/m.gguf',
    port: 3000,
  })

  it('never emits speculative flags: the TurboQuant plugin has no MTP or DFlash', () => {
    const cfg = {
      ...base(),
      version_backend: 'b10018-1.3.0/macos-arm64',
      mtp: true,
      dflash: true,
      dflash_spec_supported: true,
      dflash_draft_path: '/d.gguf',
    }
    expect(buildLlamaArgs(cfg, input('llamacpp')).join(' ')).not.toContain('--spec-type')
    expect(buildLlamaArgs(cfg, input('llamacpp-upstream')).join(' ')).toContain('--spec-type')
  })
})

describe('PrismML provider', () => {
  const prism = { ...input, provider: 'atomic-prism' as const }

  it.each([
    ['prism-b10754-2459f68', 10754],
    ['prism-b1-abcdef0', 1],
    ['b10754', undefined],
    ['prism-b10754', undefined],
    ['prism-b10754-XYZ1234', undefined],
  ])('parsePrismBuildNumber(%s) = %s', (tag, build) => {
    expect(parsePrismBuildNumber(tag)).toBe(build)
  })

  it('reads the build from the Prism tag for the build gates', () => {
    const argv = buildLlamaArgs({ ...base(), version_backend: 'prism-b10754-2459f68/macos-arm64' }, prism)
    expect(argv).toEqual(expect.arrayContaining(['--flash-attn', 'auto', '--fit', 'off']))
    expect(argv).not.toContain('--load-mode')
  })

  it('never emits turbo cache types, speculative decoding or a multi-GPU split', () => {
    const plan = planLlamaArgs(
      {
        ...base(),
        version_backend: 'prism-b10754-2459f68/linux-cuda-12.8-x64',
        flash_attn: 'on',
        cache_type_k: 'turbo3',
        cache_type_v: 'turbo3',
        mtp: true,
        dflash: true,
        dflash_spec_supported: true,
        dflash_draft_path: '/d.gguf',
        split_mode: 'row',
        main_gpu: 1,
      },
      prism
    )
    const line = plan.argv.join(' ')
    expect(line).not.toMatch(/turbo|--spec-type|--model-draft|--split-mode|--main-gpu/)
    expect(line).toContain('--cache-type-k q8_0')
    expect(plan.warnings.join('\n')).toMatch(/Speculative decoding is not available on PrismML/)
  })
})

/**
 * Atomic-Chat#405: on two CUDA cards an embedding model loaded with `-sm tensor` from the extra
 * arguments aborts in ggml's meta backend ("unsupported mul_mat split states"), so attachments never
 * index while chat models load fine.
 */
describe('tensor split on an embedding load', () => {
  const at = (cfg: Partial<LlamacppConfig>, isEmbedding = true) =>
    planLlamaArgs(
      { ...base(), version_backend: 'b12019/win-cuda-13.4-x64', ...cfg },
      { ...input, isEmbedding }
    )
  /** What follows `--fit <on|off>`, the last flag core emits itself. */
  const extraTail = (argv: string[]) => argv.slice(argv.indexOf('--fit') + 2)
  const splitWarnings = (warnings: string[]) => warnings.filter((w) => w.includes('Tensor split mode'))

  it('loads the reported case without the user’s tensor split, keeping the setting’s none', () => {
    const plan = at({ split_mode: 'none', extra_args: '-sm tensor' })
    expect(plan.argv.join(' ')).toContain('--split-mode none')
    expect(plan.argv).not.toContain('tensor')
    expect(plan.argv.slice(-2)).toEqual(['--fit', 'off'])
    expect(splitWarnings(plan.warnings)).toEqual([
      'Tensor split mode is not supported for embedding models; ignoring "-sm tensor" from the extra llama-server arguments',
    ])
  })

  it.each([
    ['-sm tensor', [], ['-sm tensor']],
    ['--split-mode tensor', [], ['--split-mode tensor']],
    // llama.cpp reads a `--` name with `_` as `-`.
    ['--split_mode tensor', [], ['--split_mode tensor']],
    ['--no-warmup -sm tensor --seed 7', ['--no-warmup', '--seed', '7'], ['-sm tensor']],
    ['-sm tensor -ub 512 --split-mode tensor', ['-ub', '512'], ['-sm tensor', '--split-mode tensor']],
    ['-sm row', ['-sm', 'row'], []],
    ['--split-mode none --seed 7', ['--split-mode', 'none', '--seed', '7'], []],
    ['-sm layer', ['-sm', 'layer'], []],
    // Not a split mode to llama.cpp ("invalid argument" / "invalid value"), so not core's to fix.
    ['--split-mode=tensor', ['--split-mode=tensor'], []],
    ['-sm=tensor', ['-sm=tensor'], []],
    ['-sm tensor,layer', ['-sm', 'tensor,layer'], []],
    ['-sm TENSOR', ['-sm', 'TENSOR'], []],
    ['--seed tensor', ['--seed', 'tensor'], []],
    ['-sm', ['-sm'], []],
  ])('extra %j → %j, ignoring %j', (extra_args, kept, dropped) => {
    const plan = at({ extra_args })
    expect(extraTail(plan.argv)).toEqual(kept)
    const warnings = splitWarnings(plan.warnings)
    if (dropped.length === 0) expect(warnings).toEqual([])
    else {
      expect(warnings).toHaveLength(1)
      for (const d of dropped) expect(warnings[0]).toContain(`"${d}"`)
    }
  })

  it('does not send a tensor split mode setting, leaving llama.cpp’s default layer split', () => {
    const plan = at({ split_mode: 'tensor' })
    expect(plan.argv).not.toContain('--split-mode')
    expect(splitWarnings(plan.warnings)).toEqual([
      "Tensor split mode is not supported for embedding models; using llama.cpp's default layer split",
    ])
    // Both at once: neither reaches the engine, each says so.
    const both = at({ split_mode: 'tensor', extra_args: '-sm tensor' })
    expect(both.argv).not.toContain('tensor')
    expect(splitWarnings(both.warnings)).toHaveLength(2)
    // Every other setting value is sent as before.
    expect(at({ split_mode: 'row' }).argv.join(' ')).toContain('--split-mode row')
  })

  it('leaves a chat load exactly as it was: setting and extra arguments both reach the engine', () => {
    const plan = at({ split_mode: 'tensor', extra_args: '-sm tensor --split-mode tensor' }, false)
    expect(plan.argv.join(' ')).toContain('--split-mode tensor')
    expect(extraTail(plan.argv)).toEqual(['-sm', 'tensor', '--split-mode', 'tensor'])
    expect(plan.warnings).toEqual([])
  })

  it('still drops the whole extra string on an unterminated quote', () => {
    const plan = at({ extra_args: '-sm tensor "x' })
    expect(extraTail(plan.argv)).toEqual([])
    expect(plan.warnings.at(-1)).toContain('unterminated')
  })
})

describe('resolveFitCtx / fitCtxText', () => {
  it.each([
    ['the model window wins over the provider', '8192', '16384', '16384'],
    ['a number of tokens counts', '8192', 32768, '32768'],
    ['its text, trimmed, counts', '', ' 12288 ', '12288'],
    ['an empty model value keeps the provider', '8192', '', '8192'],
    ['an absent one too', '8192', undefined, '8192'],
    ['null too', '8192', null, '8192'],
    ['zero is no window', '8192', 0, '8192'],
    ['nor is text that is not a whole number', '8192', '16k', '8192'],
    ['nor a negative number', '8192', -1, '8192'],
    ['overflowing model tokens keep the provider', '8192', '9'.repeat(400), '8192'],
    ['unsafe model tokens keep the provider', '8192', '9007199254740993', '8192'],
    ['a provider number is sent as text', 4096, undefined, '4096'],
    ['nothing anywhere is empty', undefined, undefined, ''],
  ])('%s', (_name, provider, model, expected) => {
    expect(resolveFitCtx(provider, model)).toBe(expected)
  })
  it('fitCtxText floors a fractional number and refuses what is not a window', () => {
    expect(fitCtxText(8192.7)).toBe('8192')
    expect(fitCtxText(Number.NaN)).toBe('')
    expect(fitCtxText(true)).toBe('')
  })
  it('fitCtxTokens reads a window in tokens, 0 for anything else', () => {
    expect(fitCtxTokens('32768')).toBe(32_768)
    expect(fitCtxTokens(16_384)).toBe(16_384)
    expect(fitCtxTokens('16k')).toBe(0)
    expect(fitCtxTokens(undefined)).toBe(0)
  })
})
