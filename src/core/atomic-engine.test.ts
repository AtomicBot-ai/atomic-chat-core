import { AtomicCoreError } from '../contracts/index.js'
import { createHash } from 'node:crypto'
import type { BigIntStats } from 'node:fs'
import { mkdir, stat, writeFile } from 'node:fs/promises'
import type * as Fs from 'node:fs/promises'
import { gguf as mayaGguf, shard, tokens as mayaTokens } from '../../test/fixtures/atomic-engine/maya.js'
import { resolve } from 'node:path'
import { AtomicProcess } from '../runtime/atomic-engine/index.js'
import { alphabet, gguf, merges } from '../../test/fixtures/atomic-engine/tokenizer.js'
import { buildGguf } from '../../test/helpers/gguf-builder.js'
import { expect, it, vi } from 'vitest'
import fixture from '../../test/fixtures/atomic-engine/manifest.json' with { type: 'json' }
import { makeTmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import {
  parseAtomicManifest,
  r2ModelId,
  r2AdditionalWeights,
  r2Uncensored,
  type AtomicVariant,
  type Build,
} from '../engine-builds/index.js'
import type { StrataHostFacts } from '../runtime/strata/index.js'
import * as downloads from '../downloads/index.js'
import * as atomicWorkers from '../runtime/atomic-engine/index.js'
import * as autoAssets from './atomic-auto.js'
import { r2Profile } from './r2-profile.js'
import { wireAtomicEngine } from './atomic-engine.js'

// Reproduce a filesystem that reports both writes in one timestamp tick.
const sameTick = vi.hoisted(() => new Map<string, BigIntStats>())
vi.mock('node:fs/promises', async (original) => {
  const fs = await original<typeof Fs>()
  return {
    ...fs,
    stat: async (...args: Parameters<typeof Fs.stat>) =>
      (args[1]?.bigint && sameTick.get(String(args[0]))) || fs.stat(...args),
  }
})

const release = parseAtomicManifest(fixture).releases[0]!
const variant = release.variants[0]!
const id = variant.quants[0]!.model_id
const metal: StrataHostFacts = {
  os: 'macos',
  osVersion: '15.1',
  arch: 'arm64',
  ramBytes: 64e9,
  devices: [{ id: 'apple:0', vendor: 'apple', architecture: 'apple-gpu', memoryBytes: 64e9, unified: true }],
}
async function setup(
  overrides: Partial<Parameters<typeof wireAtomicEngine>[0]> = {},
  fixtureWeights = false,
  draftArgs: Partial<
    Pick<
      typeof variant,
      'mtp_args' | 'mtp_off_args' | 'dflash2' | 'target' | 'gpu_architectures' | 'minimum_driver'
    >
  > = {},
  contextLimit = variant.quants[0]!.context_length
) {
  const data = await makeTmpDataFolder()
  const build: Build = {
    dir: data.root,
    tag: release.tag,
    backend_id: variant.target,
    origin: 'downloaded',
    installed_at_ms: 0,
    published_at: null,
    atomicRelease: release,
    atomicVariant: fixtureWeights
      ? {
          ...variant,
          ...draftArgs,
          quants: [
            {
              ...variant.quants[0]!,
              context_length: contextLimit,
              weights: [{ size: gguf.length, sha256: createHash('sha256').update(gguf).digest('hex') }],
            },
          ],
        }
      : variant,
  }
  const engine = wireAtomicEngine({
    layout: data.layout,
    build: async () => build,
    facts: async () => metal,
    platform: 'darwin',
    env: {},
    settings: () => ({}),
    claimGpu: async (_claim, _signal, granted) => granted?.(),
    emit: () => {},
    trustedHosts: [],
    ...overrides,
  })
  return { data, ...engine }
}

it('keeps an unpublished engine visible on supported hardware and refuses an uninstalled release', async () => {
  const { data, check, runtime } = await setup({ build: async () => undefined })
  try {
    expect(await check({})).toEqual({ supported_host: true, quants: [], models: [] })
    await expect(runtime.load(id)).rejects.toMatchObject({ code: 'BINARY_NOT_FOUND' })
  } finally {
    await data.cleanup()
  }
})

it('isolates Qwen from persisted Maya options and rejects explicit Maya overrides', async () => {
  const native = vi.fn(() => {
    throw new Error('captured Qwen launch')
  })
  const { data, runtime } = await setup(
    { native, settings: () => ({ ssd_cache: 'auto', disk_skip_w: '0.3', dspark_vram: '64' }) },
    true
  )
  try {
    await data.writeModel(id, {}, { ggufBytes: gguf })
    await expect(runtime.load(id, { overrides: { ssd_cache: 'auto' } })).rejects.toThrow('Maya tuning')
    await expect(runtime.load(id, { overrides: { dspark_conf: 0.3 } })).rejects.toThrow('requires DSpark')
    expect(native).not.toHaveBeenCalled()
    await expect(runtime.load(id)).rejects.toThrow('captured Qwen launch')
    expect(native).toHaveBeenCalledWith(
      expect.any(String),
      ['--serve', '--model', expect.any(String), '--max-context', '8192', ...(variant.mtp_args ?? [])],
      8192,
      'darwin',
      {},
      undefined
    )
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it.each([
  {
    mtp: undefined,
    draftArgs: { mtp_args: ['--qwen4-mtp'], mtp_off_args: ['--no-draft'] },
    flags: ['--qwen4-mtp'],
  },
  { mtp: true, draftArgs: { mtp_args: [], mtp_off_args: ['--no-draft'] }, flags: [] },
  { mtp: false, draftArgs: { mtp_args: [], mtp_off_args: ['--no-draft'] }, flags: ['--no-draft'] },
  { mtp: false, draftArgs: {}, flags: [] },
])(
  'starts native stdio with the draft policy of the installed build %j',
  async ({ mtp, draftArgs, flags }) => {
    const native = vi.fn(() => {
      throw new Error('captured native launch')
    })
    const { data, runtime } = await setup({ native }, true, draftArgs)
    try {
      await data.writeModel(id, {}, { ggufBytes: gguf })
      await expect(runtime.load(id, { overrides: { mtp } })).rejects.toThrow('captured native launch')
      expect(native).toHaveBeenCalledWith(
        expect.any(String),
        ['--serve', '--model', expect.any(String), '--max-context', '8192', ...flags],
        8192,
        'darwin',
        {},
        undefined
      )
    } finally {
      await runtime.shutdown()
      await data.cleanup()
    }
  }
)

it.each([
  { memoryGiB: 2, mtp: false, expected: 16384 },
  { memoryGiB: 2.5, mtp: false, expected: 28416 },
  { memoryGiB: 2.5, mtp: true, expected: 26112 },
  { memoryGiB: 24, mtp: true, expected: 131072 },
])('uses the advertised Auto context for the native load %j', async ({ memoryGiB, mtp, expected }) => {
  const native = vi.fn(() => {
    throw new Error('captured native launch')
  })
  const memoryBytes = memoryGiB * 1024 ** 3
  const { data, check, runtime } = await setup(
    {
      native,
      facts: async () => ({
        ...metal,
        ramBytes: memoryBytes,
        devices: [{ ...metal.devices[0]!, memoryBytes }],
      }),
      settings: () => ({ context_length: 0, mtp }),
    },
    true,
    {},
    131072
  )
  try {
    await data.writeModel(id, {}, { ggufBytes: gguf })
    expect((await check({ model_id: id })).models[0]?.contextPlan).toMatchObject({
      basis: 'unified',
      recommendedCtx: expected,
      maxCtx: expected,
      trainedCtx: 131072,
    })
    await expect(runtime.load(id)).rejects.toThrow('captured native launch')
    expect(native.mock.calls[0]).toEqual([
      expect.any(String),
      expect.arrayContaining(['--max-context', String(expected)]),
      expected,
      'darwin',
      {},
      undefined,
    ])
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it.each([
  { bytes: 'short', metadata: {} },
  { bytes: 'weights', metadata: { model_sha256: '0'.repeat(64) } },
])(
  'rejects a wrong size or conflicting recorded digest before GPU allocation %j',
  async ({ bytes, metadata }) => {
    const claimGpu = vi.fn()
    const { data, runtime, check } = await setup({ claimGpu })
    try {
      await data.writeModel('Other/Model', {}, { ggufBytes: Buffer.from('weights') })
      await data.writeModel(id, metadata, { ggufBytes: Buffer.from(bytes) })
      expect((await check({})).models).toEqual([])
      await expect(runtime.load(id)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
      expect(claimGpu).not.toHaveBeenCalled()
    } finally {
      await data.cleanup()
    }
  }
)

it('streams tool calls from native stdio through an authenticated session and unloads its process', async () => {
  const xml = '<tool_call>\n<function=lookup>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>'
  const tokens = [260, ...Buffer.from(xml.slice(11, -12)), 261, 257].join(',')
  const { data, check, runtime } = await setup(
    {
      native: (_exe, args, context, platform) =>
        new AtomicProcess(
          process.execPath,
          [resolve('test/fixtures/atomic-engine/native.cjs'), ...args],
          context,
          platform,
          { ...process.env, FIXTURE_TOKENS: tokens }
        ),
    },
    true
  )
  try {
    await data.writeModel(id, {}, { ggufBytes: gguf })
    expect((await check({ model_id: id })).models[0]?.capabilities).toMatchObject({
      tools: true,
      vision: false,
      mtp: true,
    })
    const session = await runtime.load(id, { overrides: { context_length: 2048, mtp: true } })
    expect((await check({ model_id: id })).models[0]).toMatchObject({ activeContextLength: 2048 })
    const send = (stream: boolean) =>
      fetch('http://127.0.0.1:' + session.port + '/v1/chat/completions', {
        method: 'POST',
        headers: { authorization: 'Bearer ' + session.api_key },
        body: JSON.stringify({
          model: id,
          stream,
          reasoning_effort: 'none',
          messages: [{ role: 'user', content: 'hi' }],
          tools: [
            {
              type: 'function',
              function: { name: 'lookup', parameters: { properties: { n: { type: 'integer' } } } },
            },
          ],
        }),
      })
    const res = await send(true)
    expect(res.status).toBe(200)
    const sse = await res.text()
    expect(sse).toContain('"name":"lookup"')
    expect(sse).toContain('data: [DONE]')
    const full = await (await send(false)).json()
    expect(full).toMatchObject({
      choices: [
        {
          finish_reason: 'tool_calls',
          message: { tool_calls: [{ function: { name: 'lookup', arguments: '{"n":42}' } }] },
        },
      ],
    })
    expect(await runtime.unload(id)).toMatchObject({ success: true })
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it.skipIf(process.platform === 'win32')(
  'routes a pinned Maya quant through its own worker, checks companions and streams',
  async () => {
    const name = 'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-v2-IQ2_XS'
    const pin = (b: Buffer) => ({ size: b.length, sha256: createHash('sha256').update(b).digest('hex') })
    const cuda = {
      ...variant,
      target: 'linux-x86_64-cuda13',
      minimum_driver: '580.65',
      gpu_architectures: ['sm_120'],
      maya_executable: 'maya-ds4',
      quants: [
        { ...variant.quants[0]!, model_id: 'Lab/Another', weights: [pin(shard), pin(shard)] },
        {
          ...variant.quants[0]!,
          model_id: name,
          runtime: 'maya-ds4' as const,
          mtp: false,
          weights: [pin(shard)],
          engram: [{ name: 'Shared.gguf', ...pin(mayaGguf) }],
        },
      ],
    }
    const { data, runtime, check } = await setup({
      platform: 'linux',
      facts: async () => ({
        os: 'linux',
        arch: 'x64',
        glibcVersion: '2.40',
        ramBytes: 64e9,
        devices: [
          {
            id: 'gpu0',
            unified: false,
            vendor: 'nvidia',
            ordinal: 0,
            architecture: 'sm_120',
            driverVersion: '595.91',
            memoryBytes: 32e9,
          },
        ],
      }),
      build: async () => ({
        dir: data.root,
        tag: release.tag,
        backend_id: cuda.target,
        origin: 'downloaded',
        installed_at_ms: 0,
        published_at: null,
        atomicVariant: cuda,
      }),
    })
    try {
      const dir = await data.writeModel(
        name,
        {
          model_path: 'llamacpp/models/' + name + '/model-00001-of-00002.gguf',
          model_sha256: pin(shard).sha256,
        },
        { ggufBytes: shard }
      )
      await data.writeModel('Other/Unlisted', { model_sha256: pin(shard).sha256 }, { ggufBytes: shard })
      expect((await check({})).models).toEqual([])
      // Preserve the layout but change a payload byte. Loading must not hash the file again.
      const shared = Buffer.from(mayaGguf)
      shared[shared.length - 1] = shared[shared.length - 1]! ^ 1
      await writeFile(resolve(dir, 'Shared.gguf'), shared)
      expect((await check({})).models).toMatchObject([
        { id: name, runtime: 'maya-ds4', capabilities: { vision: false, dspark: false, mtp: false } },
      ])
      await expect(runtime.load(name, { overrides: { dspark: true } })).rejects.toThrow('DSpark')
      await expect(runtime.load(name, { overrides: { vision: true } })).rejects.toThrow('projector')
      await writeFile(
        resolve(data.root, cuda.maya_executable),
        `#!/bin/sh
grep -q "file 1 .*Shared.gguf" tensors.txt || exit 1
test "$3" = --pack-info && exit 0
test "$3" = --serve || exit 1
case "$*" in *"--ssd-cache auto"*) ;; *) exit 1;; esac
test "$MAYA_DS4_STORE_PRELOAD" = 0 || exit 1
echo INFO engine_kind=ds4 dspark=0
echo READY 8192 stop
while read -r line;do
case "$line" in
 GEN*) echo T ${mayaTokens.indexOf('4')}; echo DONE 1 5 1 1 stop;;
 QUIT) exit 0;;
esac
done
`,
        { mode: 0o755 }
      )
      const s = await runtime.load(name, { overrides: { ssd_cache: 'auto', ssd_preload: 'off' } })
      const result = await fetch('http://127.0.0.1:' + s.port + '/v1/chat/completions', {
        method: 'POST',
        headers: { authorization: 'Bearer ' + s.api_key },
        body: JSON.stringify({
          model: name,
          stream: true,
          reasoning_effort: 'none',
          messages: [{ role: 'user', content: '4' }],
        }),
      })
      const text = await result.text()
      expect(text).toContain('"content":"4"')
      expect(text).toContain('data: [DONE]')
      expect(await runtime.unload(name)).toMatchObject({ success: true })
    } finally {
      await runtime.shutdown()
      await data.cleanup()
    }
  }
)

const pinBytes = (text: string | Buffer) => ({
  size: Buffer.byteLength(text),
  sha256: createHash('sha256').update(text).digest('hex'),
})
const firstPart = 'llamacpp/models/' + id + '/q-00001-of-00002.gguf'
const secondPart = firstPart.replace('00001-of', '00002-of')

async function withLayouts() {
  const native = vi.fn(() => {
    throw new Error('captured launch')
  })
  const result = await setup({
    native,
    build: async () => ({
      tag: release.tag,
      backend_id: variant.target,
      origin: 'downloaded',
      dir: 'fixture',
      installed_at_ms: 0,
      published_at: null,
      atomicVariant: {
        ...variant,
        quants: [
          {
            ...variant.quants[0]!,
            weights: [pinBytes('single')],
            alternativeWeights: [
              [pinBytes('old'), pinBytes('left')],
              [pinBytes('new'), pinBytes('next')],
            ],
          },
        ],
      },
    }),
  })
  return { ...result, native }
}

it.each([
  ['old', 'left', undefined],
  ['new', 'next', pinBytes('new').sha256],
] as const)('discovers and launches a complete %s split under the same ID', async (first, last, digest) => {
  const { data, check, runtime, native } = await withLayouts()
  try {
    await data.writeModel(
      id,
      { model_path: firstPart, ...(digest ? { model_sha256: digest } : {}) },
      { ggufBytes: Buffer.from(first) }
    )
    expect((await check({})).models).toEqual([])
    await writeFile(resolve(data.root, secondPart), last)
    const result = await check({})
    expect(result.quants).toEqual([id])
    expect(result.models).toMatchObject([{ id, sizeBytes: 7 }])
    await expect(runtime.load(id)).rejects.toThrow('captured launch')
    expect(native.mock.calls[0]).toContainEqual(
      expect.arrayContaining(['--model', resolve(data.root, firstPart)])
    )
    await writeFile(resolve(data.root, secondPart), first === 'old' ? 'next' : 'left')
    await expect(runtime.load(id)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    expect(native).toHaveBeenCalledTimes(1)
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it('keeps the original single-file layout and rejects a same-size replacement', async () => {
  const { data, runtime, native } = await withLayouts()
  try {
    const dir = await data.writeModel(id, {}, { ggufBytes: Buffer.from('single') })
    await expect(runtime.load(id)).rejects.toThrow('captured launch')
    await writeFile(resolve(dir, 'model.gguf'), 'broken')
    await expect(runtime.load(id)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    expect(native).toHaveBeenCalledTimes(1)
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it('rechecks freshly written GGUFs when two writes share the same file timestamps', async () => {
  const { data, runtime, native } = await withLayouts()
  try {
    const dir = await data.writeModel(id, {}, { ggufBytes: Buffer.from('single') })
    const path = resolve(dir, 'model.gguf')
    sameTick.set(path, await stat(path, { bigint: true }))
    await expect(runtime.load(id)).rejects.toThrow('captured launch')
    await writeFile(path, 'broken')
    await expect(runtime.load(id)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    expect(native).toHaveBeenCalledTimes(1)
  } finally {
    sameTick.clear()
    await runtime.shutdown()
    await data.cleanup()
  }
})

async function setupDFlash2() {
  const native = vi.fn(() => {
    throw new Error('captured Auto 3 launch')
  })
  const engine = await setup(
    {
      native,
      platform: 'linux',
      facts: async () => ({
        os: 'linux',
        arch: 'x64',
        glibcVersion: '2.35',
        ramBytes: 64e9,
        devices: [
          {
            id: 'cuda:0',
            ordinal: 0,
            vendor: 'nvidia',
            architecture: 'sm_89',
            driverVersion: '580.40',
            memoryBytes: 24e9,
            unified: false,
          },
        ],
      }),
    },
    true,
    {
      target: 'linux-x86_64-cuda13',
      minimum_driver: '580.12',
      gpu_architectures: ['sm_89'],
      mtp_args: ['--spec-auto'],
      mtp_off_args: ['--no-draft'],
      dflash2: {
        'repo': 'AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF',
        'revision': 'a'.repeat(40),
        'LICENSE': { size: 11539, sha256: 'd'.repeat(64) },
        'config.json': pinBytes('{}'),
        'model.safetensors': pinBytes('draft'),
      },
    }
  )
  return { ...engine, native }
}

it.each([
  { content: 'draft', mtp: true, attach: true },
  { content: 'wrong', mtp: true, attach: false },
  { content: 'draft', config: '[]', mtp: true, attach: false },
  { content: undefined, mtp: true, attach: false },
  { content: 'draft', mtp: false, attach: false },
])(
  'gates Auto 3 DFlash2 on the installed pin and MTP setting %j',
  async ({ content, config, mtp, attach }) => {
    const { data, runtime, native } = await setupDFlash2()
    try {
      await data.writeModel(id, {}, { ggufBytes: gguf })
      const path = resolve(data.root, 'dflash2')
      await mkdir(path)
      await writeFile(resolve(path, 'config.json'), config ?? '{}')
      if (content) await writeFile(resolve(path, 'model.safetensors'), content)
      await expect(runtime.load(id, { overrides: { mtp } })).rejects.toThrow('captured Auto 3 launch')
      expect(native.mock.calls[0]).toEqual([
        expect.any(String),
        [
          '--serve',
          '--model',
          expect.any(String),
          '--max-context',
          '8192',
          mtp ? '--spec-auto' : '--no-draft',
          ...(attach ? ['--qwen4-dflash2', path] : []),
        ],
        8192,
        'linux',
        {},
        0,
      ])
    } finally {
      await runtime.shutdown()
      await data.cleanup()
    }
  }
)

it('reuses unchanged DFlash2 digests and drops the draft after a same-size replacement', async () => {
  const { data, runtime, native } = await setupDFlash2()
  const sha = vi.spyOn(downloads, 'sha256File')
  try {
    await data.writeModel(id, {}, { ggufBytes: gguf })
    const dir = resolve(data.root, 'dflash2')
    const file = resolve(dir, 'model.safetensors')
    await mkdir(dir)
    await writeFile(resolve(dir, 'config.json'), '{}')
    await writeFile(file, 'draft')
    // Simulate an existing install outside the filesystem's two-second timestamp window.
    const stable = await stat(file, { bigint: true })
    stable.mtimeMs = stable.ctimeMs = 1n
    sameTick.set(file, stable)
    const reads = () => sha.mock.calls.filter(([path]) => path === file).length
    const load = () => expect(runtime.load(id)).rejects.toThrow('captured Auto 3 launch')
    await load()
    await load()
    expect(reads()).toBe(1)
    expect(native.mock.calls[1]).toContainEqual(expect.arrayContaining(['--qwen4-dflash2', dir]))
    sameTick.delete(file)
    await writeFile(file, 'wrong')
    await load()
    expect(reads()).toBe(2)
    expect(native.mock.calls[2]).toContainEqual(expect.arrayContaining(['--spec-auto']))
    expect(native.mock.calls[2]).not.toContainEqual(expect.arrayContaining(['--qwen4-dflash2']))
  } finally {
    sha.mockRestore()
    sameTick.clear()
    await runtime.shutdown()
    await data.cleanup()
  }
})

async function setupNano(
  split = false,
  window = 32768,
  weights: Buffer = Buffer.from('first'),
  ready?: number,
  name = 'Lab/Nano'
) {
  const native = vi.fn(() => {
    throw new Error('captured native launch')
  })
  const draft = 'trusted123'
  const quant = {
    ...variant.quants[0]!,
    model_id: name,
    runtime: 'nemochonk' as const,
    dflash2: pinBytes(draft),
    context_length: window,
    reasoning: true,
    tools: false,
    mtp: false,
    weights: split ? [pinBytes('first'), pinBytes('last')] : [pinBytes(weights)],
  }
  const cuda = {
    ...variant,
    target: 'linux-x86_64-cuda13',
    minimum_driver: '580.65',
    gpu_architectures: ['sm_120'],
    quants: [quant],
    mtp_args: ['--spec-auto'],
    mtp_off_args: ['--no-draft'],
    dflash2: {
      'repo': 'AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF',
      'revision': 'a'.repeat(40),
      'LICENSE': pinBytes('license'),
      'config.json': pinBytes('{}'),
      'model.safetensors': pinBytes('qwen4'),
    },
  }
  const { data, runtime, check } = await setup({
    native:
      ready === undefined
        ? native
        : (_exe, args, context, platform) =>
            new AtomicProcess(
              process.execPath,
              [resolve('test/fixtures/atomic-engine/native.cjs'), ...args],
              context,
              platform,
              { ...process.env, FIXTURE_NANO_CONTEXT: String(ready) }
            ),
    platform: 'linux',
    facts: async () => ({
      os: 'linux',
      arch: 'x64',
      glibcVersion: '2.40',
      ramBytes: 64e9,
      devices: [
        {
          id: 'gpu0',
          unified: false,
          vendor: 'nvidia',
          ordinal: 0,
          architecture: 'sm_120',
          driverVersion: '595.91',
          memoryBytes: 32e9,
        },
      ],
    }),
    build: async () => ({
      dir: data.root,
      tag: release.tag,
      backend_id: cuda.target,
      origin: 'downloaded',
      installed_at_ms: 0,
      published_at: null,
      atomicVariant: cuda,
    }),
  })
  return { data, runtime, check, name, native, draft }
}

it('routes Nano to the pinned Auto worker and honors the context bound', async () => {
  const { data, runtime, check, name, native, draft } = await setupNano()
  try {
    const dir = await data.writeModel(name, {}, { ggufBytes: Buffer.from('first') })
    expect((await check({})).models).toMatchObject([
      {
        runtime: 'nemochonk',
        contextPlan: { recommendedCtx: 32768 },
        capabilities: { tools: false, mtp: false, reasoning: true },
      },
    ])
    await expect(runtime.load(name, { overrides: { context_length: 32769 } })).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })
    await expect(runtime.load(name)).rejects.toThrow('captured native launch')
    expect(native).toHaveBeenLastCalledWith(
      expect.any(String),
      ['--serve', '--model', expect.any(String), '--auto', '--max-context', '32768'],
      32768,
      'linux',
      {},
      0
    )
    await mkdir(resolve(dir, 'dflash2'))
    await writeFile(resolve(dir, 'dflash2', 'model.safetensors'), 'unverified')
    await expect(runtime.load(name, { overrides: { context_length: 8192 } })).rejects.toThrow(
      'captured native launch'
    )
    expect(native).toHaveBeenLastCalledWith(
      expect.any(String),
      ['--serve', '--model', expect.any(String), '--auto', '--max-context', '8192', '--no-draft'],
      8192,
      'linux',
      {},
      0
    )
    await writeFile(resolve(dir, 'dflash2', 'model.safetensors'), draft)
    await expect(runtime.load(name)).rejects.toThrow('captured native launch')
    expect(native).toHaveBeenLastCalledWith(
      expect.any(String),
      ['--serve', '--model', expect.any(String), '--auto', '--max-context', '32768'],
      32768,
      'linux',
      {},
      0
    )
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it('checks every Nano shard on load and keeps the Qwen draft separate from a sibling Nano draft', async () => {
  const { data, runtime, check, name, native } = await setupNano(true)
  try {
    const dir = await data.writeModel(
      name,
      { model_path: 'llamacpp/models/' + name + '/weights/nano-00001-of-00002.gguf' },
      { ggufBytes: Buffer.from('first') }
    )
    const second = resolve(dir, 'weights/nano-00002-of-00002.gguf')
    await writeFile(second, 'fake')
    expect((await check({})).models).toMatchObject([{ id: name, sizeBytes: 9 }])
    await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    expect(native).not.toHaveBeenCalled()
    await writeFile(second, 'last')
    await mkdir(resolve(data.root, 'dflash2'))
    await writeFile(resolve(data.root, 'dflash2/model.safetensors'), 'qwen4')
    await mkdir(resolve(dir, 'dflash2'))
    await writeFile(resolve(dir, 'dflash2/model.safetensors'), 'unverified')
    await expect(runtime.load(name)).rejects.toThrow('captured native launch')
    expect(native).toHaveBeenLastCalledWith(
      expect.any(String),
      [
        '--serve',
        '--model',
        resolve(dir, 'weights/nano-00001-of-00002.gguf'),
        '--auto',
        '--max-context',
        '32768',
        '--no-draft',
      ],
      32768,
      'linux',
      {},
      0
    )
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it('passes the Nano manifest ceiling only for Auto and keeps fixed windows strict', async () => {
  const { data, runtime, name, native, check } = await setupNano(false, 1_048_576)
  try {
    await data.writeModel(name, {}, { ggufBytes: Buffer.from('first') })
    expect((await check({})).models[0]).toMatchObject({ contextPlan: { recommendedCtx: 1_048_576 } })
    await expect(runtime.load(name, { overrides: { context_length: 0 } })).rejects.toThrow(
      'captured native launch'
    )
    expect(native).toHaveBeenLastCalledWith(
      expect.any(String),
      ['--serve', '--model', expect.any(String), '--auto', '--context-cap', '1048576'],
      { cap: 1_048_576 },
      'linux',
      {},
      0
    )
    await expect(runtime.load(name, { overrides: { context_length: 262144 } })).rejects.toThrow(
      'captured native launch'
    )
    expect(native).toHaveBeenLastCalledWith(
      expect.any(String),
      ['--serve', '--model', expect.any(String), '--auto', '--max-context', '262144'],
      262144,
      'linux',
      {},
      0
    )
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it.each([131072, 262144, 1_048_576])(
  'uses the Nano READY window of %i for routing and HTTP',
  async (ready) => {
    const controls = [
      '<s>',
      '</s>',
      '[SYSTEM_PROMPT]',
      '[/SYSTEM_PROMPT]',
      '[MODEL_SETTINGS]',
      '[/MODEL_SETTINGS]',
      '[INST]',
      '[/INST]',
      '[THINK]',
      '[/THINK]',
    ]
    const words = [...controls, ...alphabet]
    const weights = buildGguf({
      tensors: [],
      metadata: {
        'general.architecture': 'nemochonk',
        'tokenizer.ggml.pre': 'tekken-num3',
        'tokenizer.ggml.model': 'gpt2',
        'tokenizer.ggml.tokens': { strings: words },
        'tokenizer.ggml.token_type': { uints: words.map((_, i) => (i < controls.length ? 3 : 1)) },
        'tokenizer.ggml.merges': { strings: merges },
        'tokenizer.ggml.eos_token_id': 2,
      },
    })
    const { data, runtime, name, check } = await setupNano(false, 1_048_576, weights, ready)
    try {
      await data.writeModel(name, {}, { ggufBytes: weights })
      const session = await runtime.load(name)
      expect((await check({})).models[0]).toMatchObject({ activeContextLength: ready })
      const headers = { authorization: 'Bearer ' + session.api_key }
      const base = 'http://127.0.0.1:' + session.port + '/v1/'
      expect(await (await fetch(base + 'models', { headers })).json()).toMatchObject({
        data: [{ context_length: ready }],
      })
      const send = (size: number) =>
        fetch(base + 'chat/completions', {
          method: 'POST',
          headers,
          body: JSON.stringify({
            model: name,
            max_tokens: 2,
            messages: [{ role: 'user', content: 'x '.repeat(size / 2) }],
          }),
        })
      expect((await send(ready - 128)).status).toBe(200)
      expect(await (await send(ready)).json()).toMatchObject({ error: { code: 'context_length_exceeded' } })
    } finally {
      await runtime.shutdown()
      await data.cleanup()
    }
  },
  15000
)

it.each(['IQ2_M', 'Q4_K_M', 'MXFP4_MOE'])(
  'reuses the nested Nano %s id and verifies every shard',
  async (suffix) => {
    const leaf = 'NemoChonk-Nano-95B-A7B-Preview-' + suffix
    const name = 'AtomicChat/' + leaf
    const old = name + '/' + leaf
    const split = suffix !== 'IQ2_M'
    const { data, runtime, check, native } = await setupNano(split, 1_048_576, undefined, undefined, name)
    try {
      const first = split ? leaf + '-00001-of-00002.gguf' : 'model.gguf'
      for (const id of [old, name + '/Other', old.replace('AtomicChat/', 'Other/')]) {
        const dir = await data.writeModel(
          id,
          { model_path: 'llamacpp/models/' + id + '/' + first },
          { ggufBytes: Buffer.from('first') }
        )
        if (split) await writeFile(resolve(dir, leaf + '-00002-of-00002.gguf'), 'last')
      }
      expect((await check({})).models).toMatchObject([{ id: old, runtime: 'nemochonk' }])
      await expect(runtime.load(old)).rejects.toThrow('captured native launch')
      const last = split ? leaf + '-00002-of-00002.gguf' : first
      await writeFile(resolve(data.root, 'llamacpp/models', old, last), split ? 'fake' : 'wrong')
      await expect(runtime.load(old)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
      expect(native).toHaveBeenCalledTimes(1)
    } finally {
      await runtime.shutdown()
      await data.cleanup()
    }
  }
)

it.each(['IQ4_XS', 'GSQ-RCO-7460M-IQ2_XXS_XS'])(
  'recognizes a sanitized Muse %s registration without trusting its bytes',
  async (suffix) => {
    const id = 'AtomicChat/Muse-Glimmer-1_5-30B-' + suffix
    const isMetal = suffix === 'IQ4_XS'
    const quant = {
      ...variant.quants[0]!,
      model_id: id.replace('1_5', '1.5'),
      model_repo: 'AtomicChat/Muse-Glimmer-1.5-30B-GGUF',
      runtime: 'muse-glimmer' as const,
      weights: [pinBytes('pinned')],
      context_length: 4096,
      tools: false,
      reasoning: false,
      mtp: false,
    }
    const cuda = {
      ...variant,
      target: 'linux-x86_64-cuda13',
      minimum_driver: '580.65',
      gpu_architectures: ['sm_120'],
      quants: [quant],
    }
    const { data, check, runtime } = await setup({
      platform: isMetal ? 'darwin' : 'linux',
      facts: async () =>
        isMetal
          ? metal
          : {
              os: 'linux',
              arch: 'x64',
              glibcVersion: '2.40',
              ramBytes: 64e9,
              devices: [
                {
                  id: 'gpu0',
                  unified: false,
                  vendor: 'nvidia',
                  ordinal: 0,
                  architecture: 'sm_120',
                  driverVersion: '595.91',
                  memoryBytes: 32e9,
                },
              ],
            },
      build: async (): Promise<Build> => ({
        dir: data.root,
        tag: release.tag,
        backend_id: isMetal ? variant.target : cuda.target,
        origin: 'downloaded',
        installed_at_ms: 0,
        published_at: null,
        atomicVariant: isMetal ? { ...variant, quants: [quant] } : cuda,
      }),
    })
    try {
      await data.writeModel(id, {}, { ggufBytes: Buffer.from('forged') })
      await data.writeModel(id.replace('AtomicChat/', 'Other/'), {}, { ggufBytes: Buffer.from('pinned') })
      expect((await check({})).models).toMatchObject([{ id, runtime: 'muse-glimmer' }])
      await expect(runtime.load(id)).rejects.toMatchObject({
        code: 'MODEL_INCOMPATIBLE',
        message: expect.stringContaining('GGUF files'),
      })
    } finally {
      await data.cleanup()
    }
  }
)

it.each([
  [24, 4096],
  [48, 32768],
])('plans the Muse tools window on a %i GiB Mac', async (gib, recommendedCtx) => {
  const name = 'AtomicChat/Muse-Glimmer-1.5-30B-IQ4_XS'
  const quant = {
    model_repo: 'AtomicChat/Muse-Glimmer-1.5-30B-GGUF',
    model_id: name,
    runtime: 'muse-glimmer' as const,
    tools: true,
    mtp: false,
    reasoning: false,
    weights: [pinBytes('weight')],
    context_length: 32768,
  }
  const memoryBytes = gib * 2 ** 30
  const { data, check, runtime } = await setup({
    facts: async () => ({
      ...metal,
      ramBytes: memoryBytes,
      devices: [{ ...metal.devices[0]!, memoryBytes }],
    }),
    build: async (): Promise<Build> => ({
      dir: data.root,
      tag: release.tag,
      backend_id: variant.target,
      origin: 'downloaded',
      installed_at_ms: 0,
      published_at: null,
      atomicVariant: { ...variant, quants: [quant] },
    }),
  })
  try {
    await data.writeModel(name, {}, { ggufBytes: Buffer.from('weight') })
    expect((await check({})).models[0]).toMatchObject({
      contextPlan: { recommendedCtx, maxCtx: 32768 },
      capabilities: { tools: true, reasoning: false },
    })
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it('v5 uses the original verified Muse filename, selectors and EOS without Qwen flags or forced drafting', async () => {
  const native = vi.fn(() => {
    throw new Error('captured Muse launch')
  })
  const name = 'AtomicChat/Muse-Glimmer-1.5-30B-IQ4_XS'
  const files = ['selector.bin', 'vocab.bin'].map((name) => ({ name, ...pinBytes(name) }))
  const quant = {
    model_repo: 'AtomicChat/Muse-Glimmer-1.5-30B-GGUF',
    model_id: name,
    runtime: 'muse-glimmer' as const,
    tools: false,
    mtp: false,
    reasoning: false,
    weights: [pinBytes('weight')],
    context_length: 4096,
    dflash2: { ...pinBytes('draft'), revision: '619390072127e77440c743b493326064e7d00146' },
  }
  const v = {
    ...variant,
    quants: [quant],
    muse_assets: { repo: quant.model_repo, revision: '2c196a1998a5cc4555840d64655386d1014014ea', files },
  }
  const downloader = {
    download: vi.fn<downloads.Downloader['download']>(async (_task, [item]) => {
      await writeFile(item!.save_path, 'draft')
    }),
    cancel: vi.fn(),
  }
  const { data, check, runtime } = await setup({
    native,
    downloader,
    env: {
      STRATA_MUSE_TREE_WEIGHTS: 'untrusted',
      STRATA_MUSE_DRAFT_IDS: 'untrusted',
      STRATA_MUSE_REPEAT_NET: 'untrusted',
    },
    build: async (): Promise<Build> => ({
      dir: data.root,
      tag: release.tag,
      backend_id: v.target,
      origin: 'downloaded',
      installed_at_ms: 0,
      published_at: null,
      atomicVariant: v,
      atomicRelease: { ...release, adapter_version: 5, variants: [v] },
    }),
  })
  try {
    const dir = await data.writeModel(name, {}, { ggufBytes: Buffer.from('weight') })
    const path = resolve(dir, 'Muse-Glimmer-1.5-30B-IQ4_XS.gguf')
    const assets = resolve(data.root, 'muse-assets')
    await mkdir(assets)
    for (const file of files) await writeFile(resolve(assets, file.name), file.name)
    expect((await check({})).models[0]).toMatchObject({
      runtime: 'muse-glimmer',
      contextPlan: { recommendedCtx: 4096, basis: 'unified' },
      capabilities: { reasoning: false, mtp: false, tools: false },
    })
    await expect(stat(path)).rejects.toMatchObject({ code: 'ENOENT' })
    for (const context_length of [1, 4097])
      await expect(runtime.load(name, { overrides: { context_length } })).rejects.toMatchObject({
        code: 'INVALID_ARGUMENT',
      })
    await expect(runtime.load(name)).rejects.toThrow('captured Muse launch')
    expect((await stat(path)).ino).toBe((await stat(resolve(dir, 'model.gguf'))).ino)
    const flags = [
      '--serve',
      '--auto',
      '--model',
      path,
      '--max-context',
      '4096',
      '--eos-ids',
      '200008,200001',
      '--muse-assets',
      assets,
    ]
    expect(native).toHaveBeenLastCalledWith(expect.any(String), flags, 4096, 'darwin', {}, undefined)
    const draft = resolve(dir, 'dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf')
    expect(downloader.download).toHaveBeenCalledOnce()
    expect((await stat(draft)).size).toBe(quant.dflash2.size)
    await expect(runtime.load(name)).rejects.toThrow('captured Muse launch')
    expect(native).toHaveBeenLastCalledWith(expect.any(String), flags, 4096, 'darwin', {}, undefined)
    await writeFile(draft, 'other')
    await expect(runtime.load(name, { overrides: { download_dflash2: true } })).rejects.toThrow(
      'captured Muse launch'
    )
    expect(native).toHaveBeenLastCalledWith(
      expect.any(String),
      [...flags, '--no-draft'],
      4096,
      'darwin',
      {},
      undefined
    )
    expect(downloader.download).toHaveBeenCalledOnce()
    await writeFile(resolve(assets, 'vocab.bin'), 'other.bin')
    await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    await writeFile(resolve(assets, 'vocab.bin'), 'vocab.bin')
    await writeFile(resolve(dir, 'model.gguf'), 'broken')
    await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    expect(native).toHaveBeenCalledTimes(3)
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

it('v5 downloads Nano drafts on load by default and respects an explicit opt-out', async () => {
  const native = vi.fn(() => {
    throw new Error('captured Nano launch')
  })
  const download = vi.fn<downloads.Downloader['download']>(async (_task, [item]) => {
    await writeFile(item!.save_path, 'draft')
  })
  const quant = {
    ...variant.quants[0]!,
    model_repo: 'AtomicChat/NemoChonk-Nano-95B-A7B-GGUF',
    runtime: 'nemochonk' as const,
    context_length: 1048576,
    tools: false,
    mtp: false,
    reasoning: true,
    weights: [pinBytes('weight')],
    dflash2: { ...pinBytes('draft'), revision: '2c976a2ae843a4847bb681f62ece2e378c495f6e' },
  }
  const v = { ...variant, quants: [quant] }
  const { data, runtime, check } = await setup({
    native,
    downloader: { download, cancel: vi.fn() },
    build: async (): Promise<Build> => ({
      dir: data.root,
      tag: release.tag,
      backend_id: v.target,
      origin: 'downloaded',
      installed_at_ms: 0,
      published_at: null,
      atomicVariant: v,
      atomicRelease: { ...release, adapter_version: 5, variants: [v] },
    }),
  })
  try {
    await data.writeModel(id, {}, { ggufBytes: Buffer.from('weight') })
    expect((await check({})).models[0]?.runtime).toBe('nemochonk')
    await expect(runtime.load(id, { overrides: { download_dflash2: 'yes' } })).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    })
    await expect(runtime.load(id, { overrides: { download_dflash2: false } })).rejects.toThrow(
      'captured Nano launch'
    )
    expect(download).not.toHaveBeenCalled()
    const proxy = { url: 'http://localhost:8080', username: 'test', password: 'example' }
    await expect(runtime.load(id, { proxy })).rejects.toThrow('captured Nano launch')
    expect(download).toHaveBeenCalledOnce()
    const item = download.mock.calls[0]![1][0]!
    expect(item.proxy).toEqual(proxy)
    expect(item.url).toBe(
      'https://huggingface.co/' +
        quant.model_repo +
        '/resolve/' +
        quant.dflash2.revision +
        '/dflash2/model.safetensors'
    )
    expect(native).toHaveBeenLastCalledWith(
      expect.any(String),
      ['--serve', '--model', expect.any(String), '--auto', '--context-cap', '1048576'],
      { cap: 1048576 },
      'darwin',
      {},
      undefined
    )
  } finally {
    await runtime.shutdown()
    await data.cleanup()
  }
})

// The signed r21 layout digests, paired with tiny stand-in shards. The
// companion and file verification tests use the real preparation path.
const deepSeekPins: Record<string, string[]> = {
  'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS': [
    '5ef51ba8a14107cb4d9f331f2cc2aa6135c35804747b59e8c71d39bf2e4182fa',
    '88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84',
    'b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93',
    '0748bdc91ad7b6f1682f310576c588240c64092481d30266bfb9477ae97bc336',
    'adf70c61c3e41cbb74faab159f796ba5b3d4d86adca45f4c75db8427cd59b7a4',
    '827e3f0aeb9d9bfeaad5920a711c233ca7e1cf5771900fc5bfd91b2df8277e9d',
    '2e6b88991ec7d2a73e2b91520ecf08cc64d1d62ed2b3d599b43a80c132bb5b7d',
  ],
  'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast': [
    'ae90552d2c00f310c0488c5fb4dc6819c1773b27c51b0fe40c9bf9ccec58b41c',
    '88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84',
    'b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93',
    '6516c79565c8fe215890e872975281201458207124fb4ea69d700867d1e0ea53',
    '5221c75c3660224dc50ed5f585fba58c7407b885c9ab4faa050b14b0ddc1adb2',
    '6a6647d06d6c829b08c46d67513c93fa64372d4c729a2249dffd3508f19d990b',
    'd7cfdb1dafd22b659466d27a4d3b67873d76bab1590d5dbb13fda52a254df845',
  ],
  'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M': [
    '30c77997638e5dcff515f7653ea112e469901ee284594a60ca10a05bc6335e5c',
    '88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84',
    'b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93',
    'f1f75f1902bc38b4b529a8bf5aa201cbfeff0b65f863252fdc9a69de7b6a25d8',
    'c2c9d58b1f379e9d792c69a4e39e55b3c43341e6d6faf258f168e46f7a8a0cd8',
    '6a424176f0221f9249a250d351b3fe886e5429bbfddcd35da64b883959ea3085',
    'd2dd519f7adf69251ef02a8a5c789f2e71000a09fb4259940b6b075cb22a84d6',
  ],
  'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS': [
    '6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff',
    '88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84',
    'b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93',
    'fe767d9528510fe33c1b41b0580cfbb66cfdbb8c1cae5c203542ca7bcc02fc09',
    'fedaafc99b59a9366ea97a25bc9bc00e5c8e117fa1f6ce939f4921e0781f9417',
    '94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3',
    '5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e',
  ],
  'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-v2-IQ2_XS': [
    '5ef51ba8a14107cb4d9f331f2cc2aa6135c35804747b59e8c71d39bf2e4182fa',
    '88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84',
    'b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93',
    '5ed8039e0d981727731e417130c085fda9417e2a9b532cf5196f514b101af30d',
    '9bad3325918997991598b67483e225a7f2d2fedf3dde526aaad1505c7372b805',
    '2f6c5fcc35608e2f1589746d87f60aa27820a12433beeb08e46ad3f70ea709cc',
    '0ed2ca84572b5dfa27ae46d089b3c70d6ec94ac556963da5f58fd04ccc3df8d8',
  ],
  'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-v2-Q2_K-Fast': [
    'ae90552d2c00f310c0488c5fb4dc6819c1773b27c51b0fe40c9bf9ccec58b41c',
    '88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84',
    'b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93',
    '215d0a7dae6c7b23c65f34e57a9a931a40621eb466936c13bf5ad5df1a6b4c6f',
    '27741c24e91591ed201affdede433ed9183a9cd0f62c0afd8e7c99acce370f8f',
    '700221b44746a0ab7c95b4d3f8c8f7b0e5a1b40fe4bdfa434a40bbe39d25feb0',
    'fc1c5a98e17d045da8035c3be72424f8dce8d22fc9d205f1ace8f23170e67654',
  ],
  'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ1_M': [
    '30c77997638e5dcff515f7653ea112e469901ee284594a60ca10a05bc6335e5c',
    '88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84',
    'b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93',
    'faf348fcb2dda1b101a780c2278fb1297585b3439a881180a0870598a3204b06',
    'eb027d6e37d6fd3a5b3e519f4dc8e2de710e69e04b1017f5503a963df105f953',
    '0843c487f980fb6c8a5e8ddb983c652ad231a5ea4791d198a847292b065eaef1',
    '0f7983dccf0135fa46d888d04777cd3a1b4739da66f5de981eafa60370eecf5e',
  ],
  'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS': [
    '6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff',
    '88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84',
    'b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93',
    '39ce17dfcb4b96aa4d7cc4d46fd5f8d42545f154943b234008bb1589006746c2',
    '4ea768091908ab3cd2109fb72da2a551401ad1560dd4bfce8b5ed41beaef1346',
    'c1d54cb8c09d764cd831525adc0e3511c79c3cc2f0e181a1ad2cb1849cfcd6fa',
    '36fc2ac30d44eee1025c250cd19218ffeaf12418dd17d5704fe05ff27bf70acd',
  ],
}

async function deepSeekFixture(modelId: string, extended = false) {
  const uncensored = modelId.includes('-Uncensored-')
  const name = uncensored ? modelId.replace('4.1', '4_1') : modelId
  const r2: NonNullable<AtomicVariant['deepseek_r2']> = {
    ...(extended ? { additional_weights: { ...r2AdditionalWeights } } : {}),
    uncensored: r2Uncensored,
    worker: 'DS41_POLY 1 B40 VERIFY_SWAP' as const,
    micro_revision: '931c0558b3d0e441276e4f3b8ae09a1ed9370cf8',
    model_id: 'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS',
    micro: { name: 'micro1214-59d18299467d.bin', size: r2Profile.microSize, sha256: r2Profile.micro },
    draft_revision: r2Profile.draftRevision,
  }

  const weights = deepSeekPins[modelId]!.map((sha256) => ({ sha256, size: shard.length }))
  const quant = {
    ...variant.quants[0]!,
    model_id: modelId,
    model_repo: uncensored ? r2Uncensored.model_repo : r2Profile.repo,
    runtime: 'maya-ds4' as const,
    context_length: 1048576,
    mtp: false,
    weights,
    dspark: [{ name: r2Profile.draftName, size: r2Profile.draftSize, sha256: r2Profile.draft }],
  }
  const cuda = {
    ...variant,
    target: 'linux-x86_64-cuda13',
    executable: 'strata-poly',
    minimum_driver: '580',
    gpu_architectures: ['sm_120', 'sm_89'],
    maya_executable: 'maya-ds4',
    quants: [quant],
    deepseek_r2: r2,
  }
  const gpu = {
    id: 'gpu0',
    unified: false,
    vendor: 'nvidia' as const,
    ordinal: 0,
    architecture: 'sm_120',
    driverVersion: '590.4',
    memoryBytes: 32e9,
  }
  const host = { os: 'linux', arch: 'x64', glibcVersion: '2.38', ramBytes: 64e9, devices: [gpu] }
  const native = vi.fn(
    (...args: ConstructorParameters<typeof AtomicProcess>) =>
      new AtomicProcess(
        process.execPath,
        [resolve('test/fixtures/atomic-engine/native.cjs'), ...args[1]],
        args[2],
        process.platform,
        { ...process.env, FIXTURE_R2_CONTEXT: '65536', FIXTURE_TOKENS: String(mayaTokens.indexOf('4')) }
      )
  )
  const probeDeepSeekQuants = vi.fn(async () => ['IQ2_XXS', 'IQ1_M', 'IQ2_XS', 'Q2_K-Fast'])
  const probeDeepSeek = vi.fn(async () => String(r2.worker))
  const { data, check, runtime } = await setup({
    platform: 'linux',
    probeDeepSeek,
    probeDeepSeekQuants,
    settings: () => ({ ssd_cache: 'auto', ssd_preload: 'off' }),
    facts: async () => host,
    native,
    build: async () => ({
      dir: data.root,
      tag: release.tag,
      backend_id: cuda.target,
      origin: 'downloaded',
      installed_at_ms: 0,
      published_at: null,
      atomicVariant: cuda,
    }),
  })
  const draft = resolve(data.root, 'cached-dspark.gguf')
  const install = vi.spyOn(autoAssets, 'prepareDeepSeekR2').mockResolvedValue({
    binary: 'fixture-r2',
    args: ['--serve', '--auto', '--ds41-draft', draft],
    env: {},
    dspark: draft,
  })
  const pack = vi.spyOn(atomicWorkers, 'prepareMayaPack').mockResolvedValue(data.root)
  const register = async (name: string) => {
    const dir = await data.writeModel(
      name,
      {
        model_path: 'llamacpp/models/' + name + '/model-00001-of-00007.gguf',
        model_sha256: weights[0]!.sha256,
      },
      { ggufBytes: shard }
    )
    for (let i = 2; i <= 7; i++) await writeFile(resolve(dir, 'model-0000' + i + '-of-00007.gguf'), shard)
  }
  await register(name)
  const describe = async () => (await check({ model_id: name })).models[0]

  const cleanup = async () => {
    await runtime.shutdown()
    install.mockRestore()
    pack.mockRestore()
    await data.cleanup()
  }
  return {
    data,
    check,
    register,
    describe,
    runtime,
    name,
    weights,
    quant,
    r2,
    cuda,
    host,
    gpu,
    probeDeepSeek,
    probeDeepSeekQuants,
    install,
    native,
    pack,
    cleanup,
  }
}

it.each([false, true])('DeepSeek R2 is mandatory for IQ2_XXS, Uncensored=%s', async (uncensored) => {
  const {
    data,
    describe,
    runtime,
    name,
    weights,
    host,
    gpu,
    probeDeepSeek,
    probeDeepSeekQuants,
    install,
    native,
    pack,
    cleanup,
  } = await deepSeekFixture(uncensored ? r2Uncensored.model_id : r2ModelId)
  try {
    host.glibcVersion = '2.35'
    gpu.architecture = 'sm_89'
    probeDeepSeek.mockRejectedValueOnce(new Error('old worker'))
    expect(await describe()).not.toHaveProperty('r2Available')
    probeDeepSeek.mockResolvedValueOnce('DS41_R2_WINDOWS 1 B40 VERIFY_SWAP')
    expect(await describe()).not.toHaveProperty('r2Available')
    expect(await describe()).toMatchObject({
      runtime: 'ds41-r2',
      r2Available: true,
      capabilities: { vision: false },
    })
    expect(probeDeepSeek.mock.calls[0]).toContain(resolve(data.root, 'strata-poly'))
    expect(install).not.toHaveBeenCalled()
    const first = await runtime.load(name, { overrides: { dspark: true, download_dspark: true } })
    expect(install.mock.calls[0]?.[3]).toBe(true)
    expect(native.mock.calls[0]?.[1]).not.toContain('--max-context')
    expect(await describe()).toMatchObject({
      runtime: 'ds41-r2',
      r2ContextLength: 65536,
      activeContextLength: 65536,
      contextPlan: { recommendedCtx: 65536 },
    })
    expect(pack).not.toHaveBeenCalled()
    const response = await fetch('http://127.0.0.1:' + first.port + '/v1/chat/completions', {
      method: 'POST',
      headers: { authorization: 'Bearer ' + first.api_key },
      body: JSON.stringify({
        model: name,
        temperature: 0.4,
        reasoning_effort: 'none',
        messages: [{ role: 'user', content: '4' }],
      }),
    })
    expect(response.status).toBe(400)
    await response.text()
    expect(pack).not.toHaveBeenCalled()
    expect(await describe()).toMatchObject({ runtime: 'ds41-r2', r2ContextLength: 65536 })
    await runtime.unload(name)
    for (const overrides of [
      { prefer_r2: false },
      { context_length: 15 },
      { experts: 4 },
      { dspark: false },
      { vision: true },
    ]) {
      await expect(runtime.load(name, { overrides })).rejects.toThrow()
    }
    expect(install).toHaveBeenCalledOnce()
    await runtime.load(name, { overrides: { context_length: 32768 } })
    expect(native.mock.calls.at(-1)?.[1].slice(-2)).toEqual(['--max-context', '32768'])
    expect(await describe()).toMatchObject({
      runtime: 'ds41-r2',
      activeContextLength: 32768,
      r2ContextLength: 32768,
    })
    await runtime.unload(name)
    probeDeepSeek.mockRejectedValueOnce(new Error('unsupported'))
    await expect(runtime.load(name)).rejects.toThrow('R2-capable')
    install.mockResolvedValueOnce(undefined)
    await expect(runtime.load(name)).rejects.toThrow('requires DSpark')
    expect(pack).not.toHaveBeenCalled()
    install.mockRejectedValueOnce(new AtomicCoreError('MODEL_INCOMPATIBLE', 'Unverified R2 model input.'))
    await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    weights[3]!.sha256 = '0'.repeat(64)
    await expect(runtime.load(name)).rejects.toThrow('R2-capable')
    expect(pack).not.toHaveBeenCalled()
    expect(probeDeepSeekQuants).not.toHaveBeenCalled()
  } finally {
    await cleanup()
  }
})

it.each(Object.keys(r2AdditionalWeights))(
  'selects R2 only for a confirmed worker and catalog pin on %s',
  async (id) => {
    const {
      name,
      describe,
      check,
      runtime,
      probeDeepSeek,
      probeDeepSeekQuants,
      install,
      native,
      pack,
      cuda,
      cleanup,
    } = await deepSeekFixture(id, true)
    try {
      probeDeepSeekQuants.mockResolvedValue([])
      expect(await describe()).toMatchObject({ runtime: 'maya-ds4' })
      expect(await describe()).not.toHaveProperty('r2Available')
      expect(probeDeepSeekQuants).toHaveBeenCalledOnce()
      await runtime.load(name)
      expect(pack).toHaveBeenCalledOnce()
      expect(install).not.toHaveBeenCalled()
      expect(native.mock.calls[0]![1]).toContain('--ssd-cache')
      expect((await describe())?.runtime).toBe('maya-ds4')
      await runtime.unload(name)

      cuda.engine = { ...cuda.engine, sha256: 'b'.repeat(64) }
      probeDeepSeekQuants.mockResolvedValue(['IQ2_XXS', 'IQ1_M', 'IQ2_XS', 'Q2_K-Fast'])
      probeDeepSeek.mockClear()
      probeDeepSeekQuants.mockClear()
      const [row, other] = await Promise.all([describe(), check({})])
      expect(row).toMatchObject({ runtime: 'ds41-r2', r2Available: true, capabilities: { vision: false } })
      expect(other.quants).toContain(id)
      expect(probeDeepSeek).toHaveBeenCalledOnce()
      expect(probeDeepSeekQuants).toHaveBeenCalledOnce()
      await runtime.load(name)
      expect(install).toHaveBeenCalledOnce()
      expect(install.mock.calls[0]![0].quant.model_id).toBe(id)
      expect(install.mock.calls[0]![1]).toHaveLength(7)
      expect(native.mock.calls[1]![0]).toBe('fixture-r2')
      expect(native.mock.calls[1]![1]).not.toContain('--ssd-cache')
      expect(await describe()).toMatchObject({
        runtime: 'ds41-r2',
        r2Available: true,
        r2ContextLength: 65536,
      })
      expect(pack).toHaveBeenCalledOnce()
    } finally {
      await cleanup()
    }
  }
)

const iq1 = 'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M'
it('keeps Maya on an older R2 catalog, partial support and pre-v2 Uncensored layouts', async () => {
  const { name, describe, check, register, runtime, r2, cuda, quant, probeDeepSeekQuants, pack, cleanup } =
    await deepSeekFixture(iq1)
  try {
    expect(await describe()).toMatchObject({ runtime: 'maya-ds4' })
    await runtime.load(name)
    await runtime.unload(name)
    expect(probeDeepSeekQuants).not.toHaveBeenCalled()
    r2.additional_weights = { ...r2AdditionalWeights }
    probeDeepSeekQuants.mockResolvedValue(['IQ2_XXS', 'IQ2_XS'])
    expect(await describe()).toMatchObject({ runtime: 'maya-ds4' })
    await runtime.load(name)
    expect(pack).toHaveBeenCalledTimes(2)
    await runtime.unload(name)
    for (const suffix of ['IQ2_XS', 'Q2_K-Fast']) {
      const old = 'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-' + suffix
      cuda.quants = [{ ...quant, model_id: old, model_repo: r2Uncensored.model_repo }]
      await register(old)
      expect((await check({ model_id: old })).models[0]).toMatchObject({ runtime: 'maya-ds4' })
    }
  } finally {
    await cleanup()
  }
})

it('blocks inconsistent R2 layouts, failed probes, cancellation and worker errors without starting Maya', async () => {
  const { name, runtime, describe, check, install, probeDeepSeekQuants, native, quant, r2, pack, cleanup } =
    await deepSeekFixture(iq1, true)
  try {
    expect(await describe()).toMatchObject({ runtime: 'ds41-r2', r2Available: true })
    const cancel = new AbortController()
    probeDeepSeekQuants.mockImplementationOnce(async () => {
      cancel.abort()
      return []
    })
    await expect(runtime.load(name, { signal: cancel.signal })).rejects.toMatchObject({
      code: 'MODEL_LOAD_CANCELLED',
    })
    probeDeepSeekQuants.mockRejectedValueOnce(new Error('bad reply'))
    await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    const original = structuredClone(quant)
    for (const invalid of [
      { model_repo: r2Uncensored.model_repo },
      { weights: quant.weights.toReversed() },
      { weights: quant.weights.slice(0, 6) },
      { dspark: [] },
      { dspark: [{ ...quant.dspark[0]!, sha256: '0'.repeat(64) }] },
      { dspark: [{ ...quant.dspark[0]!, size: 1 }] },
    ]) {
      Object.assign(quant, original, invalid)
      expect((await check({ model_id: name })).quants).not.toContain(iq1)
      expect((await describe())?.r2Available).toBeUndefined()
      await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    }
    Object.assign(quant, original)
    r2.additional_weights![iq1] = '0'.repeat(64)
    await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    r2.additional_weights = { ...r2AdditionalWeights }
    await expect(runtime.load(name, { overrides: { ssd_cache: 'auto' } })).rejects.toThrow('Maya options')
    expect(install).not.toHaveBeenCalled()
    install.mockResolvedValueOnce(undefined)
    await expect(runtime.load(name)).rejects.toThrow('requires DSpark')
    install.mockRejectedValueOnce(new Error('corrupt shard'))
    await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_LOAD_FAILED' })
    expect(native).not.toHaveBeenCalled()
    native.mockImplementationOnce(
      () =>
        new AtomicProcess(process.execPath, ['-e', 'process.exit(1)'], 8192, process.platform, process.env)
    )
    await expect(runtime.load(name)).rejects.toMatchObject({ code: 'MODEL_LOAD_FAILED' })
    expect(pack).not.toHaveBeenCalled()
  } finally {
    await cleanup()
  }
})
