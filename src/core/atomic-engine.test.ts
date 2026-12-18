import { createHash } from 'node:crypto'
import type { BigIntStats } from 'node:fs'
import { mkdir, stat, writeFile } from 'node:fs/promises'
import type * as Fs from 'node:fs/promises'
import { gguf as mayaGguf, shard, tokens as mayaTokens } from '../../test/fixtures/atomic-engine/maya.js'
import { resolve } from 'node:path'
import { AtomicProcess } from '../runtime/atomic-engine/index.js'
import { gguf } from '../../test/fixtures/atomic-engine/tokenizer.js'
import { expect, it, vi } from 'vitest'
import fixture from '../../test/fixtures/atomic-engine/manifest.json' with { type: 'json' }
import { makeTmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import { parseAtomicManifest, type Build } from '../engine-builds/index.js'
import type { StrataHostFacts } from '../runtime/strata/index.js'
import * as downloads from '../downloads/index.js'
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
    const name = 'Local/DeepSeek'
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

const pinBytes = (text: string) => ({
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
