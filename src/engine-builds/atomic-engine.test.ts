import { chmod, mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import fixture from '../../test/fixtures/atomic-engine/manifest.json' with { type: 'json' }
import { makeTmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import {
  atomicBuildKey,
  atomicDevice,
  atomicEngineDescriptor as descriptor,
  parseAtomicManifest,
  r2AdditionalWeights,
  r2Layout,
  r2ModelId,
  r2Uncensored,
} from './atomic-engine.js'
import type { EngineContext, BuildRecordInfo } from './engines.js'
import type { StrataHostFacts } from '../runtime/strata/index.js'

const release = parseAtomicManifest(fixture).releases[0]!
const variant = release.variants[0]!
const metal: StrataHostFacts = {
  os: 'macos',
  arch: 'arm64',
  osVersion: '15.1',
  ramBytes: 64e9,
  devices: [{ id: 'apple:0', vendor: 'apple', architecture: 'apple-gpu', memoryBytes: 64e9, unified: true }],
}

it('reads an unpublished manifest and orders qualified rebuilds numerically', () => {
  expect(parseAtomicManifest({ schema_version: 1, releases: [] }).releases).toEqual([])
  expect(atomicBuildKey('atomic-v0.1.0-rc1')).toBeNull()
  const tags = ['atomic-v0.1.0-r2', 'atomic-v0.1.0-r10']
  expect(
    parseAtomicManifest({
      schema_version: 1,
      releases: tags.map((tag) => ({ ...release, tag })),
    }).releases.map((r) => r.tag)
  ).toEqual([...tags].reverse())
})

it.each([
  { python: '../python' },
  { executable: '/tmp/native' },
  { quants: [{ ...variant.quants[0], model_repo: '../unsafe' }] },
  { args: ['--native', '{weights}'] },
  { mtp_off_args: ['{unknown}'] },
  { server: variant.engine },
  { quants: [{ ...variant.quants[0], weights: [] }] },
  { quants: [{ ...variant.quants[0], resident_weight_bytes: 0 }] },
  { quants: [{ ...variant.quants[0], resident_weight_bytes: 8 }] },
])('rejects invalid release metadata %j', (change) => {
  expect(() =>
    parseAtomicManifest({
      schema_version: 1,
      releases: [{ ...release, variants: [{ ...variant, ...change }] }],
    })
  ).toThrow()
})

it('matches only supported GPUs and driver versions on each platform', () => {
  expect(atomicDevice(variant, metal)?.id).toBe('apple:0')
  expect(atomicDevice(variant, { ...metal, arch: 'x64' })).toBeUndefined()
  for (const os of ['windows', 'linux']) {
    const gpu = {
      id: 'cuda:1',
      ordinal: 1,
      vendor: 'nvidia' as const,
      architecture: 'sm_89',
      driverVersion: '580.40',
      memoryBytes: 24e9,
      unified: false,
    }
    const host = { os, arch: 'x64', glibcVersion: '2.35', ramBytes: 32e9, devices: [gpu] }
    const cuda = {
      ...variant,
      target: os + '-x86_64-cuda13',
      gpu_architectures: ['sm_89'],
      minimum_driver: '580.12',
    }
    expect(atomicDevice(cuda, host)).toEqual(gpu)
    expect(atomicDevice(cuda, { ...host, devices: [{ ...gpu, driverVersion: '570' }] })).toBeUndefined()
    expect(atomicDevice(cuda, { ...host, devices: [] })).toBeUndefined()
  }
})

it('pins the native asset to its tag and reopens its build offline', async () => {
  const data = await makeTmpDataFolder()
  try {
    const ctx = { root: data.root, strataHardware: async () => metal } as EngineContext
    const manifest = parseAtomicManifest(fixture)
    const choice = await descriptor.hostChoice(ctx, manifest)
    expect(choice.backend_id).toBe(variant.target)
    expect(descriptor.archives(manifest, variant.target, choice.release)).toEqual(
      [variant.engine].map((a) => ({
        ...a,
        url: 'https://github.com/AtomicBot-ai/atomic-engine/releases/download/' + release.tag + '/' + a.name,
      }))
    )
    const dir = join(data.root, release.tag, variant.target)
    await mkdir(dir, { recursive: true })
    await descriptor.record(dir, { atomicRelease: release, installedAtMs: 12 } as BuildRecordInfo)
    expect(descriptor.active(await descriptor.builds(ctx))).toMatchObject({
      dir,
      tag: release.tag,
      atomicVariant: variant,
    })
  } finally {
    await data.cleanup()
  }
})

it('skips releases requiring a newer core and incompatible stdio adapters before selecting a download', () => {
  const future = { ...release, tag: 'atomic-v9.0.0-r1', minimum_core_version: '99.0.0' }
  const old = { ...release, tag: 'atomic-v8.0.0-r1', adapter_version: 1 }
  expect(parseAtomicManifest({ schema_version: 1, releases: [future, old, release] }).releases).toEqual([
    release,
  ])
  expect(() =>
    parseAtomicManifest({ schema_version: 1, releases: [{ ...future, minimum_core_version: 'latest' }] })
  ).toThrow()
})

it.skipIf(process.platform === 'win32')(
  'accepts native --help with exit 2 and rejects an unrelated executable',
  async () => {
    const data = await makeTmpDataFolder()
    try {
      const exe = join(data.root, variant.executable)
      await mkdir(join(data.root, 'native'))
      const ctx = { platform: process.platform, env: process.env } as EngineContext
      const selected = { tag: release.tag, published_at: null, atomicRelease: release }
      await writeFile(
        exe,
        '#!/bin/sh\ntest "$1" = --help || exit 9\necho "usage: strata-poly --serve" >&2\nexit 2\n'
      )
      await chmod(exe, 0o755)
      await descriptor.probe(data.root, ctx, variant.target, selected)
      await writeFile(exe, '#!/bin/sh\necho wrong\n')
      await expect(descriptor.probe(data.root, ctx, variant.target, selected)).rejects.toThrow('advertise')
    } finally {
      await data.cleanup()
    }
  }
)

it('allows a second qualified GGUF model from the manifest', () => {
  const quant = { ...variant.quants[0]!, model_id: 'Lab/Another-Q4', model_repo: 'Lab/Another-GGUF' }
  const next = { ...variant, quants: [...variant.quants, quant] }
  expect(
    parseAtomicManifest({ schema_version: 1, releases: [{ ...release, variants: [next] }] }).releases[0]
      ?.variants[0]?.quants
  ).toContainEqual(quant)
})

const r2 = {
  worker: 'DS41_POLY 1 B40 VERIFY_SWAP' as const,
  micro_revision: '931c0558b3d0e441276e4f3b8ae09a1ed9370cf8',
  model_id: 'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS',
  micro: {
    name: 'micro1214-59d18299467d.bin',
    size: 583356,
    sha256: '59d18299467d1a79f02b4c857a66101bbc2be816a7cee8ab4191d318d0196934',
  },
  draft_revision: '9186e7a54f02a25b8853b21ce8af438806eaf36f',
}

it('DeepSeek R2 accepts only the pinned shared worker profile and keeps it out of release records', () => {
  const base = parseAtomicManifest(fixture)
  const parse = (deepseek_r2: unknown) => parseAtomicManifest({ ...fixture, deepseek_r2 })
  expect(parse(r2)).toEqual({ ...base, deepseek_r2: r2 })
  const both = { ...r2, uncensored: r2Uncensored }
  expect(parse(both).deepseek_r2).toEqual(both)
  const extended = { ...both, additional_weights: r2AdditionalWeights }
  expect(parse(extended)).toEqual({ ...base, deepseek_r2: extended })
  const disabled = { ...r2Uncensored, micro: false } as const
  for (const profile of [both, extended]) {
    const legacyProfile = { ...profile, uncensored: disabled }
    expect(parse(legacyProfile).deepseek_r2).toEqual(legacyProfile)
    expect(r2Layout(parse(legacyProfile).deepseek_r2, disabled.model_id)?.micro).toBe(false)
    expect(r2Layout(parse(legacyProfile).deepseek_r2, r2ModelId)?.micro).toBe(true)
  }
  const current = r2Uncensored.model_id.replace('IQ2_XXS', 'v2-IQ2_XS')
  const legacy = current.replace('-v2-', '-')
  const partial = { ...r2AdditionalWeights }
  delete partial[current]
  for (const additional_weights of [
    partial,
    { ...partial, [legacy]: r2AdditionalWeights[current] },
    { ...r2AdditionalWeights, [current]: '0'.repeat(64) },
    { ...r2AdditionalWeights, [r2ModelId]: r2AdditionalWeights[current] },
    null,
  ])
    expect(parse({ ...both, additional_weights })).toEqual(base)
  expect(parse({ ...r2, additional_weights: r2AdditionalWeights })).toEqual(base)
  for (const change of [
    { micro: 'true' },
    { micro: null },
    { weights_sha256: 'f'.repeat(64) },
    { model_id: r2.model_id },
  ]) {
    expect(parse({ ...r2, uncensored: { ...r2Uncensored, ...change } })).toEqual(base)
  }
  for (const change of [
    { worker: 'DS41_POLY 2' },
    { micro_revision: 'f'.repeat(40) },
    { model_id: r2.model_id + '-other' },
    { archive: { sha256: '0'.repeat(64) } },
    { micro: { ...r2.micro, size: r2.micro.size + 1 } },
    { draft_revision: 'f'.repeat(40) },
    { args: ['--serve'] },
  ])
    expect(parse({ ...r2, ...change })).toEqual(base)
  expect(() =>
    parseAtomicManifest({
      ...fixture,
      releases: [{ ...release, variants: [{ ...variant, deepseek_r2: r2 }] }],
    })
  ).toThrow(/variant/)
})

it('DeepSeek R2 resolves only the pinned catalog IDs present in each profile', () => {
  const both = { ...r2, uncensored: r2Uncensored }
  const expanded = { ...both, additional_weights: r2AdditionalWeights }
  expect(Object.keys(r2AdditionalWeights)).toHaveLength(6)
  for (const uncensored of [false, true]) {
    const original = uncensored ? r2Uncensored.model_id : r2ModelId
    const model_repo = original.replace('IQ2_XXS', 'GGUF')
    for (const quant of ['IQ2_XXS', 'IQ1_M', 'IQ2_XS', 'Q2_K-Fast']) {
      const v2 = uncensored && (quant === 'IQ2_XS' || quant === 'Q2_K-Fast')
      const id = original.replace('IQ2_XXS', (v2 ? 'v2-' : '') + quant)
      const expected = {
        model_repo,
        quant,
        uncensored,
        micro: true,
        weights_sha256:
          id === r2ModelId
            ? '9904b1d5f067bd85f147feadf16423c0685f72f5f1094ed52fd4e4d7c806a008'
            : id === r2Uncensored.model_id
              ? r2Uncensored.weights_sha256
              : r2AdditionalWeights[id],
      }
      expect(r2Layout(undefined, id)).toBeUndefined()
      expect(r2Layout(r2, id)).toEqual(id === r2ModelId ? expected : undefined)
      expect(r2Layout(both, id)).toEqual(id === original ? expected : undefined)
      expect(r2Layout(expanded, id)).toEqual(expected)
      if (v2) expect(r2Layout(expanded, id.replace('-v2-', '-'))).toBeUndefined()
    }
  }
  const id = r2ModelId.replace('IQ2_XXS', 'IQ1_M')
  expect(r2Layout({ ...expanded, additional_weights: { [id]: '0'.repeat(64) } }, id)).toBeUndefined()
  expect(r2Layout(expanded, 'constructor')).toBeUndefined()
})

it('keeps extra quants separate from the immutable release and rejects ambiguous or invalid pins', () => {
  const quant = { ...variant.quants[0]!, model_id: 'Lab/Extra' }
  const group = { tag: release.tag, targets: [variant.target], quants: [quant] }
  const parse = (extra_quants: unknown) => parseAtomicManifest({ ...fixture, extra_quants })
  expect(parse([group])).toEqual({ ...parseAtomicManifest(fixture), extra_quants: [group] })
  for (const invalid of [
    {},
    [group, group],
    [{ ...group, tag: 'atomic-v1.2.3-r9' }],
    [{ ...group, targets: [] }],
    [{ ...group, targets: [variant.target, variant.target] }],
    [{ ...group, targets: ['windows-x86_64-cuda13'] }],
    [{ ...group, quants: [] }],
    [{ ...group, quants: variant.quants }],
    [{ ...group, quants: [{ ...quant, weights: [{ size: 7, sha256: 'bad' }] }] }],
    [{ ...group, quants: [{ ...quant, runtime: 'maya-ds4', mtp: false }] }],
  ])
    expect(() => parse(invalid)).toThrow(/extra quants/)
  const future = { ...release, minimum_core_version: '99.0.0' }
  expect(parseAtomicManifest({ ...fixture, releases: [future], extra_quants: [group] }).extra_quants).toEqual(
    []
  )
})

it.each(['linux', 'windows'])('accepts only pinned v3 Maya quants in a dual CUDA 13 archive on %s', (os) => {
  const companion = { ...variant.quants[0]!.weights[0]!, name: 'side.gguf' }
  const quant = {
    ...variant.quants[0]!,
    model_id: 'Lab/Flash',
    runtime: 'maya-ds4',
    mtp: false,
    dspark: [companion],
    projectors: [companion],
  }
  const cuda = {
    ...variant,
    target: os + '-x86_64-cuda13',
    executable: os === 'linux' ? 'strata-poly' : 'strata-poly.exe',
    maya_executable: os === 'linux' ? 'maya-ds4' : 'maya-ds4.exe',
    minimum_driver: '580.65',
    gpu_architectures: ['sm_120'],
    quants: [...variant.quants, quant],
  }
  const parse = (change: object = {}, adapter_version = 3) =>
    parseAtomicManifest({
      schema_version: 1,
      releases: [{ ...release, adapter_version, variants: [{ ...cuda, ...change }] }],
    })
  expect(parse().releases[0]?.variants[0]?.quants).toEqual(cuda.quants)
  expect(() => parse({}, 2)).toThrow()
  expect(() => parse({ target: os + '-x86_64-cuda12' })).toThrow()
  expect(() => parse({ maya_executable: '../worker' })).toThrow()
  expect(() => parse({ quants: [{ ...quant, dspark: [{ ...companion, name: '../draft.gguf' }] }] })).toThrow()
  expect(() => parse({ quants: [{ ...quant, projectors: [{ ...companion, sha256: 'bad' }] }] })).toThrow()
})

it('accepts complete alternative weight sets only for existing quants on matching targets', () => {
  const quant = variant.quants[0]!
  const layout = {
    tag: release.tag,
    targets: [variant.target],
    model_id: quant.model_id,
    weights: [
      { size: 4, sha256: 'a'.repeat(64) },
      { size: 5, sha256: 'b'.repeat(64) },
    ],
  }
  const parse = (extra_weight_layouts: unknown) => parseAtomicManifest({ ...fixture, extra_weight_layouts })
  const other = { ...layout, weights: [{ size: 4, sha256: 'c'.repeat(64) }, layout.weights[1]!] }
  expect(parse([layout, other])).toEqual({
    ...parseAtomicManifest(fixture),
    extra_weight_layouts: [layout, other],
  })
  for (const invalid of [
    {},
    [null],
    [layout, layout],
    [{ ...layout, tag: 'atomic-v1.2.3-r9' }],
    [{ ...layout, targets: [] }],
    [{ ...layout, targets: [variant.target, variant.target] }],
    [{ ...layout, targets: ['windows-x86_64-cuda13'] }],
    [{ ...layout, model_id: 'Other/Id' }],
    [{ ...layout, weights: [] }],
    [{ ...layout, weights: quant.weights }],
    [{ ...layout, weights: [{ size: 1, sha256: 'bad' }] }],
  ])
    expect(() => parse(invalid)).toThrow(/weight layout/)
})

it('pins the DFlash2 directory to one immutable CUDA Auto 3 revision', () => {
  const dflash2 = {
    'repo': 'AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF',
    'revision': 'a'.repeat(40),
    'LICENSE': { size: 11539, sha256: 'd'.repeat(64) },
    'config.json': { size: 2072, sha256: 'b'.repeat(64) },
    'model.safetensors': { size: 790326352, sha256: 'c'.repeat(64) },
  }
  const cuda = {
    ...variant,
    target: 'linux-x86_64-cuda13',
    minimum_driver: '580.12',
    gpu_architectures: ['sm_89'],
    mtp_args: ['--spec-auto'],
    dflash2,
  }
  const parse = (v: unknown) =>
    parseAtomicManifest({ schema_version: 1, releases: [{ ...release, variants: [v] }] })
  const assets = descriptor.archives(parse(cuda), cuda.target)
  expect(assets.slice(1)).toEqual(
    (['config.json', 'model.safetensors', 'LICENSE'] as const).map((name) => ({
      url: `https://huggingface.co/${dflash2.repo}/resolve/${dflash2.revision}/dflash2/${name}`,
      name,
      dataDirectory: 'dflash2',
      unpackedBytes: 0,
      ...dflash2[name],
    }))
  )
  expect(() => parse({ ...variant, dflash2 })).toThrow()
  expect(() => parse({ ...cuda, mtp_args: [] })).toThrow()
  for (const change of [
    { revision: 'main' },
    { repo: 'other/repo' },
    { LICENSE: undefined },
    { 'config.json': null },
    { 'model.safetensors': {} },
  ])
    expect(() => parse({ ...cuda, dflash2: { ...dflash2, ...change } })).toThrow()
})

it.each(['linux', 'windows'])('gates Nano Auto behind the CUDA 13 v4 adapter on %s', (os) => {
  const nano = {
    ...variant.quants[0]!,
    model_id: 'Lab/Nano',
    runtime: 'nemochonk',
    dflash2: variant.quants[0]!.weights[0]!,
    context_length: 32768,
    reasoning: true,
    tools: false,
    mtp: false,
  }
  const cuda = {
    ...variant,
    target: os + '-x86_64-cuda13',
    minimum_driver: '580.65',
    gpu_architectures: ['sm_89'],
    quants: [nano],
  }
  const parse = (quant = {}, adapter_version = 4, target = cuda.target) =>
    parseAtomicManifest({
      schema_version: 1,
      releases: [
        { ...release, adapter_version, variants: [{ ...cuda, target, quants: [{ ...nano, ...quant }] }] },
      ],
    })
  expect(parse().releases[0]?.variants[0]?.quants).toEqual([nano])
  expect(parse({ context_length: 2_097_152 }).releases[0]?.variants[0]?.quants[0]?.context_length).toBe(
    2_097_152
  )
  expect(() => parse({}, 3)).toThrow()
  expect(() => parse({}, 4, os + '-x86_64-cuda12')).toThrow()
  for (const bad of [
    { context_length: 2_147_483_647 - 2048 + 1 },
    { context_length: 1 },
    { dflash2: { size: 1, sha256: 'bad' } },
    { runtime: 'maya-ds4' },
    { tools: true },
    { mtp: true },
    { reasoning: false },
    { weights: [] },
    { dspark: [] },
  ])
    expect(() => parse(bad)).toThrow()
})

const muse = {
  ...variant.quants[0]!,
  model_id: 'AtomicChat/Muse-Glimmer-1.5-30B-IQ4_XS',
  model_repo: 'AtomicChat/Muse-Glimmer-1.5-30B-GGUF',
  runtime: 'muse-glimmer',
  context_length: 32768,
  reasoning: false,
  tools: true,
  mtp: false,
}
const museDraft = { ...muse.weights[0]!, revision: '619390072127e77440c743b493326064e7d00146' }
const nano = {
  ...muse,
  model_id: 'AtomicChat/NemoChonk-Nano-95B-A7B-Preview-IQ2_M',
  model_repo: 'AtomicChat/NemoChonk-Nano-95B-A7B-GGUF',
  runtime: 'nemochonk',
  reasoning: true,
  tools: true,
  context_length: 1048576,
  dflash2: { ...muse.weights[0]!, revision: '2c976a2ae843a4847bb681f62ece2e378c495f6e' },
}
const parseV5 = (change: object, adapter_version = 5) =>
  parseAtomicManifest({
    schema_version: 1,
    releases: [
      {
        tag: 'atomic-v0.1.66-r16',
        minimum_core_version: '0.26.10',
        adapter_version,
        variants: [{ ...variant, ...change }],
      },
    ],
  })
const assetsFor = (names: string[]) => ({
  repo: muse.model_repo,
  revision: '2c196a1998a5cc4555840d64655386d1014014ea',
  files: names.map((name) => ({ ...muse.weights[0]!, name })),
})

it.each([
  { target: 'macos-arm64-metal', names: ['selector.bin', 'vocab.bin'] },
  { target: 'linux-x86_64-cuda13', names: ['muse-rep.bin', 'selector.bin'] },
  { target: 'windows-x86_64-cuda13', names: ['muse-rep.bin'] },
])('v5 installs just the pinned Muse assets alongside the worker for $target', ({ target, names }) => {
  const assets = assetsFor(names)
  const windows = target.startsWith('windows-')
  const metal = target.startsWith('macos-')
  const cudaId = 'AtomicChat/Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS'
  const base = { ...muse, model_id: metal ? muse.model_id : cudaId }
  const qualified = windows ? base : { ...base, dflash2: museDraft }
  const v = {
    target,
    minimum_driver: '580.65',
    muse_assets: assets,
    quants: [qualified, nano],
  }
  const manifest = parseV5(v)
  const legacy = { ...qualified, tools: false, context_length: 4096 }
  const previous = parseV5({ ...v, quants: [legacy, nano] })
  expect(previous.releases[0]?.variants[0]?.quants[0]).toEqual(legacy)
  expect(descriptor.archives(manifest, target).slice(1)).toEqual(
    assets.files.map((file) => ({
      ...file,
      dataDirectory: 'muse-assets',
      unpackedBytes: 0,
      url: `https://huggingface.co/${assets.repo}/resolve/${assets.revision}/muse-assets/${file.name}`,
    }))
  )
  expect(() => parseV5(v, 4)).toThrow()
  const wrongId = metal ? cudaId : muse.model_id
  expect(() => parseV5({ ...v, quants: [{ ...qualified, model_id: wrongId }] })).toThrow()
  expect(() => parseV5({ ...v, quants: [windows ? { ...base, dflash2: museDraft } : base] })).toThrow()
  const { dflash2: draft, ...withoutDraft } = nano
  expect(() => parseV5({ ...v, quants: [qualified, withoutDraft] })).toThrow()
  const split = { ...nano, model_id: nano.model_id.replace('IQ2_M', 'MXFP4_MOE'), dflash2: draft }
  expect(() => parseV5({ ...v, quants: [qualified, split] })).toThrow()
  const shards = { ...split, weights: [...nano.weights, ...nano.weights] }
  const parseSplit = () => parseV5({ ...v, quants: [qualified, shards] })
  if (metal) expect(parseSplit).toThrow()
  else expect(parseSplit).not.toThrow()
  for (const bad of [
    undefined,
    { ...assets, repo: 'Lab/Other' },
    { ...assets, revision: 'main' },
    assetsFor(['../selector.bin']),
    assetsFor(names.slice(1)),
    assetsFor([...names, names[0]!]),
    { ...assets, files: assets.files.map((f) => ({ ...f, sha256: 'bad' })) },
  ])
    expect(() => parseV5({ ...v, muse_assets: bad })).toThrow()
})

it('preserves the Nano tools flag in both current and earlier v5 manifests', () => {
  for (const tools of [true, false]) {
    const manifest = parseV5({ quants: [{ ...nano, tools }] })
    expect(manifest.releases[0]?.variants[0]?.quants[0]?.tools).toBe(tools)
  }
  expect(() => parseV5({ quants: [{ ...nano, tools: 'true' }] })).toThrow()
})

it('v5 rejects unqualified capabilities, target layouts and mutable draft paths', () => {
  const muse_assets = assetsFor(['selector.bin', 'vocab.bin'])
  for (const change of [
    { reasoning: true },
    { tools: false },
    { tools: 'true' },
    { mtp: true },
    { dspark: [] },
    { context_length: 4096 },
    { context_length: 32769 },
    { tools: false, context_length: 4097 },
    { dflash2: nano.dflash2 },
    { dflash2: muse.weights[0] },
    { dflash2: { ...museDraft, revision: 'main' } },
  ])
    expect(() => parseV5({ muse_assets, quants: [{ ...muse, dflash2: museDraft, ...change }] })).toThrow()
  for (const change of [
    { model_repo: 'Lab/Other' },
    { weights: [...nano.weights, ...nano.weights] },
    { dflash2: museDraft },
    { dflash2: nano.weights[0] },
    { dflash2: { ...nano.dflash2, sha256: 'bad' } },
  ])
    expect(() => parseV5({ quants: [{ ...nano, ...change }] })).toThrow()
  expect(() => parseV5({ target: 'linux-x86_64-cuda12', minimum_driver: '580', quants: [nano] })).toThrow()
})

it.skipIf(process.platform === 'win32')('v5 probes both Auto modes on Metal', async () => {
  const data = await makeTmpDataFolder()
  try {
    const manifest = parseV5({
      muse_assets: assetsFor(['selector.bin', 'vocab.bin']),
      quants: [{ ...muse, dflash2: museDraft }, nano],
    })
    const selected = descriptor.release(manifest)!
    const exe = join(data.root, variant.executable)
    await mkdir(join(data.root, 'native'))
    const probe = async (flags: string) => {
      await writeFile(
        exe,
        '#!/bin/sh\necho "--serve --auto --no-draft --nemochonk --eos-ids ' + flags + '" >&2\nexit 2\n',
        { mode: 0o755 }
      )
      await descriptor.probe(
        data.root,
        { platform: process.platform, env: process.env } as EngineContext,
        variant.target,
        selected
      )
    }
    await expect(probe('--context-cap')).rejects.toThrow('Muse Auto')
    await expect(probe('--muse-assets')).rejects.toThrow('context negotiation')
    await probe('--muse-assets --context-cap')
  } finally {
    await data.cleanup()
  }
})
