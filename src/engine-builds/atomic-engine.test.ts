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
