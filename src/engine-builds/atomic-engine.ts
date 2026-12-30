import { nativeLibraryEnv } from '../runtime/shared/index.js'
import { execFile } from 'node:child_process'
import { access, lstat, readFile, readdir, realpath, writeFile } from 'node:fs/promises'
import { constants } from 'node:fs'
import { dirname, join, relative } from 'node:path'
import { isDeepStrictEqual, promisify } from 'node:util'
import { CORE_VERSION } from '../version.js'
import type { StrataHostFacts } from '../runtime/strata/index.js'
import type { Build, EngineDescriptor } from './engines.js'

const repo = 'AtomicBot-ai/atomic-engine'
const modelId = /^[a-zA-Z0-9_-][\w.-]*\/[a-zA-Z0-9_-][\w.-]*$/
const targets = [
  'macos-arm64-metal',
  'windows-x86_64-cuda13',
  'linux-x86_64-cuda13',
  'windows-x86_64-cuda12',
  'linux-x86_64-cuda12',
]
const stable = /^atomic-v(\d+)\.(\d+)\.(\d+)-r([1-9]\d*)$/
const record = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
const version = (v: unknown): v is string => typeof v === 'string' && /^\d+(?:\.\d+)*$/.test(v)
const filePath = (v: unknown): v is string =>
  typeof v === 'string' && v.split('/').every((s) => /^[a-zA-Z0-9_-][a-zA-Z0-9._-]*$/.test(s))
export interface AtomicFilePin {
  size: number
  sha256: string
}
interface Archive extends AtomicFilePin {
  name: string
}
export interface AtomicCompanion extends AtomicFilePin {
  name: string
}
export interface AtomicQuant {
  runtime?: 'maya-ds4' | 'nemochonk' | 'muse-glimmer'
  dflash2?: AtomicFilePin & { revision?: string }
  dspark?: AtomicCompanion[]
  projectors?: AtomicCompanion[]
  engram?: AtomicCompanion[]
  model_repo: string
  model_id: string
  weights: AtomicFilePin[]
  /** Only on the active build. Each entry is one complete, ordered set of files. */
  alternativeWeights?: AtomicFilePin[][]
  context_length: number
  resident_weight_bytes?: number
  tools: boolean
  reasoning: boolean
  mtp: boolean
}
export const QWEN_DRAFT_FILES = ['config.json', 'model.safetensors'] as const
const draftRepo = 'AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF'
const museRepo = 'AtomicChat/Muse-Glimmer-1.5-30B-GGUF'
const nanoRepo = 'AtomicChat/NemoChonk-Nano-95B-A7B-GGUF'
const museFiles = new Map([
  ['macos-arm64-metal', ['selector.bin', 'vocab.bin']],
  ['linux-x86_64-cuda13', ['muse-rep.bin', 'selector.bin']],
  ['windows-x86_64-cuda13', ['muse-rep.bin']],
])
interface DFlash2 {
  'repo': string
  'revision': string
  'config.json': AtomicFilePin
  'model.safetensors': AtomicFilePin
  'LICENSE': AtomicFilePin
}
export const r2ModelId = 'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS'
export const r2Uncensored = {
  model_id: 'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS',
  model_repo: 'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF',
  weights_sha256: 'ad8f2177b0ceb93efe3121115d9cad21ab79bc14a92ad26762d5484dbe04e045',
  micro: true,
} as const
const legacyR2Uncensored = { ...r2Uncensored, micro: false } as const

// SHA-256 of the seven ordered shard digests followed by DSpark, joined by commas.
// The two older Uncensored layouts without the v2 suffix are not qualified.
export const r2AdditionalWeights: Readonly<Record<string, string>> = Object.freeze({
  'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS':
    'e71bfe26b3658d2a55af6824c87b0f7d2c056eb5ed7fcac2b727dbab7e6ad605',
  'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast':
    'b4a8f10e8ee18b3c17ba405411a2a1e24e37576d5720381fd4ebd603eb0ce055',
  'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M':
    'f4be5c1e7e9318d3fa5be55cb60a2bcd92f2c93857015247c89613e2e62bf34f',
  'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-v2-IQ2_XS':
    'ca5f3458d54f21695275c41c19ff8093fce4d55436df94fb57f8def4c98921d3',
  'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-v2-Q2_K-Fast':
    'd39eadbb52af10644bab2564d843714f054f0f61cc216a0dae6a826eb2d41b25',
  'AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ1_M':
    '3e1767db5ba71956e322050a8b4e4afa52c0d3c55667f5ac2b0b46ab6468cad1',
})

interface DeepSeekR2 {
  uncensored?: typeof r2Uncensored | typeof legacyR2Uncensored
  additional_weights?: Record<string, string>
  worker: 'DS41_POLY 1 B40 VERIFY_SWAP'
  micro_revision: string
  model_id: string
  micro: Archive
  draft_revision: string
}

// Require the exact shared-worker protocol and data revisions from the catalog.
const deepSeekR2V1: DeepSeekR2 = {
  worker: 'DS41_POLY 1 B40 VERIFY_SWAP' as const,
  micro_revision: '931c0558b3d0e441276e4f3b8ae09a1ed9370cf8',
  model_id: r2ModelId,
  micro: {
    name: 'micro1214-59d18299467d.bin',
    size: 583356,
    sha256: '59d18299467d1a79f02b4c857a66101bbc2be816a7cee8ab4191d318d0196934',
  },
  draft_revision: '9186e7a54f02a25b8853b21ce8af438806eaf36f',
}

/** Catalog eligibility only. The installed worker must also advertise each additional quant. */
export function r2Layout(profile: AtomicVariant['deepseek_r2'], id: string) {
  if (!profile || profile.model_id !== r2ModelId) return
  const uncensored = id.includes('-Uncensored-')
  const checkpoint = profile.uncensored?.micro ? r2Uncensored : legacyR2Uncensored
  if (uncensored && !isDeepStrictEqual(profile.uncensored, checkpoint)) return
  let weights_sha256: string
  if (id === r2ModelId) weights_sha256 = '9904b1d5f067bd85f147feadf16423c0685f72f5f1094ed52fd4e4d7c806a008'
  else if (id === r2Uncensored.model_id) weights_sha256 = r2Uncensored.weights_sha256
  else {
    const digest = r2AdditionalWeights[id]
    if (typeof digest !== 'string' || profile.additional_weights?.[id] !== digest) return
    weights_sha256 = digest
  }
  return {
    quant: id.replace(/^.*-GSQ-RCO-(?:v2-)?/, ''),
    uncensored,
    micro: !uncensored || checkpoint.micro,
    weights_sha256,
    model_repo: uncensored ? r2Uncensored.model_repo : 'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF',
  }
}

export interface AtomicVariant {
  /** Optional profile from the current catalog, never part of a persisted build. */
  deepseek_r2?: DeepSeekR2
  dflash2?: DFlash2
  muse_assets?: { repo: string; revision: string; files: AtomicCompanion[] }
  target: string
  engine: Archive
  executable: string
  maya_executable?: string
  minimum_driver?: string
  gpu_architectures: string[]
  quants: AtomicQuant[]
  args: string[]
  mtp_args: string[]
  mtp_off_args?: string[]
}
export interface AtomicRelease {
  tag: string
  minimum_core_version: string
  adapter_version: number
  variants: AtomicVariant[]
}
export interface AtomicManifest {
  deepseek_r2?: DeepSeekR2
  schema_version: 1
  releases: AtomicRelease[]
  extra_weight_layouts?: { tag: string; targets: string[]; model_id: string; weights: AtomicFilePin[] }[]
  extra_quants?: { tag: string; targets: string[]; quants: AtomicQuant[] }[]
}

function pin(v: unknown): v is AtomicFilePin {
  return (
    record(v) &&
    Number.isSafeInteger(v.size) &&
    Number(v.size) > 0 &&
    typeof v.sha256 === 'string' &&
    /^[a-f0-9]{64}$/.test(v.sha256)
  )
}
function archive(v: unknown): v is Archive {
  return record(v) && filePath(v.name) && !v.name.includes('/') && pin(v)
}
function companions(value: unknown, limit: number) {
  return (
    value === undefined ||
    (Array.isArray(value) &&
      value.length <= limit &&
      value.every((p) => archive(p) && p.name.toLowerCase().endsWith('.gguf')))
  )
}
function validMuseAssets(value: unknown, target: string) {
  const required = museFiles.get(target)
  if (
    !required ||
    !record(value) ||
    value.repo !== museRepo ||
    value.revision !== '2c196a1998a5cc4555840d64655386d1014014ea'
  )
    return false
  const files = value.files
  return (
    Array.isArray(files) &&
    files.length === required.length &&
    files.every(archive) &&
    required.every((name, i) => files[i]?.name === name)
  )
}

function validRuntime(q: Record<string, unknown>, maya: boolean, adapter: number, target: string) {
  const nano = q.runtime === 'nemochonk'
  const muse = q.runtime === 'muse-glimmer'
  if (adapter === 5 && ((q.model_repo === nanoRepo) !== nano || (q.model_repo === museRepo) !== muse))
    return false
  if (nano || muse) {
    if (adapter === 4 ? !nano || !target.endsWith('-cuda13') : adapter !== 5 || !museFiles.has(target))
      return false
    if (
      q.mtp !== false ||
      (adapter === 4 && q.tools !== false) ||
      q.reasoning !== nano ||
      ['dspark', 'projectors', 'engram'].some((k) => k in q)
    )
      return false
    if ((muse || target === targets[0]) && (!Array.isArray(q.weights) || q.weights.length !== 1)) return false
    // Earlier v5 installs pin Muse to 4K without tool calling.
    if (muse && q.context_length !== (q.tools ? 32768 : 4096)) return false
    // Nano positions include batch padding and must fit a signed 32-bit index.
    if (Number(q.context_length) < 2 || Number(q.context_length) > 2_147_483_647 - 2048) return false
    if (adapter === 4) return !('dflash2' in q) || (pin(q.dflash2) && !('revision' in q.dflash2))
    // Auto selects a preset from the target and exact weight layout. Only Windows Muse uses repeat alone.
    const metal = target === targets[0]
    if (muse) {
      const suffix = metal ? 'IQ4_XS' : 'GSQ-RCO-7460M-IQ2_XXS_XS'
      if (q.model_id !== 'AtomicChat/Muse-Glimmer-1.5-30B-' + suffix) return false
      if (target.startsWith('windows-')) return !('dflash2' in q)
    } else {
      const prefix = 'AtomicChat/NemoChonk-Nano-95B-A7B-Preview-'
      const single = q.model_id === prefix + 'IQ2_M'
      if (!single && (metal || (q.model_id !== prefix + 'Q4_K_M' && q.model_id !== prefix + 'MXFP4_MOE')))
        return false
      if (!Array.isArray(q.weights) || q.weights.length !== (single ? 1 : 2)) return false
    }
    return (
      pin(q.dflash2) &&
      'revision' in q.dflash2 &&
      q.dflash2.revision ===
        (muse ? '619390072127e77440c743b493326064e7d00146' : '2c976a2ae843a4847bb681f62ece2e378c495f6e')
    )
  }
  if ('dflash2' in q) return false
  if (q.runtime === 'maya-ds4')
    return (
      maya &&
      q.mtp === false &&
      companions(q.dspark, 1) &&
      companions(q.projectors, 1) &&
      companions(q.engram, 32)
    )
  return !['runtime', 'dspark', 'projectors', 'engram'].some((k) => k in q)
}

function validQuant(q: unknown, maya: boolean, adapter: number, target: string) {
  return (
    record(q) &&
    typeof q.model_id === 'string' &&
    modelId.test(q.model_id) &&
    typeof q.model_repo === 'string' &&
    modelId.test(q.model_repo) &&
    !('structured_output' in q) &&
    !('alternativeWeights' in q) &&
    validRuntime(q, maya, adapter, target) &&
    Array.isArray(q.weights) &&
    q.weights.length > 0 &&
    q.weights.every(pin) &&
    (q.resident_weight_bytes === undefined ||
      (Number.isSafeInteger(q.resident_weight_bytes) &&
        Number(q.resident_weight_bytes) > 0 &&
        Number(q.resident_weight_bytes) <= q.weights.reduce((sum, weight) => sum + weight.size, 0))) &&
    Number.isSafeInteger(q.context_length) &&
    Number(q.context_length) > 0 &&
    ['tools', 'reasoning', 'mtp'].every((k) => typeof q[k] === 'boolean')
  )
}
function argv(v: unknown): v is string[] {
  return (
    Array.isArray(v) &&
    v.every(
      (a) =>
        typeof a === 'string' &&
        !a.includes('\0') &&
        (!/[{}]/.test(a) || ['{weights}', '{context}'].includes(a))
    )
  )
}
function validVariant(v: unknown, adapter: number) {
  if (!record(v) || typeof v.target !== 'string') return false
  const target = v.target
  const cuda13 = v.target.endsWith('-cuda13')
  const maya =
    adapter >= 3 &&
    cuda13 &&
    v.maya_executable === (v.target.startsWith('windows-') ? 'maya-ds4.exe' : 'maya-ds4')
  return (
    targets.includes(v.target) &&
    archive(v.engine) &&
    filePath(v.executable) &&
    (/\.(zip|tar\.gz)$/.test(v.engine.name) || v.engine.name === v.executable) &&
    !('deepseek_r2' in v) &&
    !['server', 'python', 'control_dir', 'server_version', 'vision_args', 'picture_reader'].some(
      (k) => k in v
    ) &&
    Array.isArray(v.gpu_architectures) &&
    v.gpu_architectures.length &&
    v.gpu_architectures.every((a) => typeof a === 'string' && /^(apple-gpu|sm_\d+)$/.test(a)) &&
    (v.target === targets[0] || version(v.minimum_driver)) &&
    Array.isArray(v.quants) &&
    v.quants.length &&
    (maya
      ? /\.(zip|tar\.gz)$/.test(v.engine.name) && v.executable !== v.maya_executable
      : !('maya_executable' in v)) &&
    v.quants.every((q) => validQuant(q, maya, adapter, target)) &&
    (v.quants.some((q) => q.runtime === 'muse-glimmer')
      ? adapter === 5 && validMuseAssets(v.muse_assets, target)
      : !('muse_assets' in v)) &&
    new Set(v.quants.map((q) => q.model_id)).size === v.quants.length &&
    argv(v.args) &&
    v.args.includes('{weights}') &&
    v.args.includes('{context}') &&
    argv(v.mtp_args) &&
    (v.dflash2 === undefined ||
      (typeof v.target === 'string' &&
        v.target.endsWith('-cuda13') &&
        v.mtp_args.length === 1 &&
        v.mtp_args[0] === '--spec-auto' &&
        record(v.dflash2) &&
        v.dflash2.repo === draftRepo &&
        typeof v.dflash2.revision === 'string' &&
        /^[a-f0-9]{40}$/.test(v.dflash2.revision) &&
        pin(v.dflash2.LICENSE) &&
        pin(v.dflash2['config.json']) &&
        pin(v.dflash2['model.safetensors']))) &&
    (v.mtp_off_args === undefined || argv(v.mtp_off_args))
  )
}
export function atomicBuildKey(tag: string) {
  return stable.exec(tag)?.slice(1).map(Number) ?? null
}

export function parseAtomicManifest(raw: unknown): AtomicManifest {
  if (!record(raw) || raw.schema_version !== 1 || !Array.isArray(raw.releases))
    throw new Error('Invalid Atomic Engine manifest.')
  const releases: AtomicRelease[] = []
  const tags = new Set<string>()
  for (const r of raw.releases) {
    if (
      !record(r) ||
      typeof r.tag !== 'string' ||
      !stable.test(r.tag) ||
      tags.has(r.tag) ||
      !Number.isSafeInteger(r.adapter_version)
    )
      throw new Error('Invalid Atomic Engine release.')
    tags.add(r.tag)
    if (
      r.adapter_version !== 2 &&
      r.adapter_version !== 3 &&
      r.adapter_version !== 4 &&
      r.adapter_version !== 5
    )
      continue
    if (typeof r.minimum_core_version !== 'string' || !/^\d+\.\d+\.\d+$/.test(r.minimum_core_version))
      throw new Error('Invalid minimum Atomic Engine core version.')
    if (compareVersion(r.minimum_core_version, CORE_VERSION) > 0) continue
    if (
      !Array.isArray(r.variants) ||
      !r.variants.length ||
      !r.variants.every((v) => validVariant(v, Number(r.adapter_version))) ||
      new Set(r.variants.map((v) => v.target)).size !== r.variants.length
    )
      throw new Error('Invalid Atomic Engine variant.')
    releases.push({
      tag: r.tag,
      adapter_version: r.adapter_version,
      minimum_core_version: r.minimum_core_version,
      variants: r.variants,
    })
  }
  releases.sort((a, b) => compareVersion(b.tag, a.tag))
  const manifest: AtomicManifest = { schema_version: 1, releases }
  // A cached profile may explicitly disable MICRO for Uncensored. Require
  // the complete pinned layout for either policy.
  const profiles = [deepSeekR2V1]
  for (const uncensored of [r2Uncensored, legacyR2Uncensored]) {
    const both = { ...deepSeekR2V1, uncensored }
    profiles.push(both, { ...both, additional_weights: r2AdditionalWeights })
  }
  for (const profile of profiles) {
    if (isDeepStrictEqual(raw.deepseek_r2, profile)) {
      manifest.deepseek_r2 = structuredClone(profile)
      break
    }
  }
  if (raw.extra_weight_layouts !== undefined) {
    if (!Array.isArray(raw.extra_weight_layouts)) throw new Error('Invalid Atomic Engine weight layouts.')
    manifest.extra_weight_layouts = []
    const seen = new Set<string>()
    for (const layout of raw.extra_weight_layouts) {
      if (!record(layout) || typeof layout.tag !== 'string' || !tags.has(layout.tag))
        throw new Error('Unknown Atomic Engine release for weight layout.')
      const release = releases.find((r) => r.tag === layout.tag)
      if (!release) continue
      const { tag, targets, model_id, weights } = layout
      if (
        typeof model_id !== 'string' ||
        !Array.isArray(targets) ||
        !targets.length ||
        new Set(targets).size !== targets.length ||
        !Array.isArray(weights) ||
        !weights.length ||
        !weights.every(pin)
      )
        throw new Error('Invalid Atomic Engine weight layout.')
      for (const target of targets) {
        const variant = release.variants.find((v) => v.target === target)
        const quant = variant?.quants.find((q) => q.model_id === model_id)
        const digests = weights.map((p) => p.sha256).join(',')
        const key = [tag, target, model_id, digests].join('/')
        if (
          !quant ||
          quant.runtime ||
          !validQuant({ ...quant, weights }, false, release.adapter_version, target) ||
          quant.weights.map((p) => p.sha256).join(',') === digests ||
          seen.has(key)
        )
          throw new Error('Invalid or conflicting Atomic Engine weight layout.')
        seen.add(key)
      }
      manifest.extra_weight_layouts.push({ tag, targets, model_id, weights })
    }
  }
  if (raw.extra_quants === undefined) return manifest
  if (!Array.isArray(raw.extra_quants)) throw new Error('Invalid Atomic Engine extra quants.')
  manifest.extra_quants = []
  for (const group of raw.extra_quants) {
    if (!record(group) || typeof group.tag !== 'string' || !tags.has(group.tag))
      throw new Error('Unknown Atomic Engine release for extra quants.')
    const release = releases.find((r) => r.tag === group.tag)
    if (!release) continue // A newer adapter or Core is required.
    const { targets, quants } = group
    if (
      !Array.isArray(targets) ||
      !targets.length ||
      new Set(targets).size !== targets.length ||
      !Array.isArray(quants) ||
      !quants.length
    )
      throw new Error('Invalid Atomic Engine extra quants.')
    for (const target of targets) {
      const variant = release.variants.find((v) => v.target === target)
      const previous = manifest.extra_quants
        .filter((g) => g.tag === release.tag && g.targets.includes(target))
        .flatMap((g) => g.quants)
      // Reuse the worker, file pin and unique model ID rules of the installed variant.
      if (
        !variant ||
        !validVariant(
          { ...variant, quants: [...variant.quants, ...previous, ...quants] },
          release.adapter_version
        )
      )
        throw new Error('Invalid or conflicting Atomic Engine extra quants.')
    }
    manifest.extra_quants.push({ tag: release.tag, targets, quants })
  }
  return manifest
}
function compareVersion(a: string, b: string) {
  const x = a.match(/\d+/g)?.map(Number) ?? [],
    y = b.match(/\d+/g)?.map(Number) ?? []
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    const d = (x[i] ?? 0) - (y[i] ?? 0)
    if (d) return d
  }
  return 0
}
export function atomicDevice(v: AtomicVariant, h: StrataHostFacts) {
  const metal = v.target === targets[0]
  if (
    metal
      ? h.os !== 'macos' || h.arch !== 'arm64' || !h.osVersion || compareVersion(h.osVersion, '15') < 0
      : h.arch !== 'x64' ||
        !v.target.startsWith(h.os + '-x86_64-') ||
        (h.os === 'linux' && (!h.glibcVersion || compareVersion(h.glibcVersion, '2.35') < 0))
  )
    return
  return h.devices.find(
    (d) =>
      d.vendor === (metal ? 'apple' : 'nvidia') &&
      v.gpu_architectures.includes(d.architecture ?? '') &&
      (metal ||
        (d.ordinal !== undefined &&
          d.driverVersion &&
          compareVersion(d.driverVersion, v.minimum_driver!) >= 0))
  )
}
const run = promisify(execFile)
export const atomicEngineDescriptor: EngineDescriptor<AtomicManifest> = {
  release(m) {
    const r = m.releases[0]
    return r
      ? { tag: r.tag, published_at: null, min_core_version: r.minimum_core_version, atomicRelease: r }
      : null
  },
  async hostChoice(ctx, m) {
    if (m?.releases.length && ctx.strataHardware) {
      const host = await ctx.strataHardware()
      for (const r of m.releases) {
        const v = r.variants.find((v) => atomicDevice(v, host))
        if (v)
          return {
            backend_id: v.target,
            ladder: [v.target],
            reason: null,
            release: {
              tag: r.tag,
              published_at: null,
              min_core_version: r.minimum_core_version,
              atomicRelease: r,
            },
          }
      }
    }
    return {
      backend_id: null,
      ladder: [],
      reason: m?.releases.length
        ? 'No Atomic Engine build supports this hardware.'
        : 'Awaiting an Atomic Engine release.',
    }
  },
  archives(m, id, selected) {
    const r = selected?.atomicRelease ?? m.releases[0],
      v = r?.variants.find((v) => v.target === id)
    if (!v || !r) throw new Error('Missing Atomic Engine release variant.')
    const draft = v.dflash2
    const assets = v.muse_assets
    return [
      {
        ...v.engine,
        ...(!/\.(zip|tar\.gz)$/.test(v.engine.name) ? { singleExecutable: true } : {}),
        url: 'https://github.com/' + repo + '/releases/download/' + r.tag + '/' + v.engine.name,
      },
      ...(assets
        ? assets.files.map(({ name, size, sha256 }) => ({
            name,
            size,
            sha256,
            url: `https://huggingface.co/${assets.repo}/resolve/${assets.revision}/muse-assets/${name}`,
            dataDirectory: 'muse-assets',
            unpackedBytes: 0,
          }))
        : []),
      ...(draft
        ? ([...QWEN_DRAFT_FILES, 'LICENSE'] as const).map((name) => ({
            name,
            url: `https://huggingface.co/${draft.repo}/resolve/${draft.revision}/dflash2/${name}`,
            size: draft[name].size,
            sha256: draft[name].sha256,
            dataDirectory: 'dflash2',
            unpackedBytes: 0,
          }))
        : []),
    ]
  },
  async probe(dir, ctx, id, selected, signal) {
    const v = selected?.atomicRelease?.variants.find((v) => v.target === id)
    if (!v) throw new Error('Missing Atomic Engine variant.')
    for (const executable of [v.executable, ...(v.maya_executable ? [v.maya_executable] : [])]) {
      const actual = await realpath(join(dir, executable))
      if (relative(await realpath(dir), actual).startsWith('..') || !(await lstat(actual)).isFile())
        throw new Error('Invalid Atomic Engine executable.')
      await access(actual, constants.X_OK)
      const probeEnvironment = await nativeLibraryEnv(actual, ctx.platform, ctx.env)
      const help = await run(actual, ['--help'], {
        cwd: dirname(join(dir, executable)),
        timeout: 30000,
        signal,
        windowsHide: true,
        env: probeEnvironment,
      }).catch((error: NodeJS.ErrnoException & { stderr?: string }) => {
        // The native CLI prints usage to stderr and exits with status 2 for --help.
        if (Number(error.code) === 2) return { stdout: '', stderr: error.stderr ?? '' }
        throw error
      })
      if (!/--serve\b/.test(help.stdout + help.stderr))
        throw new Error('Atomic Engine does not advertise --serve.')
      if (
        executable === v.executable &&
        v.muse_assets &&
        !['--auto', '--muse-assets', '--eos-ids', '--no-draft'].every((flag) =>
          new RegExp(flag + '(?:\\s|$)').test(help.stdout + help.stderr)
        )
      )
        throw new Error('atomic-engine does not advertise Muse Auto.')
      if (
        executable === v.executable &&
        v.quants.some((q) => q.runtime === 'nemochonk') &&
        (!/--nemochonk\b/.test(help.stdout + help.stderr) ||
          !/--auto(?:\s|$)/.test(help.stdout + help.stderr))
      )
        throw new Error('Atomic Engine does not advertise Nano Auto.')
      if (
        executable === v.executable &&
        v.quants.some(
          (q) =>
            q.runtime === 'nemochonk' &&
            (q.context_length > 32768 || selected?.atomicRelease?.adapter_version === 5)
        ) &&
        !/--context-cap(?:\s|$)/.test(help.stdout + help.stderr)
      )
        throw new Error('Atomic Engine does not advertise Nano context negotiation.')
      if (
        executable === v.maya_executable &&
        !['--dspark', '--pack-info', '--vision'].every((flag) => (help.stdout + help.stderr).includes(flag))
      )
        throw new Error('Incompatible maya-ds4 worker.')
    }
  },
  async record(dir, info) {
    await writeFile(
      join(dir, 'install.json'),
      JSON.stringify({ release: info.atomicRelease, installed_at: info.installedAtMs }),
      { flag: 'wx' }
    )
    await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n', { flag: 'wx' })
  },
  async builds(ctx) {
    const builds: Build[] = []
    for (const tag of await readdir(ctx.root, { withFileTypes: true }).catch(() => [])) {
      if (!tag.isDirectory() || !stable.test(tag.name)) continue
      for (const variant of await readdir(join(ctx.root, tag.name), { withFileTypes: true }).catch(
        () => []
      )) {
        if (!variant.isDirectory() || !targets.includes(variant.name)) continue
        const dir = join(ctx.root, tag.name, variant.name)
        try {
          if (!(await lstat(join(dir, '.atomic-owned'))).isFile()) continue
          const row = JSON.parse(await readFile(join(dir, 'install.json'), 'utf8'))
          const release = parseAtomicManifest({ schema_version: 1, releases: [row.release] }).releases[0]
          const v = release?.variants.find((v) => v.target === variant.name)
          if (!v || release?.tag !== tag.name || !Number.isSafeInteger(row.installed_at)) continue
          builds.push({
            tag: tag.name,
            backend_id: v.target,
            origin: 'downloaded',
            dir,
            installed_at_ms: row.installed_at,
            published_at: null,
            immutable_sha256: v.engine.sha256,
            atomicVariant: v,
            atomicRelease: release,
            min_core_version: release.minimum_core_version,
          })
        } catch {
          /* Ignore incomplete installations. */
        }
      }
    }
    if (builds.length && ctx.strataHardware) {
      const host = await ctx.strataHardware()
      for (const build of builds) build.atomicHostCompatible = !!atomicDevice(build.atomicVariant!, host)
    }
    return builds
  },
  active: (builds) =>
    builds
      .filter((build) => build.atomicHostCompatible !== false)
      .sort((a, b) => compareVersion(b.tag, a.tag))[0],
}
