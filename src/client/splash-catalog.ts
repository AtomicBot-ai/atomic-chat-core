import { SPLASH_FAMILIES, SPLASH_FILE_ROLES, SPLASH_FORMATS } from '../contracts/index.js'
import type {
  SplashCatalogCollection,
  SplashCatalogFile,
  SplashCatalogFileSet,
  SplashCatalogProfile,
  SplashCatalogSource,
  SplashFamily,
} from '../contracts/index.js'
import type { AtomicModelCatalog } from './model-catalog.js'

const drafts: Record<SplashFamily, string> = {
  'Qwen4-35B-A3B': 'incoai/Qwen4-35B-A3B-DFlash2',
  'Qwen3.8-27B': 'incoai/Qwen3.8-27B-DFlash2',
  'Qwen3.6-35B-A3B': 'incoai/Qwen3.6-35B-A3B-DFlash2',
  'Qwen3.5-122B-A10B': 'incoai/Ornith-1.5-122B-DFlash2',
  'Qwen3.8-Flash-Next': 'incoai/Qwen3.8-Flash-Next-DFlash2',
  'Flint': 'incoai/Flint-DFlash2',
  'Inkling-2-Mini': 'incoai/Inkling-2-Mini-DFlash2',
}
const idPattern = /^[a-z0-9][a-z0-9._-]{0,199}$/
const repoPattern = /^[\w][\w.-]*\/[\w][\w.-]*$/
const sha256Pattern = /^[0-9a-f]{64}$/
const revisionPattern = /^[0-9a-f]{40}$/
const ggufShard = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/

function requireField(value: unknown, detail: string): asserts value {
  if (!value) throw new Error(`Invalid Splash catalog: ${detail}`)
}

function record(value: unknown, label: string): Record<string, unknown> {
  requireField(value !== null && typeof value === 'object' && !Array.isArray(value), label)
  return value as Record<string, unknown>
}

const text = (value: unknown): value is string => typeof value === 'string' && value.trim().length > 0
const oneOf = <T>(value: unknown, choices: readonly T[]): value is T => choices.includes(value as T)
const path = (value: unknown): value is string =>
  typeof value === 'string' &&
  !/[\\:]/.test(value) &&
  ![...value].some((char) => char.charCodeAt(0) < 32) &&
  value.split('/').every((part) => part && part !== '.' && part !== '..')

function readSource(raw: unknown) {
  const value = record(raw, 'source')
  requireField(
    text(value.repo) &&
      repoPattern.test(value.repo) &&
      text(value.revision) &&
      revisionPattern.test(value.revision) &&
      (value.license === undefined || text(value.license)) &&
      oneOf(value.access, ['public', 'gated-auto', 'gated-manual']),
    'source identity'
  )
  const files = record(value.files, 'source files')
  for (const [name, rawFile] of Object.entries(files)) {
    const file = record(rawFile, 'pinned file')
    requireField(
      path(name) &&
        typeof file.size === 'number' &&
        file.size > 0 &&
        Number.isSafeInteger(file.size) &&
        text(file.sha256) &&
        sha256Pattern.test(file.sha256),
      'file size, hash or path'
    )
  }
  return value as unknown as SplashCatalogSource
}

function readFiles(raw: unknown, source: SplashCatalogSource): SplashCatalogFile[] {
  requireField(Array.isArray(raw) && raw.length, 'empty file set')
  const seen = new Set<string>()
  return raw.map((entry: unknown) => {
    const file = record(entry, 'file')
    const name = file.install_path ?? file.path
    requireField(
      path(file.path) &&
        path(name) &&
        Object.hasOwn(source.files, file.path) &&
        oneOf(file.role, SPLASH_FILE_ROLES) &&
        !seen.has(name.toLowerCase()),
      'unbound, duplicate or invalid file'
    )
    seen.add(name.toLowerCase())
    return file as unknown as SplashCatalogFile
  })
}

function readSet(raw: unknown, sources: Record<string, SplashCatalogSource>) {
  const value = record(raw, 'file set')
  requireField(text(value.source) && Object.hasOwn(sources, value.source), 'unknown source')
  return { source: value.source, files: readFiles(value.files, sources[value.source]!) }
}

function validateWeights(files: SplashCatalogFile[], format: SplashCatalogProfile['format']) {
  const weights = files.filter(({ role }) => role === 'weight')
  requireField(weights.length, 'missing weights')
  if (format === 'gguf') {
    const parts = files.filter(({ role }) => role === 'weight' || role === 'ple')
    const names = parts.map(({ path, install_path }) => install_path ?? path)
    const shards = names.map((name) => ggufShard.exec(name))
    if (parts.length === 1 && names[0]!.endsWith('.gguf') && !shards[0]) return
    const stem = shards[0]?.[1]
    requireField(
      stem &&
        shards.every(
          (part, i) => part?.[1] === stem && Number(part[2]) === i + 1 && Number(part[3]) === parts.length
        ) &&
        parts.slice(0, -1).every(({ role }) => role === 'weight'),
      'missing or incorrect split GGUF shards'
    )
    return
  }
  const names = new Set(files.map(({ path, install_path }) => install_path ?? path))
  const tokenizer = (prefix: string) =>
    names.has(prefix + 'tokenizer.json') && names.has(prefix + 'tokenizer_config.json')
  requireField(
    names.has('config.json') && (tokenizer('') || tokenizer('tokenizer-compat/')),
    'missing checkpoint config or tokenizer'
  )
  requireField(weights.length === 1 || files.some(({ role }) => role === 'index'), 'missing checkpoint index')
}

function validateDraft(draft: SplashCatalogFileSet, source: SplashCatalogSource, family: SplashFamily) {
  requireField(source.repo === drafts[family], 'incorrect DFlash2 family')
  const mask = family === 'Qwen3.5-122B-A10B' || Object.hasOwn(source.files, 'mask_embedding.safetensors')
  requireField(
    draft.files.some(({ path, role }) => path === 'config.json' && role === 'config') &&
      draft.files.some(({ role }) => role === 'weight') &&
      (!mask ||
        draft.files.some(
          ({ path, role }) => path === 'mask_embedding.safetensors' && role === 'mask_embedding'
        )),
    'incomplete DFlash2 files'
  )
}

function repoOf(catalog: AtomicModelCatalog, model: string): string | undefined {
  if (!Object.hasOwn(catalog.models, model)) return
  const definition = catalog.models[model]!.definition
  const repo = definition.repo ?? definition.model_name
  if (typeof repo === 'string') return repo.toLowerCase()
}

function readProfile(
  value: unknown,
  sources: Record<string, SplashCatalogSource>,
  catalog: AtomicModelCatalog,
  catalogRepos: Set<string>
) {
  const profile = record(value, 'profile')
  requireField(
    text(profile.id) &&
      idPattern.test(profile.id) &&
      oneOf(profile.family, SPLASH_FAMILIES) &&
      oneOf(profile.format, SPLASH_FORMATS) &&
      text(profile.quant) &&
      profile.quant.toUpperCase() !== 'PTQ1_0' &&
      typeof profile.recommended === 'boolean',
    'unsupported profile identity, family, format or quant'
  )
  const target = readSet(profile.target, sources)
  const targetSource = sources[target.source]!
  validateWeights(target.files, profile.format)
  const draft = readSet(profile.draft, sources)
  validateDraft(draft, sources[draft.source]!, profile.family)

  if (profile.vision !== undefined) {
    const files = readFiles(record(profile.vision, 'vision').files, targetSource)
    const projectors = files.filter(({ role }) => role === 'projector')
    requireField(
      profile.family !== 'Flint' &&
        (profile.format === 'gguf'
          ? projectors.length === 1 && /(?:^|[-_/])mmproj(?:[-_.])/i.test(projectors[0]!.path)
          : files.some(({ role }) => role === 'vision_weight')),
      'incompatible vision files'
    )
  }
  if (profile.adapters !== undefined) {
    requireField(
      Array.isArray(profile.adapters) && profile.family === 'Qwen4-35B-A3B',
      'incompatible loop adapter'
    )
    for (const rawAdapter of profile.adapters) {
      const { files } = readSet(rawAdapter, sources)
      requireField(
        files.filter(({ role }) => role === 'config').length === 1 &&
          files.filter(({ role }) => role === 'weight').length === 1,
        'incomplete loop adapter'
      )
    }
  }

  const card = record(profile.card, 'Model Hub card')
  const repo = targetSource.repo.toLowerCase()
  if (card.model !== undefined) {
    requireField(
      text(card.model) &&
        repoOf(catalog, card.model) === repo &&
        (card.variant === undefined ||
          (text(card.variant) && Object.hasOwn(catalog.models[card.model]!.variants, card.variant))),
      'unknown Model Hub card or variant'
    )
  } else {
    requireField(
      !catalogRepos.has(repo) && card.id === `hf:${repo}` && text(card.title),
      'invalid standalone Model Hub card'
    )
  }
  return profile as unknown as SplashCatalogProfile
}

/** Read the optional, browser-safe Splash shelf and resolve every file to a pinned source. */
export function projectSplashCollection(catalog: AtomicModelCatalog): SplashCatalogCollection {
  const collection = catalog.collections['splash-models']
  if (collection === undefined)
    return { header: { schema_version: 1, splash_version: null }, sources: {}, profiles: [] }
  const raw = record(collection, 'collection')
  const header = record(raw.header, 'header')
  requireField(
    header.schema_version === 1 &&
      text(header.splash_version) &&
      /^\d+\.\d+\.\d+$/.test(header.splash_version),
    'unsupported collection version'
  )
  const sources = Object.fromEntries(
    Object.entries(record(raw.sources, 'sources')).map(([id, source]) => {
      requireField(idPattern.test(id), 'source ID')
      return [id, readSource(source)]
    })
  )
  requireField(Array.isArray(raw.profiles), 'profiles')
  const catalogRepos = new Set(Object.keys(catalog.models).flatMap((model) => repoOf(catalog, model) ?? []))
  const profiles: SplashCatalogProfile[] = []
  const ids = new Set<string>()
  for (const value of raw.profiles as unknown[]) {
    const profile = readProfile(value, sources, catalog, catalogRepos)
    requireField(!ids.has(profile.id), 'duplicate profile')
    ids.add(profile.id)
    profiles.push(profile)
  }
  return structuredClone({
    header: { schema_version: 1, splash_version: header.splash_version },
    sources,
    profiles,
  })
}
