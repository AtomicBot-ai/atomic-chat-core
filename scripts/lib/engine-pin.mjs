// Which llama.cpp release a core version runs today: its "pin". A plain-JS mirror of
// src/backend/catalog/upstream-releases.ts (`parseUpstreamReleases`, `upstreamRemoteBackends`),
// manifest.ts (`parseManifestForPlatform`) and, for the PrismML fork (`atomic-prism`),
// prism-manifest.ts (`parsePrismManifest`, `prismCatalogToBackends`), for the scripts that cannot
// import TypeScript; test/contract/engine-pin.test.ts holds the two to the same answers.
//
// The pin of a platform is the release its CPU backend comes from: the newest release conf's
// `backends/llamacpp-upstream-releases.json` lists that is not withdrawn, that this core version
// meets (`min_core_version`), and whose archive for that backend is approved. Cores older than the
// list follow the legacy `backends/manifest.json` instead, which is reported next to it.

export const ANY_CORE_VERSION = '0.0.0'
export const UPSTREAM_RELEASES_SCHEMA_VERSION = 1

/** The platforms the candidate check runs on, with the CPU backend core installs there. */
export const PIN_PLATFORMS = [
  { platform: 'linux-x64', os: 'linux', arch: 'x64', backend: 'linux-cpu-x64' },
  { platform: 'linux-arm64', os: 'linux', arch: 'arm64', backend: 'linux-cpu-arm64' },
  { platform: 'macos-arm64', os: 'macos', arch: 'arm64', backend: 'macos-arm64' },
  { platform: 'windows-x64', os: 'windows', arch: 'x64', backend: 'win-cpu-x64' },
  { platform: 'windows-arm64', os: 'windows', arch: 'arm64', backend: 'win-cpu-arm64' },
]

const UPSTREAM_TAG_RE = /^b(\d+)$/

/** Build number of an upstream tag, `null` for any other shape. */
export function upstreamTagBuild(tag) {
  const match = UPSTREAM_TAG_RE.exec(tag)
  return match ? Number(match[1]) : null
}

const parseU32 = (s) => (/^\+?\d+$/.test(s) && Number(s) <= 4294967295 ? Number(s) : undefined)

/** Dotted-numeric comparison, an unparseable component counting as 0 (`compareVersions`). */
export function compareVersions(v1, v2) {
  const parts1 = v1.split('.')
  const parts2 = v2.split('.')
  for (let i = 0; i < Math.max(parts1.length, parts2.length); i++) {
    const n1 = parseU32(parts1[i] ?? '') ?? 0
    const n2 = parseU32(parts2[i] ?? '') ?? 0
    if (n1 !== n2) return n1 < n2 ? -1 : 1
  }
  return 0
}

const isString = (v) => typeof v === 'string' && v.length > 0
const isRecord = (v) => !!v && typeof v === 'object' && !Array.isArray(v)

function parseAsset(raw) {
  if (!isRecord(raw)) return null
  const { name, size, sha256, validation } = raw
  if (!isString(name)) return null
  if (typeof size !== 'number' || !Number.isInteger(size) || size <= 0) return null
  if (typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(sha256)) return null
  if (validation !== 'candidate' && validation !== 'approved') return null
  return { name, sha256, size, validation }
}

function parseRelease(raw) {
  if (!isRecord(raw)) return null
  const { tag, min_core_version } = raw
  if (!isString(tag) || upstreamTagBuild(tag) === null || !isString(min_core_version)) return null
  const assets = Array.isArray(raw.assets) ? raw.assets.map(parseAsset) : []
  const release = { tag, min_core_version, assets: assets.filter((a) => a !== null) }
  if (isRecord(raw.withdrawn) && isString(raw.withdrawn.reason))
    release.withdrawn = { reason: raw.withdrawn.reason }
  return release
}

/** A parsed release list, or `null` for anything that is not one this core reads. */
export function parseUpstreamReleases(value) {
  if (!isRecord(value)) return null
  if (value.schema_version !== UPSTREAM_RELEASES_SCHEMA_VERSION) return null
  if (!Array.isArray(value.releases)) return null
  const catalog = {
    schema_version: 1,
    releases: value.releases.map(parseRelease).filter((r) => r !== null),
  }
  if (isString(value.download_base)) catalog.download_base = value.download_base
  return catalog
}

/** The legacy `backends/manifest.json` as a one-release list every core runs. */
export function upstreamCatalogFromLegacyManifest(value) {
  if (!isRecord(value) || !isString(value.tag_name)) return null
  const assets = []
  for (const raw of Array.isArray(value.assets) ? value.assets : []) {
    if (!isRecord(raw) || !isString(raw.name)) continue
    const asset = { name: raw.name, validation: 'approved' }
    if (typeof raw.sha256 === 'string') asset.sha256 = raw.sha256
    if (typeof raw.size === 'number') asset.size = raw.size
    assets.push(asset)
  }
  const catalog = {
    schema_version: 1,
    releases: [{ tag: value.tag_name, min_core_version: ANY_CORE_VERSION, assets }],
  }
  if (isString(value.download_base)) catalog.download_base = value.download_base
  return catalog
}

const escapeRegExp = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

const LINUX_BACKEND_BY_INFIX = {
  'ubuntu-x64': 'linux-cpu-x64',
  'ubuntu-vulkan-x64': 'linux-vulkan-x64',
  'ubuntu-rocm-10.0-x64': 'linux-rocm-10.0-x64',
  'ubuntu-arm64': 'linux-cpu-arm64',
  'ubuntu-vulkan-arm64': 'linux-vulkan-arm64',
}

function linuxBackendForUpstreamInfix(infix) {
  const listed = LINUX_BACKEND_BY_INFIX[infix]
  if (listed) return listed
  const m = /^ubuntu-cuda-(12\.\d+|13\.\d+)-(x64|arm64)$/.exec(infix)
  return m ? `linux-cuda-${m[1]}-${m[2]}` : undefined
}

const WINDOWS_ALLOWED = (name) =>
  name === 'win-cpu-x64' ||
  /^win-cuda-12\.\d+-x64$/.test(name) ||
  /^win-cuda-13\.\d+-x64$/.test(name) ||
  /^win-rocm-\d+\.\d+-x64$/.test(name) ||
  name === 'win-vulkan-x64' ||
  name === 'win-cpu-arm64' ||
  name === 'win-opencl-adreno-arm64' ||
  /^win-cuda-13\.\d+-arm64$/.test(name) ||
  name === 'win-vulkan-arm64'

/** Backends a release offers an OS + arch (`parseManifestForPlatform`). */
export function parseManifestForPlatform(release, osType, archSuffix) {
  const tag = release.tag_name
  if (!tag) return []
  const assets = release.assets ?? []
  const escapedTag = escapeRegExp(tag)
  const backends = []
  const add = (backend) => backends.push({ version: tag, backend, order: 0 })
  if (osType === 'windows') {
    const re = new RegExp(`^llama-${escapedTag}-bin-(win-.+)\\.zip$`)
    for (const asset of assets) {
      const name = re.exec(asset.name)?.[1]
      if (name && WINDOWS_ALLOWED(name) && name.endsWith(`-${archSuffix}`)) add(name)
    }
  } else if (osType === 'linux') {
    const re = new RegExp(`^llama-${escapedTag}-bin-(ubuntu-.+)\\.tar\\.gz$`)
    for (const asset of assets) {
      const infix = re.exec(asset.name)?.[1]
      const name = infix ? linuxBackendForUpstreamInfix(infix) : undefined
      if (name && name.endsWith(`-${archSuffix}`)) add(name)
    }
  } else if (osType === 'macos') {
    const re = new RegExp(`^llama-${escapedTag}-bin-(macos-.+)\\.tar\\.gz$`)
    for (const asset of assets)
      if (re.exec(asset.name)?.[1] === `macos-${archSuffix}`) add(`macos-${archSuffix}`)
  }
  return backends
}

/** Not withdrawn and runnable by this core. */
export function upstreamReleaseOffered(release, options) {
  return !release.withdrawn && compareVersions(options.coreVersion, release.min_core_version) >= 0
}

/** For each backend id, the newest offered release with an offered archive for it. */
export function upstreamRemoteBackends(catalog, options, osType, archSuffix) {
  const seen = new Set()
  const out = []
  const newestFirst = [...catalog.releases].sort(
    (a, b) => (upstreamTagBuild(b.tag) ?? 0) - (upstreamTagBuild(a.tag) ?? 0)
  )
  for (const release of newestFirst) {
    if (!upstreamReleaseOffered(release, options)) continue
    const assets = release.assets.filter((a) => a.validation === 'approved' || options.allowCandidates)
    for (const entry of parseManifestForPlatform({ tag_name: release.tag, assets }, osType, archSuffix)) {
      if (seen.has(entry.backend)) continue
      seen.add(entry.backend)
      out.push(entry)
    }
  }
  return out
}

function pinsOf(catalog, coreVersion) {
  const out = {}
  for (const p of PIN_PLATFORMS) {
    const entries = upstreamRemoteBackends(catalog, { coreVersion, allowCandidates: false }, p.os, p.arch)
    out[p.platform] = entries.find((e) => e.backend === p.backend)?.version ?? null
  }
  return out
}

/**
 * The pin of `coreVersion` on every platform, from conf's release list and legacy manifest (raw
 * JSON values, either may be `undefined`). `source` says which one decided: the list when this core
 * reads it, as the catalog service does, else the legacy manifest.
 */
export function resolvePins({ releases, manifest, coreVersion }) {
  const list = releases === undefined ? null : parseUpstreamReleases(releases)
  const legacy = manifest === undefined ? null : upstreamCatalogFromLegacyManifest(manifest)
  const listPins = list ? pinsOf(list, coreVersion) : null
  const legacyPins = legacy ? pinsOf(legacy, coreVersion) : null
  const source = list ? 'list' : legacy ? 'legacy' : 'none'
  const chosen = listPins ?? legacyPins ?? Object.fromEntries(PIN_PLATFORMS.map((p) => [p.platform, null]))
  return {
    source,
    core_version: coreVersion,
    per_platform: Object.fromEntries(
      PIN_PLATFORMS.map((p) => [p.platform, { backend: p.backend, tag: chosen[p.platform] }])
    ),
    list: { readable: list !== null, per_platform: listPins },
    legacy: { tag: legacy?.releases[0]?.tag ?? null },
  }
}

// --- PrismML (atomic-prism) -------------------------------------------------------------------------
//
// conf's `backends/atomic-prism-manifest.json` lists PrismML-Eng/llama.cpp builds with a backend id on
// every asset; core downloads them from PrismML itself. The pin of a platform is the newest offered
// release whose CPU pack for it is approved, as `prismCatalogToBackends` offers them.

export const PRISM_MANIFEST_SCHEMA_VERSION = 1

/** Where PrismML publishes a build core installs (src/backend/select/prism.ts), with its CPU pack. */
export const PRISM_PIN_PLATFORMS = [
  { platform: 'linux-x64', os: 'linux', arch: 'x64', backend: 'linux-cpu-x64' },
  { platform: 'macos-arm64', os: 'macos', arch: 'arm64', backend: 'macos-arm64' },
  { platform: 'macos-x64', os: 'macos', arch: 'x64', backend: 'macos-x64' },
  { platform: 'windows-x64', os: 'windows', arch: 'x64', backend: 'win-cpu-x64' },
]

const PRISM_TAG_RE = /^prism-b(\d+)-[0-9a-f]{7}$/

/** Build number of a PrismML tag (`prism-b10787-73bfe6c` → 10787), `null` for any other shape. */
export function prismTagBuild(tag) {
  const match = PRISM_TAG_RE.exec(tag)
  return match ? Number(match[1]) : null
}

/**
 * Build number of a tag of any engine the check knows: `b11617`, `prism-b10787-73bfe6c` or
 * `master-883-137f740`. PrismML's number is the upstream build the fork is cut from, which is what
 * `--version` prints; sd.cpp's is the commit count of upstream's master.
 */
export function engineTagBuild(tag) {
  return upstreamTagBuild(tag) ?? prismTagBuild(tag) ?? sdcppTagBuild(tag)
}

function parsePrismAsset(raw) {
  if (!isRecord(raw)) return null
  const { backend, name, size, sha256, validation } = raw
  if (!isString(backend) || !isString(name)) return null
  if (typeof size !== 'number' || !Number.isInteger(size) || size <= 0) return null
  if (typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(sha256)) return null
  if (validation !== 'candidate' && validation !== 'approved') return null
  const asset = { backend, name, size, sha256, validation }
  if (raw.companion === true) asset.companion = true
  if (isString(raw.companion_backend)) asset.companion_backend = raw.companion_backend
  return asset
}

function parsePrismRelease(raw) {
  if (!isRecord(raw)) return null
  const { tag, commit, published_at, min_core_version, notes_url } = raw
  if (!isString(tag) || prismTagBuild(tag) === null) return null
  if (typeof commit !== 'string' || !/^[0-9a-f]{40}$/.test(commit)) return null
  if (!isString(published_at) || !isString(min_core_version) || !isString(notes_url)) return null
  const assets = Array.isArray(raw.assets) ? raw.assets.map(parsePrismAsset) : []
  const release = { tag, commit, min_core_version, assets: assets.filter((a) => a !== null) }
  if (isRecord(raw.withdrawn) && isString(raw.withdrawn.reason))
    release.withdrawn = { reason: raw.withdrawn.reason }
  return release
}

/** A parsed PrismML manifest, or `null` for anything that is not one this core reads. */
export function parsePrismManifest(value) {
  if (!isRecord(value)) return null
  if (value.schema_version !== PRISM_MANIFEST_SCHEMA_VERSION) return null
  if (!Array.isArray(value.releases)) return null
  return { schema_version: 1, releases: value.releases.map(parsePrismRelease).filter((r) => r !== null) }
}

/** Offered assets of offered releases, newest build first, as `{ version, backend }` (`prismCatalogToBackends`). */
export function prismCatalogToBackends(manifest, options) {
  const validated = (a) => a.validation === 'approved' || options.allowCandidates
  const offered = (release, asset) => {
    if (asset.companion || !validated(asset)) return false
    if (!asset.companion_backend) return true
    const companion = release.assets.find((a) => a.backend === asset.companion_backend)
    return !!companion && validated(companion)
  }
  const out = []
  const newestFirst = [...manifest.releases].sort((a, b) => prismTagBuild(b.tag) - prismTagBuild(a.tag))
  for (const release of newestFirst) {
    if (!upstreamReleaseOffered(release, options)) continue
    for (const asset of release.assets)
      if (offered(release, asset)) out.push({ version: release.tag, backend: asset.backend })
  }
  return out
}

/**
 * The PrismML pin of `coreVersion` on every platform PrismML builds for, from conf's manifest (raw
 * JSON, may be `undefined`). The same shape as `resolvePins`; there is no legacy file.
 */
export function resolvePrismPins({ manifest, coreVersion }) {
  const parsed = manifest === undefined ? null : parsePrismManifest(manifest)
  const offered = parsed ? prismCatalogToBackends(parsed, { coreVersion, allowCandidates: false }) : []
  const pins = Object.fromEntries(
    PRISM_PIN_PLATFORMS.map((p) => [
      p.platform,
      offered.find((e) => e.backend === p.backend)?.version ?? null,
    ])
  )
  return {
    source: parsed ? 'prism-manifest' : 'none',
    core_version: coreVersion,
    per_platform: Object.fromEntries(
      PRISM_PIN_PLATFORMS.map((p) => [p.platform, { backend: p.backend, tag: pins[p.platform] }])
    ),
    list: { readable: parsed !== null, per_platform: parsed ? pins : null },
    legacy: { tag: null },
  }
}

// --- stable-diffusion.cpp (sd-cpp) and audio.cpp (audio-cpp) ------------------------------------------
//
// conf's `backends/sdcpp-manifest.json` and `backends/audiocpp-manifest.json` each name one build,
// `tag_name`, for every core (no `min_core_version`): a "ggml release manifest", one archive per
// backend id. The pin of a platform is that tag when the manifest pins the platform's CPU archive
// with a sha256 and a size (`assetInstallable`); `parseSdcppPinManifest` and
// `parseAudiocppPinManifest` mirror `parseSdcppManifest` and `parseAudiocppManifest`
// (`parseGgmlReleaseManifest`) in src/engine-builds/manifest.ts, which differ only by the tag.

/** Where sd.cpp ships a build core installs (src/engine-builds/select.ts), with its CPU archive. */
export const SDCPP_PIN_PLATFORMS = [
  { platform: 'linux-x64', os: 'linux', arch: 'x64', backend: 'linux-cpu-x64' },
  { platform: 'linux-arm64', os: 'linux', arch: 'arm64', backend: 'linux-cpu-arm64' },
  { platform: 'macos-arm64', os: 'macos', arch: 'arm64', backend: 'macos-arm64' },
  { platform: 'windows-x64', os: 'windows', arch: 'x64', backend: 'win-cpu-x64' },
  { platform: 'windows-arm64', os: 'windows', arch: 'arm64', backend: 'win-cpu-arm64' },
]

/** audio.cpp's are sd.cpp's: the same ladder (`audiocppHostChoice`) over the same backend ids. */
export const AUDIOCPP_PIN_PLATFORMS = SDCPP_PIN_PLATFORMS

const SDCPP_TAG_RE = /^master-(\d+)-([0-9a-f]{7})(?:-a([0-9a-f]{7}))?$/
/** Upstream's release tags only: side tags such as `v0.9.2-drama3-base-small` are not engine releases. */
const AUDIOCPP_TAG_RE = /^v(\d+)\.(\d+)\.(\d+)(?:-a([0-9a-f]{7}))?$/

/**
 * `master-883-137f740-a36f1b1a` → its build (883), upstream commit (`137f740`), the upstream tag
 * (`master-883-137f740`) and the Atomic fork's rev (`36f1b1a`, `null` on a bare upstream tag).
 * `null` for any other shape.
 */
export function sdcppTagParts(tag) {
  const match = SDCPP_TAG_RE.exec(tag)
  if (!match) return null
  const [, build, sha7, rev] = match
  return { build: Number(build), sha7, upstream_tag: `master-${build}-${sha7}`, atomic_rev: rev ?? null }
}

/** Build number of an sd.cpp tag (`master-883-137f740` → 883), `null` for any other shape. */
export function sdcppTagBuild(tag) {
  return sdcppTagParts(tag)?.build ?? null
}

/**
 * `v0.9.3-a1b2c3d4` → the version `--version` prints (`0.9.3`), the upstream tag the build is cut from
 * (`v0.9.3`, also what the archives are named by) and the Atomic fork's rev (`1b2c3d4`, `null` on a
 * bare tag). `null` for any other shape, an upstream side tag included.
 */
export function audiocppTagParts(tag) {
  const match = AUDIOCPP_TAG_RE.exec(tag)
  if (!match) return null
  const [, major, minor, patch, rev] = match
  const version = `${major}.${minor}.${patch}`
  return { version, upstream_tag: `v${version}`, atomic_rev: rev ?? null }
}

const GGML_BACKEND_RE = /^[a-z0-9.-]+$/
const GGML_ASSET_NAME_RE = /^[A-Za-z0-9._-]+\.(zip|tar\.gz|tgz)$/

/** A ggml release manifest whose tag matches `tagRe`, as the core reads it, or `null` for anything it would refuse. */
function parseGgmlPinManifest(value, tagRe) {
  if (!isRecord(value)) return null
  const tag = value.tag_name
  if (typeof tag !== 'string' || !tagRe.test(tag)) return null
  if (!Array.isArray(value.assets)) return null
  const assets = []
  const seen = new Set()
  for (const raw of value.assets) {
    if (!isRecord(raw)) continue
    const { backend, name, sha256, size } = raw
    if (typeof backend !== 'string' || !GGML_BACKEND_RE.test(backend)) continue
    if (typeof name !== 'string' || !GGML_ASSET_NAME_RE.test(name)) continue
    if (seen.has(backend)) continue
    seen.add(backend)
    assets.push({
      backend,
      name,
      ...(typeof sha256 === 'string' && /^[0-9a-f]{64}$/.test(sha256) ? { sha256 } : {}),
      ...(typeof size === 'number' && Number.isSafeInteger(size) && size > 0 ? { size } : {}),
      ...(raw.companion === true ? { companion: true } : {}),
    })
  }
  if (assets.length === 0) return null
  const manifest = { tag_name: tag, assets }
  if (typeof value.updated_at === 'string') manifest.updated_at = value.updated_at
  if (
    typeof value.upstream_repo === 'string' &&
    /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(value.upstream_repo)
  )
    manifest.upstream_repo = value.upstream_repo
  if (typeof value.download_base === 'string' && /^https:\/\/\S+$/.test(value.download_base))
    manifest.download_base = value.download_base.replace(/\/+$/, '')
  return manifest
}

/** conf's sd.cpp manifest as the core reads it, or `null` for anything it would refuse. */
export function parseSdcppPinManifest(value) {
  return parseGgmlPinManifest(value, SDCPP_TAG_RE)
}

/** conf's audio.cpp manifest as the core reads it, or `null` for anything it would refuse. */
export function parseAudiocppPinManifest(value) {
  return parseGgmlPinManifest(value, AUDIOCPP_TAG_RE)
}

/**
 * The pin of a ggml release manifest on each of `platforms`, from conf's manifest (raw JSON, may be
 * `undefined`) read by `parse`. The same shape as `resolvePins`; there is no release list and no
 * legacy file, and `coreVersion` decides nothing: every core gets the manifest's build.
 */
function resolveGgmlPins({ manifest, coreVersion, parse, platforms, source }) {
  const parsed = manifest === undefined ? null : parse(manifest)
  const pins = Object.fromEntries(
    platforms.map((p) => {
      const asset = parsed?.assets.find((a) => a.backend === p.backend)
      return [p.platform, asset?.sha256 && asset.size ? parsed.tag_name : null]
    })
  )
  return {
    source: parsed ? source : 'none',
    core_version: coreVersion,
    per_platform: Object.fromEntries(
      platforms.map((p) => [p.platform, { backend: p.backend, tag: pins[p.platform] }])
    ),
    list: { readable: parsed !== null, per_platform: parsed ? pins : null },
    legacy: { tag: null },
  }
}

/** The sd.cpp pin on every platform core ships it for, from conf's `backends/sdcpp-manifest.json`. */
export function resolveSdcppPins({ manifest, coreVersion }) {
  return resolveGgmlPins({
    manifest,
    coreVersion,
    parse: parseSdcppPinManifest,
    platforms: SDCPP_PIN_PLATFORMS,
    source: 'sdcpp-manifest',
  })
}

/**
 * The audio.cpp pin on every platform core ships it for, from conf's `backends/audiocpp-manifest.json`
 * (absent until conf approves its first build: then every platform has none).
 */
export function resolveAudiocppPins({ manifest, coreVersion }) {
  return resolveGgmlPins({
    manifest,
    coreVersion,
    parse: parseAudiocppPinManifest,
    platforms: AUDIOCPP_PIN_PLATFORMS,
    source: 'audiocpp-manifest',
  })
}

// --- MLX (mlx) -------------------------------------------------------------------------------------
//
// Each catalog entry names one build of `mlx-server` for compatible cores, macOS on Apple
// Silicon only: `tag_name` (`mlxvlm-macos-arm64-<hex>`, the only form released cores accept), the
// repository whose release holds the archive (`upstream_repo`: conf's mirror, or the mlx-vlm fork for
// builds before it), `published_at` (the only order MLX builds have) and, optionally, `upstream_tag`
// (the Neywa-Labs/mlx-vlm release the build is based on; cores ignore it). `parseMlxPinManifest`
// mirrors `parseMlxManifest` in src/engine-builds/manifest.ts.

/** Where the core installs MLX (`mlxHostChoice`): Apple Silicon only. */
export const MLX_PIN_PLATFORMS = [
  { platform: 'macos-arm64', os: 'macos', arch: 'arm64', backend: 'macos-arm64' },
]

/** The tags released cores install by name. */
export const MLX_TAG_RE = /^mlxvlm-macos-arm64-([0-9a-f]{7,40})$/
/** A fork release named by the upstream tag it builds: no core installs it under this name. */
const MLX_UPSTREAM_TAG_RE = /^v(\d+)\.(\d+)\.(\d+)$/
const REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/
const DATE_TIME_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$/

/** RFC 3339 with a zone and a real calendar day, as the core's `isDateTime`. */
function isDateTime(value) {
  if (typeof value !== 'string' || !DATE_TIME_RE.test(value) || !Number.isFinite(Date.parse(value)))
    return false
  const [y, m, d] = value.slice(0, 10).split('-').map(Number)
  const day = new Date(Date.UTC(y, m - 1, d))
  return day.getUTCFullYear() === y && day.getUTCMonth() === m - 1 && day.getUTCDate() === d
}

/**
 * `mlxvlm-macos-arm64-<hex>` → the fork commit it was built at (`atomic_rev`), no upstream tag (a
 * conf manifest may name it); `vX.Y.Z` (the fork's release of that upstream tag) → its version and
 * the upstream tag. `null` for any other shape.
 */
export function mlxTagParts(tag) {
  const mirror = MLX_TAG_RE.exec(tag)
  if (mirror) return { version: null, upstream_tag: null, atomic_rev: mirror[1] }
  const upstream = MLX_UPSTREAM_TAG_RE.exec(tag)
  if (!upstream) return null
  const [, major, minor, patch] = upstream
  return { version: `${major}.${minor}.${patch}`, upstream_tag: tag, atomic_rev: null }
}

/** conf's MLX manifest as the core reads it (`parseMlxManifest`), or `null` for anything it would refuse. */
export function parseMlxPinManifest(value) {
  if (!isRecord(value)) return null
  const { tag_name: tag, upstream_repo: repo, published_at: published } = value
  if (typeof tag !== 'string' || !MLX_TAG_RE.test(tag)) return null
  if (typeof repo !== 'string' || !REPO_RE.test(repo)) return null
  if (!isDateTime(published)) return null
  // The core's asset rules are the ggml manifests'; it drops `companion`.
  const ggml = parseGgmlPinManifest({ tag_name: tag, assets: value.assets }, MLX_TAG_RE)
  if (!ggml) return null
  const assets = ggml.assets.map(({ companion: _companion, ...asset }) => asset)
  return { upstream_repo: repo, tag_name: tag, published_at: published, assets }
}

/** The Neywa-Labs/mlx-vlm tag a conf MLX manifest says its build is based on; `null` when it names none. */
export function mlxManifestUpstreamTag(value) {
  const tag = isRecord(value) ? value.upstream_tag : undefined
  return typeof tag === 'string' && MLX_UPSTREAM_TAG_RE.test(tag) ? tag : null
}

/**
 * The MLX pin from the newest compatible entry: its `tag_name` on macOS arm64 when the
 * manifest pins the archive with a sha256 and a size, from `repo` (the manifest's `upstream_repo`,
 * where the core downloads it). The same shape as `resolvePins`, plus `repo` and `upstream_tag`.
 */
export function resolveMlxPins({ manifest, coreVersion }) {
  const supports = (floor) =>
    typeof floor === 'string' &&
    /^\d+\.\d+\.\d+$/.test(floor) &&
    floor.split('.').every((part) => parseU32(part) !== undefined) &&
    compareVersions(floor, coreVersion) <= 0
  let selected = manifest
  if (isRecord(manifest) && ('releases' in manifest || 'schema_version' in manifest)) {
    const compatible =
      manifest.schema_version === 1 && Array.isArray(manifest.releases)
        ? manifest.releases.filter((r) => supports(r?.min_core_version))
        : []
    selected = compatible.every((r) => parseMlxPinManifest(r))
      ? compatible.sort((a, b) => Date.parse(b.published_at) - Date.parse(a.published_at))[0]
      : null
  } else if (manifest?.min_core_version !== undefined && !supports(manifest.min_core_version)) {
    selected = null
  }
  const parsed = parseMlxPinManifest(selected)
  const pins = Object.fromEntries(
    MLX_PIN_PLATFORMS.map((p) => {
      const asset = parsed?.assets.find((a) => a.backend === p.backend)
      return [p.platform, asset?.sha256 && asset.size ? parsed.tag_name : null]
    })
  )
  return {
    source: parsed ? 'mlx-manifest' : 'none',
    core_version: coreVersion,
    per_platform: Object.fromEntries(
      MLX_PIN_PLATFORMS.map((p) => [p.platform, { backend: p.backend, tag: pins[p.platform] }])
    ),
    list: { readable: parsed !== null, per_platform: parsed ? pins : null },
    legacy: { tag: null },
    repo: parsed?.upstream_repo ?? null,
    upstream_tag: parsed ? mlxManifestUpstreamTag(selected) : null,
  }
}
