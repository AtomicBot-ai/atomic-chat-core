import { isDeepStrictEqual } from 'node:util'
import { compareVersions } from '../backend/index.js'
import type { SystemInfo } from '../contracts/index.js'

interface SplashNotice {
  path: string
  sha256: string
  license: string
}

export interface SplashRelease {
  release_id: string
  engine_version: string
  minimum_core_version: string
  adapter_contract_version: 1
  host: {
    os: 'macos'
    arch: 'arm64'
    minimum_os_version: string
    minimum_apple_chip_generation: number
  }
  bundle: {
    url: string
    sha256: string
    size: number
    unpacked_bytes: number
    archive: 'tar.gz'
    root: string
  }
  entrypoints: {
    release_metadata: string
    python: string
    engine: string
    server_module: 'server.server'
    prepare_module: 'install.local'
    prepare_function: 'prepare_local_model'
  }
  source: { url: string; revision: string }
  notices: Record<'splash' | 'third_party' | 'python', SplashNotice>
}

export interface SplashManifest {
  schema_version: 1
  releases: SplashRelease[]
}

export type SplashHost = Pick<SystemInfo, 'os_type' | 'os_name'> & {
  cpu: Pick<SystemInfo['cpu'], 'arch' | 'name'>
}

const versionPattern = /^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)$/
const sha256Pattern = /^[a-f0-9]{64}$/
const revisionPattern = /^[a-f0-9]{40}$/
const releasePattern = /^splash-(\d+)\.(\d+)\.(\d+)-r([1-9]\d*)$/

const matches = (value: unknown, pattern: RegExp): value is string =>
  typeof value === 'string' && pattern.test(value)

const positiveInteger = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value > 0

const version = (value: unknown): value is string =>
  matches(value, versionPattern) && value.split('.').every((part) => Number(part) <= 0xffffffff)

const relativePath = (value: unknown): value is string =>
  matches(value, /^(?:[A-Za-z0-9_.-]+\/)*[A-Za-z0-9_.-]+$/) &&
  value.split('/').every((part) => part !== '.' && part !== '..')

function https(value: unknown): value is string {
  if (!matches(value, /^https:\/\/[^/\s?#]+\/[^\s?#]+$/) || value.includes('\\')) return false
  try {
    const url = new URL(value)
    return !url.username && !url.password
  } catch {
    return false
  }
}

function requireField(value: unknown, field: string): asserts value {
  if (!value) throw new Error(`Invalid Splash manifest: ${field}`)
}

function record(value: unknown, field: string): Record<string, unknown> {
  requireField(value !== null && typeof value === 'object' && !Array.isArray(value), field)
  return value as Record<string, unknown>
}

function fields(value: unknown, keys: string[], label: string, optional: string[] = []) {
  const result = record(value, label)
  requireField(
    keys.every((key) => Object.hasOwn(result, key)) &&
      Object.keys(result).every((key) => keys.includes(key) || optional.includes(key)),
    label
  )
  return result
}

export function splashBuildKey(tag: string): number[] | null {
  const key = releasePattern.exec(tag)?.slice(1).map(Number)
  return key?.every(Number.isSafeInteger) ? key : null
}

function releaseRecords(raw: unknown) {
  const document = fields(raw, ['schema_version', 'releases'], 'document', ['$schema'])
  requireField(
    document.schema_version === 1 &&
      Array.isArray(document.releases) &&
      (document.$schema === undefined || typeof document.$schema === 'string'),
    'schema version/releases'
  )
  const seen = new Set<string>()
  return (document.releases as unknown[]).map((value) => {
    const release = record(value, 'release')
    const id = release.release_id
    requireField(
      version(release.engine_version) &&
        typeof id === 'string' &&
        splashBuildKey(id) &&
        id.startsWith(`splash-${release.engine_version}-r`) &&
        version(release.minimum_core_version) &&
        positiveInteger(release.adapter_contract_version),
      'release identity'
    )
    requireField(!seen.has(id), 'duplicate release ID')
    seen.add(id)
    return { id, release }
  })
}

function validateRelease(value: Record<string, unknown>): SplashRelease {
  fields(
    value,
    [
      'release_id',
      'engine_version',
      'minimum_core_version',
      'adapter_contract_version',
      'host',
      'bundle',
      'entrypoints',
      'source',
      'notices',
    ],
    'release'
  )
  const host = fields(
    value.host,
    ['os', 'arch', 'minimum_os_version', 'minimum_apple_chip_generation'],
    'host'
  )
  requireField(
    host.os === 'macos' &&
      host.arch === 'arm64' &&
      version(host.minimum_os_version) &&
      compareVersions(host.minimum_os_version, '26.4.0') >= 0 &&
      positiveInteger(host.minimum_apple_chip_generation) &&
      host.minimum_apple_chip_generation >= 3,
    'host requirements'
  )
  const bundle = fields(
    value.bundle,
    ['url', 'sha256', 'size', 'unpacked_bytes', 'archive', 'root'],
    'bundle'
  )
  requireField(
    https(bundle.url) &&
      new URL(bundle.url).pathname.endsWith('.tar.gz') &&
      matches(bundle.sha256, sha256Pattern) &&
      positiveInteger(bundle.size) &&
      positiveInteger(bundle.unpacked_bytes) &&
      bundle.archive === 'tar.gz' &&
      matches(bundle.root, /^splash-[A-Za-z0-9_.-]+$/),
    'bundle identity'
  )
  const entrypoints = fields(
    value.entrypoints,
    ['release_metadata', 'python', 'engine', 'server_module', 'prepare_module', 'prepare_function'],
    'entrypoints'
  )
  requireField(
    relativePath(entrypoints.release_metadata) &&
      relativePath(entrypoints.python) &&
      relativePath(entrypoints.engine) &&
      entrypoints.server_module === 'server.server' &&
      entrypoints.prepare_module === 'install.local' &&
      entrypoints.prepare_function === 'prepare_local_model',
    'entrypoints'
  )
  const source = fields(value.source, ['url', 'revision'], 'source')
  requireField(https(source.url) && matches(source.revision, revisionPattern), 'source identity')
  const notices = fields(value.notices, ['splash', 'third_party', 'python'], 'notices')
  for (const raw of Object.values(notices)) {
    const notice = fields(raw, ['path', 'sha256', 'license'], 'notice')
    requireField(
      relativePath(notice.path) &&
        matches(notice.sha256, sha256Pattern) &&
        typeof notice.license === 'string' &&
        notice.license.trim(),
      'notice identity'
    )
  }
  return structuredClone(value) as unknown as SplashRelease
}

/** Read identity fields before skipping releases for newer core versions or adapter contracts. */
export function parseSplashManifest(raw: unknown, coreVersion: string): SplashManifest {
  requireField(version(coreVersion), 'core version')
  const releases = releaseRecords(raw)
    .filter(
      ({ release }) =>
        release.adapter_contract_version === 1 &&
        compareVersions(release.minimum_core_version as string, coreVersion) <= 0
    )
    .map(({ release }) => validateRelease(release))
    .sort((a, b) => {
      const byVersion = compareVersions(b.engine_version, a.engine_version)
      return byVersion || splashBuildKey(b.release_id)![3]! - splashBuildKey(a.release_id)![3]!
    })
  return { schema_version: 1, releases }
}

/** Cache retired and future releases for identity checks without offering them for install. */
export function rememberSplashReleases(previous: unknown, current: unknown): unknown {
  const old = previous === undefined ? undefined : record(previous, 'cache')
  const history = old?.history ?? previous
  const known = new Map(
    history === undefined ? [] : releaseRecords(history).map(({ id, release }) => [id, release])
  )
  for (const { id, release } of releaseRecords(current)) {
    if (known.has(id) && !isDeepStrictEqual(known.get(id), release)) {
      throw new Error(`Immutable Splash release changed: ${id}`)
    }
    known.set(id, release)
  }
  return { current, history: { schema_version: 1, releases: [...known.values()] } }
}

export function parseCachedSplashManifest(raw: unknown, coreVersion: string): SplashManifest {
  const value = record(raw, 'cache')
  return parseSplashManifest(value.current ?? value, coreVersion)
}

interface SplashHostRequirement {
  generation: number
  osVersion: string
}

export function splashHostRequirement(host: SplashHost): SplashHostRequirement | { reason: string } {
  if (host.os_type !== 'macos' || host.cpu.arch !== 'arm64') {
    return { reason: 'Splash requires a native Apple silicon core on macOS.' }
  }
  const chip = /^Apple M([1-9]\d*)(?: (?:Pro|Max|Ultra))?$/.exec(host.cpu.name)?.[1]
  const generation = Number(chip)
  if (!Number.isSafeInteger(generation) || generation < 3) {
    return { reason: 'Splash requires an identified Apple M3 or later chip.' }
  }
  const osVersion = /^macOS (\d+(?:\.\d+){1,2})$/.exec(host.os_name)?.[1]
  if (!osVersion || compareVersions(osVersion, '26.4.0') < 0) {
    return { reason: 'Splash requires macOS 26.4 or later.' }
  }
  return { generation, osVersion }
}

export function selectSplashRelease(manifest: SplashManifest | null, host: SplashHost) {
  const hardware = splashHostRequirement(host)
  if ('reason' in hardware) return { release: null, reason: hardware.reason }
  const { generation, osVersion } = hardware
  const release = manifest?.releases.find(
    ({ host: minimum }) =>
      generation >= minimum.minimum_apple_chip_generation &&
      compareVersions(osVersion, minimum.minimum_os_version) >= 0
  )
  return release
    ? { release, reason: null }
    : { release: null, reason: 'No Splash bundle is compatible with this host and core version.' }
}
