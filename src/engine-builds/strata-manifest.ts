import { isDeepStrictEqual } from 'node:util'
import { STRATA_FAMILIES, type StrataFamily } from '../contracts/index.js'

export type StrataPlatform = 'windows-x64' | 'linux-x64' | 'macos-arm64' | 'linux-arm64-spark'
export type StrataComputeBackend = 'cuda12' | 'cuda13' | 'hip' | 'metal' | 'sycl'
export interface StrataHostRequirement {
  os: 'windows' | 'linux' | 'macos'
  arch: 'x64' | 'arm64'
  minimum_os_version: string
  cpu_features: string[]
  gpu_vendor: 'nvidia' | 'amd' | 'intel' | 'apple'
  gpu_architectures: string[]
  minimum_driver?: string
  device_family?: string
  distribution?: string
  minimum_glibc?: string
  excluded_device_families?: string[]
}
export interface StrataBlob {
  url: string
  sha256: string
  size: number
  unpacked_bytes: number
  archive: 'tar.gz' | 'zip'
}
export interface StrataComponent extends StrataBlob {
  id: string
  kind: 'control' | 'control-deepseek' | 'qwen' | 'deepseek' | 'qwen4'
  version: string
  platform: StrataPlatform
  backend?: StrataComputeBackend
  executable_paths: string[]
  source_revision: string
  notices: Array<{ name: string; license: string; url: string; sha256: string }>
  python_version?: string
  python_modules?: string[]
  structured_output?: boolean
}
export interface StrataVariant {
  id: string
  platform: StrataPlatform
  backend: StrataComputeBackend
  host: StrataHostRequirement
  components: string[]
  families: StrataFamily[]
  qualification: { status: 'upstream-supported' | 'atomic-qualified'; urls: string[] }
  family_gpu_architectures?: { deepseek41: string[] }
  bundle: (
    | {
        source: 'upstream'
        unpacked_bytes: number
      }
    | (StrataBlob & {
        source?: never
        bundle_manifest_sha256: string
      })
  ) & {
    python: string
    component_roots: {
      'control': 'control'
      'control-deepseek'?: 'control-deepseek'
      'qwen': 'components/qwen'
      'deepseek'?: 'components/deepseek'
      'qwen4'?: 'components/qwen4'
    }
  }
}
export interface StrataRelease {
  release_id: string
  engine_version: string
  minimum_core_version: string
  adapter_contract_version: 1 | 2 | 3
  preparation_abi: 'strata-v1'
  control_versions: string[]
  components: StrataComponent[]
  variants: StrataVariant[]
}
export interface StrataManifest {
  schema_version: 1
  releases: StrataRelease[]
}
const matrix = {
  'windows-x64': { os: 'windows', arch: 'x64', backends: ['cuda12', 'cuda13', 'hip'] },
  'linux-x64': { os: 'linux', arch: 'x64', backends: ['cuda12', 'cuda13', 'hip', 'sycl'] },
  'macos-arm64': { os: 'macos', arch: 'arm64', backends: ['metal'] },
  'linux-arm64-spark': { os: 'linux', arch: 'arm64', backends: ['cuda13'] },
} as const
const vendors = { cuda12: 'nvidia', cuda13: 'nvidia', hip: 'amd', metal: 'apple', sycl: 'intel' }
const record = (v: unknown): v is Record<string, unknown> =>
  v !== null && typeof v === 'object' && !Array.isArray(v)
const digest = (v: unknown) => typeof v === 'string' && /^[a-f0-9]{64}$/.test(v)
const version = (v: unknown): v is string =>
  typeof v === 'string' &&
  /^\d+\.\d+\.\d+(?:\.\d+)?$/.test(v) &&
  v.split('.').every((n) => Number(n) <= 0xffffffff)
const id = (v: unknown) => typeof v === 'string' && /^[a-z0-9][a-z0-9._-]*$/.test(v)
const text = (v: unknown) => typeof v === 'string' && v.trim().length > 0
const positive = (v: unknown) => typeof v === 'number' && Number.isSafeInteger(v) && v > 0
function check(v: unknown, field: string): asserts v {
  if (!v) throw new Error('Invalid Strata manifest: ' + field)
}
function object(
  v: unknown,
  required: string[],
  optional: string[] = []
): asserts v is Record<string, unknown> {
  check(
    record(v) &&
      required.every((k) => Object.hasOwn(v, k)) &&
      Object.keys(v).every((k) => required.includes(k) || optional.includes(k)),
    'object fields'
  )
}
function strings(v: unknown, empty = false): asserts v is string[] {
  check(
    Array.isArray(v) && (empty || v.length > 0) && v.every(text) && new Set(v).size === v.length,
    'string list'
  )
}
function https(v: unknown) {
  if (typeof v !== 'string' || !/^https:\/\/[^\s?#]+$/.test(v)) return false
  try {
    const u = new URL(v)
    return !u.username && !u.password
  } catch {
    return false
  }
}
function safePath(v: unknown) {
  return (
    typeof v === 'string' &&
    /^[A-Za-z0-9_][A-Za-z0-9._/-]*$/.test(v) &&
    v
      .split('/')
      .every(
        (p) =>
          p &&
          p !== '.' &&
          p !== '..' &&
          !p.endsWith('.') &&
          !/^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(p)
      )
  )
}
function blob(v: Record<string, unknown>) {
  check(
    https(v.url) &&
      digest(v.sha256) &&
      positive(v.size) &&
      positive(v.unpacked_bytes) &&
      ['tar.gz', 'zip'].includes(String(v.archive)),
    'archive identity'
  )
}
const blobKeys = ['url', 'sha256', 'size', 'unpacked_bytes', 'archive']
const compare = (a: string, b: string) => {
  const aa = a.split('.').map(Number),
    bb = b.split('.').map(Number)
  for (let i = 0; i < Math.max(aa.length, bb.length); i++) {
    const d = (aa[i] ?? 0) - (bb[i] ?? 0)
    if (d) return d
  }
  return 0
}
export function strataBuildKey(tag: string): number[] | null {
  const m = /^strata-(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?-r([1-9]\d*)$/.exec(tag)
  const key = m?.slice(1).map((n) => Number(n ?? 0))
  return key?.every(Number.isSafeInteger) ? key : null
}

/** Release identity and compatibility fields must remain readable across adapter contracts. */
function releaseRecords(raw: unknown) {
  object(raw, ['schema_version', 'releases'], ['$schema'])
  check(raw.schema_version === 1 && Array.isArray(raw.releases), 'schema version/releases')
  const ids = new Set<string>()
  return raw.releases.map((r: unknown) => {
    check(record(r) && typeof r.release_id === 'string' && strataBuildKey(r.release_id), 'invalid release')
    check(!ids.has(r.release_id), 'duplicate release')
    ids.add(r.release_id)
    return r
  })
}

/** Validate compatible payloads and order the installable candidates by descending build number. */
export function parseStrataManifest(raw: unknown, coreVersion: string): StrataManifest {
  check(version(coreVersion), 'core version')
  const releases: StrataRelease[] = []
  for (const r of releaseRecords(raw)) {
    check(
      version(r.engine_version) &&
        String(r.release_id).startsWith(`strata-${r.engine_version}-r`) &&
        version(r.minimum_core_version) &&
        positive(r.adapter_contract_version) &&
        text(r.preparation_abi),
      'invalid version/ABI'
    )
    if (
      compare(r.minimum_core_version, coreVersion) > 0 ||
      ![1, 2, 3].includes(r.adapter_contract_version as number) ||
      r.preparation_abi !== 'strata-v1'
    )
      continue
    object(r, [
      'release_id',
      'engine_version',
      'minimum_core_version',
      'adapter_contract_version',
      'preparation_abi',
      'control_versions',
      'components',
      'variants',
    ])
    strings(r.control_versions)
    check(r.control_versions.every(version), 'Control versions')
    check(
      Array.isArray(r.components) && r.components.length && Array.isArray(r.variants) && r.variants.length,
      'components/variants'
    )
    const qwen4Contract = r.adapter_contract_version !== 1
    const upstream = r.adapter_contract_version === 3
    const components = new Map<string, StrataComponent>()
    for (const c of r.components) {
      object(
        c,
        ['id', 'kind', 'version', 'platform', ...blobKeys, 'executable_paths', 'source_revision', 'notices'],
        ['backend', 'python_version', 'python_modules', 'structured_output']
      )
      check(
        typeof c.id === 'string' &&
          id(c.id) &&
          !components.has(c.id) &&
          (['control', 'qwen', 'deepseek'].includes(String(c.kind)) ||
            (qwen4Contract && ['qwen4', 'control-deepseek'].includes(String(c.kind)))) &&
          typeof c.platform === 'string' &&
          Object.hasOwn(matrix, c.platform) &&
          version(c.version) &&
          typeof c.source_revision === 'string' &&
          /^[a-f0-9]{40}$/.test(c.source_revision),
        'component identity'
      )
      blob(c)
      strings(c.executable_paths)
      check(c.executable_paths.every(safePath), 'executable path')
      check(Array.isArray(c.notices) && c.notices.length, 'notices')
      for (const n of c.notices) {
        object(n, ['name', 'license', 'url', 'sha256'])
        check(text(n.name) && text(n.license) && https(n.url) && digest(n.sha256), 'notice')
      }
      if (c.kind === 'control' || c.kind === 'control-deepseek') {
        check(
          r.control_versions.includes(c.version) &&
            c.backend === undefined &&
            (c.kind !== 'control-deepseek' ||
              (c.version === (c.platform === 'linux-x64' ? '0.1.59.1' : '0.1.59') &&
                c.executable_paths[0] ===
                  (c.platform === 'windows-x64' ? 'python/python.exe' : 'python/bin/python3'))) &&
            version(c.python_version) &&
            typeof c.structured_output === 'boolean',
          'Control identity'
        )
        strings(c.python_modules)
        check(
          !c.structured_output ||
            ['jsonschema', 'referencing', 'rpds', 'attrs', 'jsonschema_specifications'].every((m) =>
              (c.python_modules as string[]).includes(m)
            ),
          'complete JSON Schema validator'
        )
      } else
        check(
          (qwen4Contract && c.kind !== 'qwen4'
            ? compare(c.version as string, r.engine_version) <= 0
            : c.version === r.engine_version) &&
            typeof c.backend === 'string' &&
            Object.hasOwn(vendors, c.backend) &&
            c.python_version === undefined &&
            c.python_modules === undefined &&
            c.structured_output === undefined,
          'compute identity'
        )
      components.set(c.id, c as unknown as StrataComponent)
    }
    const variants = new Set<string>(),
      used = new Set<string>()
    for (const v of r.variants) {
      object(
        v,
        ['id', 'platform', 'backend', 'host', 'components', 'families', 'qualification', 'bundle'],
        ['family_gpu_architectures']
      )
      check(
        typeof v.id === 'string' &&
          id(v.id) &&
          safePath(v.id) &&
          !variants.has(v.id) &&
          typeof v.platform === 'string' &&
          Object.hasOwn(matrix, v.platform) &&
          typeof v.backend === 'string' &&
          Object.hasOwn(vendors, v.backend),
        'variant identity'
      )
      variants.add(v.id)
      const host = v.host
      object(
        host,
        ['os', 'arch', 'minimum_os_version', 'cpu_features', 'gpu_vendor', 'gpu_architectures'],
        ['minimum_driver', 'device_family', 'distribution', 'minimum_glibc', 'excluded_device_families']
      )
      const platform = matrix[v.platform as StrataPlatform]
      check(
        host.os === platform.os &&
          host.arch === platform.arch &&
          (platform.backends as readonly string[]).includes(v.backend) &&
          host.gpu_vendor === vendors[v.backend as StrataComputeBackend] &&
          text(host.minimum_os_version),
        'OS/CPU/GPU matrix'
      )
      strings(host.cpu_features, host.arch !== 'x64')
      strings(host.gpu_architectures)
      for (const key of ['minimum_driver', 'device_family', 'distribution', 'minimum_glibc'])
        check(host[key] === undefined || text(host[key]), 'host bound')
      if (host.excluded_device_families !== undefined) strings(host.excluded_device_families)
      check(!v.backend.startsWith('cuda') || text(host.minimum_driver), 'CUDA driver floor')
      check(
        v.platform !== 'linux-arm64-spark' ||
          (host.device_family === 'dgx-spark' && isDeepStrictEqual(host.gpu_architectures, ['sm_121'])),
        'Spark identity'
      )
      check(
        v.backend !== 'metal' || Number(String(host.minimum_os_version).split('.')[0]) >= 15,
        'macOS floor'
      )
      strings(v.families)
      check(
        v.families.every((f) => (STRATA_FAMILIES as readonly string[]).includes(f)),
        'family'
      )
      const x64Cuda = (v.platform === 'windows-x64' || v.platform === 'linux-x64') && v.backend === 'cuda13'
      check(
        v.families.includes('qwen4') === qwen4Contract &&
          (!qwen4Contract ||
            ((v.backend === 'metal' || (upstream && x64Cuda && v.families.includes('qwen36'))) &&
              v.families.includes('qwen38') &&
              v.families.includes('deepseek41'))),
        'Qwen4 requires a supported platform and retains existing model families'
      )
      check(
        !v.families.includes('qwen36') ||
          (!['metal', 'sycl'].includes(v.backend) && v.platform !== 'linux-arm64-spark'),
        'Qwen3.6 backend'
      )
      check(!v.families.includes('deepseek41') || !['sycl', 'cuda12'].includes(v.backend), 'DeepSeek backend')
      if (v.family_gpu_architectures !== undefined) {
        object(v.family_gpu_architectures, ['deepseek41'])
        strings(v.family_gpu_architectures.deepseek41)
        check(
          v.family_gpu_architectures.deepseek41.every((a) =>
            (host.gpu_architectures as string[]).includes(a)
          ),
          'family GPU architectures'
        )
      }
      if (v.families.includes('deepseek41') && v.backend === 'cuda13' && host.arch === 'x64') {
        const arches = record(v.family_gpu_architectures)
          ? (v.family_gpu_architectures.deepseek41 as string[])
          : host.gpu_architectures
        check(
          arches.every((a) => ['sm_86', 'sm_89', 'sm_120'].includes(a)),
          'DeepSeek CUDA architectures'
        )
      }
      if (v.families.includes('deepseek41') && v.backend === 'hip') {
        const expected =
          host.os === 'windows' ? ['strix-halo', 'gfx1151'] : ['radeon-ai-pro-r9700', 'gfx1201']
        check(
          host.device_family === expected[0] && isDeepStrictEqual(host.gpu_architectures, [expected[1]]),
          'DeepSeek HIP family'
        )
      }
      strings(v.components)
      const selected = v.components.map((id) => {
        const c = components.get(id)
        check(
          c &&
            c.platform === v.platform &&
            (c.kind === 'control' || c.kind === 'control-deepseek' || c.backend === v.backend),
          'incompatible component'
        )
        used.add(id)
        return c
      })
      const roles = selected.map((c) => c.kind)
      check(
        new Set(roles).size === roles.length &&
          roles.includes('control') &&
          (!v.families.some((f) => f.startsWith('qwen')) || roles.includes('qwen')) &&
          (!qwen4Contract || (roles.includes('qwen4') && roles.includes('control-deepseek'))) &&
          (!v.families.includes('deepseek41') || roles.includes('deepseek')),
        'missing/duplicate role'
      )
      object(v.qualification, ['status', 'urls'])
      strings(v.qualification.urls)
      check(
        ['upstream-supported', 'atomic-qualified'].includes(String(v.qualification.status)) &&
          v.qualification.urls.every(https),
        'evidence'
      )
      const b = v.bundle
      const layout = ['python', 'component_roots']
      if (upstream) {
        object(b, ['source', 'unpacked_bytes', ...layout])
        check(
          b.source === 'upstream' && (v.platform === 'macos-arm64' || x64Cuda) && positive(b.unpacked_bytes),
          'upstream bundle'
        )
        const upstreamAssets = (v.components as string[]).map((id) => components.get(id)!)
        check(
          upstreamAssets.every(
            (c) =>
              /^https:\/\/github\.com\/Niko1221\/Strata\/releases\/download\/v\d+\.\d+\.\d+\/strata-[a-z0-9._-]+\.(?:tar\.gz|zip)$/.test(
                c.url
              ) &&
              c.archive === (v.platform === 'windows-x64' && c.kind.startsWith('control') ? 'zip' : 'tar.gz')
          ) && new Set(upstreamAssets.map((c) => c.url.split('/').at(-1))).size === upstreamAssets.length,
          'official upstream assets'
        )
      } else {
        object(b, [...blobKeys, 'bundle_manifest_sha256', ...layout])
        blob(b)
        check(digest(b.bundle_manifest_sha256), 'inventory digest')
      }
      check(
        b.python ===
          (v.platform === 'windows-x64' ? 'control/python/python.exe' : 'control/python/bin/python3'),
        'bundled Python'
      )
      object(b.component_roots, roles)
      for (const role of roles)
        check(
          b.component_roots[role] === (role.startsWith('control') ? role : 'components/' + role),
          'component root'
        )
    }
    check(used.size === components.size, 'unused component')
    releases.push(structuredClone(r) as unknown as StrataRelease)
  }
  releases.sort((a, b) => {
    const aa = strataBuildKey(a.release_id)!,
      bb = strataBuildKey(b.release_id)!
    for (let i = 0; i < aa.length; i++) if (aa[i] !== bb[i]) return bb[i]! - aa[i]!
    return 0
  })
  return { schema_version: 1, releases }
}

export function checkStrataImmutability(previous: unknown, next: unknown): void {
  const published = new Map(releaseRecords(previous).map((r) => [r.release_id, r]))
  for (const r of releaseRecords(next)) {
    const old = published.get(r.release_id)
    if (old && !isDeepStrictEqual(old, r))
      throw new Error('Immutable Strata release changed: ' + r.release_id)
  }
}
