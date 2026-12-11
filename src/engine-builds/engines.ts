import { atomicEngineDescriptor, type AtomicRelease, type AtomicVariant } from './atomic-engine.js'
import { strataDescriptor } from './strata.js'
import type { StrataHostFacts } from '../runtime/strata/index.js'
import type { StrataRelease, StrataVariant } from './strata-manifest.js'
/**
 * Everything that differs between the engines `EngineBuildsService` installs, as one table (openspec
 * change `add-foundry-local`, task 4.1): which release a manifest offers, which build fits this host,
 * which archives make it, how it is probed and recorded, what is on disk and which build is active.
 * The service only orders the steps; a new engine is a new row here, not another branch there.
 */

import { fastFlowLmDescriptor, type FastFlowLmIdentity } from './fastflowlm.js'
import { AtomicCoreError } from '../contracts/index.js'
import type { EngineBuildId, EngineBuildRef } from '../contracts/index.js'
import { listInstalledBackends, prepareSdcppTree, writeInstallRecord } from '../diffusion/install.js'
import { listInstalledAudioBuilds, prepareAudiocppTree, writeAudioInstallRecord } from '../audio/index.js'
import type { HardwareFacts } from '../hardware/index.js'
import { listDownloadedMlx, probeMlxServer, readBundledMlx, writeMlxInstallRecord } from './builds.js'
import type { BundledMlx } from './builds.js'
import type { BuildArchive } from './install.js'
import {
  listFoundryLocalBuilds,
  prepareFoundryLocalTree,
  writeFoundryLocalInstallRecord,
} from './foundry-local.js'
import { listLiteRtLmBuilds, prepareLiteRtLmTree, writeLiteRtLmInstallRecord } from './litert-lm.js'
import { listGeniexBuilds, prepareGeniexTree, writeGeniexInstallRecord } from './geniex.js'
import {
  audiocppAssetUrl,
  foundryLocalAssetUrl,
  mlxAssetUrl,
  sdcppAssetUrl,
  SUPPORTED_GENIEX_ABI,
  SUPPORTED_LITERT_LM_ABI,
} from './manifest.js'
import type {
  AudiocppManifest,
  FoundryLocalManifest,
  GgmlReleaseAsset,
  GgmlReleaseManifest,
  GeniexManifest,
  LiteRtLmManifest,
  ManifestOf,
  MlxManifest,
  SdcppManifest,
} from './manifest.js'
import { compareBuilds } from './order.js'
import { splashDescriptor } from './splash.js'
import type { SplashHost, SplashRelease } from './splash-manifest.js'
import {
  audioBackendKindOf,
  audiocppHostChoice,
  backendKindOf,
  companionFor,
  foundryLocalHostChoice,
  foundryLocalBuildCompatible,
  geniexHostChoice,
  liteRtLmHostChoice,
  mlxHostChoice,
  readFailedBackends,
  rememberFailedBackend,
  sdcppHostChoice,
  sdcppHostOf,
} from './select.js'
import type { FoundryLocalHostPlatform, LiteRtLmHostPlatform } from './select.js'
import type { GeniexHostPlatform } from '../runtime/geniex/chip.js'

/** One build on disk as the service sees it. */
export interface Build extends EngineBuildRef {
  splashRelease?: SplashRelease
  splashHostCompatible?: boolean
  atomicRelease?: AtomicRelease
  atomicHostCompatible?: boolean
  atomicVariant?: AtomicVariant
  strata?: { release: StrataRelease; variant: StrataVariant }
  /** Foundry: retained locally so downgrading core cannot activate an incompatible build offline. */
  min_core_version?: string
  /** For a bundled MLX build, `resources-dir`; otherwise the build's own directory. */
  immutable_sha256?: string
  dir: string
  installed_at_ms: number | null
  published_at: string | null
  /** Foundry Local: the C API version recorded at install; `null` when unknown. */
  c_api_version?: number | null
  /** LiteRT-LM and GenieX: the binding number recorded at install; `null` when unknown. */
  abi?: number | null
  /** GenieX: the device ids the install's probe found (`HTP0`, `GPUOpenCL`, `CPU`). */
  devices?: string[]
  /** GenieX: `geniex_version()` as the install's probe read it. */
  library_version?: string | null
}

/**
 * What a host's probe learns about an unpacked build beyond "it loads", kept in its install record
 * (GenieX, task 4.4): the devices the library found and its own version. Hosts whose probe learns
 * nothing to keep answer `void`.
 */
export interface EngineProbeFacts {
  /** Foundry Local: the maximum supported table actually provided by the loaded library. */
  cApiVersion?: number
  libraryVersion: string | null
  devices: string[]
}

/**
 * Which build of an engine with one archive per platform this host runs, or why none
 * (`foundryLocalHostPlatform`, `liteRtLmHostPlatform`, `geniexHostPlatform`); an engine may carry
 * more beside the platform (GenieX: the chip), which only its own row reads.
 */
export type EngineHostPlatform =
  { platform: string; [fact: string]: unknown } | { platform: null; reason: string }

/** What a row may read from the service's dependencies. */
export interface EngineContext {
  splashHardware?: (() => Promise<SplashHost>) | undefined
  strataHardware?: (() => Promise<StrataHostFacts>) | undefined
  /** This engine's `<data>/…/backends`. */
  env?: NodeJS.ProcessEnv | undefined
  root: string
  /** Where this engine remembers the rungs of its ladder that failed here; absent, it remembers none. */
  failedBackendsFile: string | undefined
  resourcesDir?: string | undefined
  platform: NodeJS.Platform
  hardware: () => Promise<Pick<HardwareFacts, 'osType' | 'arch' | 'cpuExtensions' | 'gpus'>>
  log?: ((level: 'info' | 'warn', message: string) => void) | undefined
  /** Which build of this engine the host runs, for the engines that are one archive per platform. */
  hostPlatform: EngineHostPlatform
  /**
   * This core's own host mode run against an unpacked build (`foundry-host probe`, `litert-host
   * probe`, `geniex-host probe`); throws `ENGINE_INSTALL_FAILED` with what it printed, and answers
   * the facts the record keeps, when the host has any. Absent where this core has none.
   */
  hostProbe?: ((buildDir: string) => Promise<EngineProbeFacts | void>) | undefined
}

export interface HostChoice {
  /** What this host would install, best first. */
  ladder: string[]
  backend_id: string | null
  /** Release selected together with the backend when the newest release varies by host. */
  release?: BuildRelease
  /** Why `backend_id` is `null`. */
  reason: string | null
}

/** An archive of a build; `sha256` and `size` are absent when the manifest does not pin them. */
export type ArchiveRef = Omit<BuildArchive, 'sha256' | 'size'> & { sha256?: string; size?: number }

export interface BuildRecordInfo {
  splashRelease?: SplashRelease
  atomicRelease?: AtomicRelease
  strataRelease?: StrataRelease
  minCoreVersion?: string
  flmIdentity?: FastFlowLmIdentity
  tag: string
  backendId: string
  sha256: string | null
  installedAtMs: number
  publishedAt: string | null
  /** Foundry Local: the release's C API version. */
  cApiVersion: number | null
  /** LiteRT-LM and GenieX: the release's binding number. */
  abi: number | null
  /** What the probe learned (`EngineProbeFacts`), for the hosts whose record keeps it. */
  probe: EngineProbeFacts | null
}

export interface BuildRelease {
  splashRelease?: SplashRelease
  atomicRelease?: AtomicRelease
  strataRelease?: StrataRelease
  min_core_version?: string
  tag: string
  published_at: string | null
  c_api_version?: number
  abi?: number
  flmIdentity?: FastFlowLmIdentity
}

export interface EngineDescriptor<M> {
  /** Filter once so catalog, update and installation use the same host-compatible candidates. */
  compatibleManifest?(manifest: M, ctx: EngineContext): M
  /** The release an install takes from the manifest, and the order key it carries. */
  release(manifest: M): BuildRelease | null
  hostChoice(ctx: EngineContext, manifest: M | null): Promise<HostChoice>
  /** The build's archive first, companions after; all unpack into one directory. */
  archives(manifest: M, backendId: string, release?: BuildRelease): ArchiveRef[]
  unpack?(
    backendId: string,
    release: BuildRelease,
    ctx: EngineContext,
    signal?: AbortSignal
  ): ((staging: string, downloads: string[]) => Promise<void>) | undefined
  /** Fix the unpacked tree up before the probe; runs even when a test replaces the probe. */
  prepare?(staging: string, ctx: EngineContext): Promise<void>
  /**
   * Make the unpacked tree runnable and prove it runs here; throws `ENGINE_INSTALL_FAILED`. What it
   * answers (if anything) reaches `record` as `info.probe`. `backendId` is the build being installed
   * (audio.cpp checks the build carries that backend and, for a GPU build, sees a device).
   */
  probe(
    staging: string,
    ctx: EngineContext,
    backendId: string,
    release?: BuildRelease,
    signal?: AbortSignal
  ): Promise<EngineProbeFacts | void>
  /** The ownership marker and `install.json`. */
  record(staging: string, info: BuildRecordInfo): Promise<void>
  builds(ctx: EngineContext): Promise<Build[]>
  /** The build the next load uses. */
  active(builds: Build[], ctx?: EngineContext): Build | undefined
  /**
   * Present when a build that fails its probe sends the install down the host's ladder (sd.cpp,
   * design D7 of `move-sdcpp-mlx-install-to-core`): remember the failed rung for this tag.
   */
  rememberFailedRung?(ctx: EngineContext, tag: string, backendId: string): Promise<void>
}

const pin = (asset: { sha256?: string; size?: number }) => ({
  ...(asset.sha256 !== undefined ? { sha256: asset.sha256 } : {}),
  ...(asset.size !== undefined ? { size: asset.size } : {}),
})

/** The failed rungs of the engine's ladder on this machine; none when it keeps no file. */
const failedRungs = (ctx: EngineContext): Promise<Set<string>> =>
  ctx.failedBackendsFile ? readFailedBackends(ctx.failedBackendsFile) : Promise.resolve(new Set())

const rememberRung = (ctx: EngineContext, tag: string, backendId: string): Promise<void> =>
  ctx.failedBackendsFile ? rememberFailedBackend(ctx.failedBackendsFile, tag, backendId) : Promise.resolve()

/** A ggml release's build and its companion (the Windows cudart beside the CUDA 12 build), as listed. */
function ggmlArchives(
  manifest: GgmlReleaseManifest,
  backendId: string,
  url: (manifest: GgmlReleaseManifest, asset: GgmlReleaseAsset) => string
): ArchiveRef[] {
  const ids = [backendId, companionFor(backendId)]
  return ids.flatMap((id) => {
    const asset = manifest.assets.find((candidate) => candidate.backend === id)
    return asset ? [{ ...pin(asset), url: url(manifest, asset), name: asset.name }] : []
  })
}

/** The newest of `builds` by the engine's order; the first one wins a tie. */
function newest(engine: EngineBuildId, builds: Build[]): Build | undefined {
  let best: Build | undefined
  for (const build of builds) if (!best || compareBuilds(engine, build, best) > 0) best = build
  return best
}

const sdcpp: EngineDescriptor<SdcppManifest> = {
  release: (manifest) => ({ tag: manifest.tag_name, published_at: null }),
  async hostChoice(ctx, manifest) {
    const host = sdcppHostOf(await ctx.hardware())
    if (!manifest) return { ladder: [], backend_id: null, reason: 'The sd.cpp manifest is unavailable.' }
    return sdcppHostChoice(host, manifest, await failedRungs(ctx))
  },
  archives: (manifest, backendId) => ggmlArchives(manifest, backendId, sdcppAssetUrl),
  probe: (staging, ctx) =>
    prepareSdcppTree(staging, { platform: ctx.platform, ...(ctx.log ? { log: ctx.log } : {}) }),
  record: (staging, info) =>
    writeInstallRecord(staging, {
      tag: info.tag,
      backendId: info.backendId,
      backend: backendKindOf(info.backendId),
      engine: 'sd-cpp',
      sha256: info.sha256,
      installedAtMs: info.installedAtMs,
      dir: staging,
    }),
  async builds(ctx) {
    return (await listInstalledBackends(ctx.root, ctx.platform))
      .filter((record) => record.engine === 'sd-cpp')
      .map((record) => ({
        tag: record.tag,
        backend_id: record.backendId,
        origin: 'downloaded',
        dir: record.dir,
        installed_at_ms: record.installedAtMs,
        published_at: null,
      }))
  },
  /** The newest install, which `selectModelInstall` hands the next load. */
  active: (builds) => builds[0],
  rememberFailedRung: rememberRung,
}

/**
 * audio.cpp (`audiocpp_server`): sd.cpp's shape throughout — one tag, the host's ladder over the same
 * backend ids (no ROCm), the cudart companion beside the Windows CUDA 12 build, flat archives (the
 * fork's `.zip`s and upstream's `.tar.gz`s alike hold the server at their root), its own failed rungs.
 * The probe runs `--version` (audio.cpp, carrying the build's backend) and, for a GPU build,
 * `--list-devices` (a device of that kind is there); a failure sends the install down the ladder.
 */
const audiocpp: EngineDescriptor<AudiocppManifest> = {
  release: (manifest) => ({ tag: manifest.tag_name, published_at: null }),
  async hostChoice(ctx, manifest) {
    const host = sdcppHostOf(await ctx.hardware())
    if (!manifest) return { ladder: [], backend_id: null, reason: 'The audio.cpp manifest is unavailable.' }
    return audiocppHostChoice(host, manifest, await failedRungs(ctx))
  },
  archives: (manifest, backendId) => ggmlArchives(manifest, backendId, audiocppAssetUrl),
  async probe(staging, ctx, backendId) {
    const backend = audioBackendKindOf(backendId)
    if (!backend)
      throw new AtomicCoreError('ENGINE_INSTALL_FAILED', `audio.cpp has no build for ${backendId}.`)
    await prepareAudiocppTree(staging, backend, {
      platform: ctx.platform,
      ...(ctx.log ? { log: ctx.log } : {}),
    })
  },
  async record(staging, info) {
    const backend = audioBackendKindOf(info.backendId)
    if (!backend)
      throw new AtomicCoreError('ENGINE_INSTALL_FAILED', `audio.cpp has no build for ${info.backendId}.`)
    await writeAudioInstallRecord(staging, {
      tag: info.tag,
      backendId: info.backendId,
      backend,
      engine: 'audio-cpp',
      sha256: info.sha256,
      installedAtMs: info.installedAtMs,
      dir: staging,
    })
  },
  async builds(ctx) {
    return (await listInstalledAudioBuilds(ctx.root, ctx.platform)).map((record) => ({
      tag: record.tag,
      backend_id: record.backendId,
      origin: 'downloaded',
      dir: record.dir,
      installed_at_ms: record.installedAtMs,
      published_at: null,
    }))
  },
  /** The newest install, as for sd.cpp: the build the audio service starts the next server from. */
  active: (builds) => builds[0],
  rememberFailedRung: rememberRung,
}

const mlx: EngineDescriptor<MlxManifest> = {
  release: (manifest) => ({
    tag: manifest.tag_name,
    published_at: manifest.published_at,
    ...(manifest.min_core_version ? { min_core_version: manifest.min_core_version } : {}),
  }),
  async hostChoice(ctx, manifest) {
    const choice = mlxHostChoice(sdcppHostOf(await ctx.hardware()), manifest)
    return { ...choice, ladder: choice.backend_id ? [choice.backend_id] : [] }
  },
  archives: (manifest, backendId) =>
    manifest.assets
      .filter((asset) => asset.backend === backendId)
      .map((asset) => ({ ...pin(asset), url: mlxAssetUrl(manifest, asset), name: asset.name })),
  probe: (staging, ctx) => probeMlxServer(staging, { platform: ctx.platform }),
  record: (staging, { cApiVersion: _cApiVersion, abi: _abi, probe: _probe, ...info }) =>
    writeMlxInstallRecord(staging, info),
  async builds(ctx) {
    const out: Build[] = (await listDownloadedMlx(ctx.root)).map((record) => ({
      tag: record.tag,
      backend_id: record.backendId,
      origin: 'downloaded',
      dir: record.dir,
      installed_at_ms: record.installedAtMs,
      published_at: record.publishedAt,
    }))
    const bundled = await readBundledMlx(ctx.resourcesDir)
    if (bundled) out.unshift(bundledMlxBuild(bundled, ctx.resourcesDir as string))
    return out
  },
  /** The newest build by `published_at`, the bundled one on a tie (spec "Две точки происхождения mlx-server"). */
  active: (builds) => newest('mlx', builds),
}

function bundledMlxBuild(bundled: BundledMlx, resourcesDir: string): Build {
  return {
    tag: bundled.tag ?? 'bundled',
    backend_id: 'macos-arm64',
    origin: 'bundled',
    dir: resourcesDir,
    installed_at_ms: null,
    published_at: bundled.published_at,
  }
}

const foundryLocal: EngineDescriptor<FoundryLocalManifest> = {
  compatibleManifest: (manifest, ctx) => ({
    ...manifest,
    releases: manifest.releases.filter((release) =>
      release.assets.some((asset) =>
        foundryLocalBuildCompatible(ctx.hostPlatform as FoundryLocalHostPlatform, {
          tag: release.tag,
          backend_id: asset.platform,
          c_api_version: release.c_api_version,
          min_core_version: release.min_core_version,
        })
      )
    ),
  }),
  release: (manifest) => {
    const newest = manifest.releases[0]
    return newest
      ? {
          tag: newest.tag,
          published_at: newest.published_at,
          c_api_version: newest.c_api_version,
          min_core_version: newest.min_core_version,
        }
      : null
  },
  hostChoice: async (ctx, manifest) =>
    foundryLocalHostChoice(ctx.hostPlatform as FoundryLocalHostPlatform, manifest?.releases[0] ?? null),
  archives(manifest, backendId) {
    const release = manifest.releases[0]
    const asset = release?.assets.find((candidate) => candidate.platform === backendId)
    return release && asset
      ? [{ ...pin(asset), url: foundryLocalAssetUrl(manifest, release, asset), name: asset.name }]
      : []
  },
  prepare: (staging, ctx) => prepareFoundryLocalTree(staging, ctx.platform),
  async probe(staging, ctx, _backendId, release) {
    if (!ctx.hostProbe)
      throw new AtomicCoreError(
        'ENGINE_INSTALL_FAILED',
        'This core has no Foundry Local host to check the build with.'
      )
    const facts = await ctx.hostProbe(staging)
    const version = facts?.libraryVersion?.trim().match(/^v?(\d+\.\d+\.\d+)(?:$|[+\s-])/u)?.[1]
    if (!release || version !== release.tag.replace(/^v/, '') || facts?.cApiVersion !== release.c_api_version)
      throw new AtomicCoreError(
        'ENGINE_INSTALL_FAILED',
        'The Foundry Local library version or C API does not match the selected release.',
        `Expected ${release?.tag} / C API ${release?.c_api_version}; loaded ${facts?.libraryVersion ?? 'unknown'} / C API ${facts?.cApiVersion ?? 'unknown'}.`
      )
    return facts
  },
  record: (staging, { abi: _abi, probe: _probe, ...info }) => writeFoundryLocalInstallRecord(staging, info),
  async builds(ctx) {
    return (await listFoundryLocalBuilds(ctx.root)).map((record) => ({
      tag: record.tag,
      backend_id: record.backendId,
      origin: 'downloaded',
      dir: record.dir,
      installed_at_ms: record.installedAtMs,
      published_at: record.publishedAt,
      c_api_version: record.cApiVersion,
      ...(record.minCoreVersion ? { min_core_version: record.minCoreVersion } : {}),
    }))
  },
  /** The newest by `published_at` among the builds whose C API this core's host binds (design D2). */
  active: (builds, ctx) =>
    newest(
      'foundry-local',
      builds.filter(
        (build) => ctx && foundryLocalBuildCompatible(ctx.hostPlatform as FoundryLocalHostPlatform, build)
      )
    ),
}

/**
 * LiteRT-LM (change `add-litert-lm-runtime`, task 4.4): the host's wheel of the newest release; the
 * native part of it goes to `lib/`, `litert-host probe --lib <staging>` of this core proves it loads.
 */
const liteRtLm: EngineDescriptor<LiteRtLmManifest> = {
  release: (manifest) => {
    const newest = manifest.releases[0] as LiteRtLmManifest['releases'][number]
    return { tag: newest.version, published_at: newest.published_at, abi: newest.abi }
  },
  hostChoice: async (ctx, manifest) =>
    liteRtLmHostChoice(ctx.hostPlatform as LiteRtLmHostPlatform, manifest?.releases[0] ?? null),
  archives(manifest, backendId) {
    const asset = manifest.releases[0]?.assets.find((candidate) => candidate.platform === backendId)
    return asset ? [{ url: asset.url, name: asset.name, sha256: asset.sha256, size: asset.size }] : []
  },
  prepare: (staging) => prepareLiteRtLmTree(staging),
  async probe(staging, ctx) {
    if (!ctx.hostProbe)
      throw new AtomicCoreError(
        'ENGINE_INSTALL_FAILED',
        'This core has no LiteRT-LM host to check the build with.'
      )
    await ctx.hostProbe(staging)
  },
  record: (staging, { cApiVersion: _cApiVersion, probe: _probe, ...info }) =>
    writeLiteRtLmInstallRecord(staging, info),
  async builds(ctx) {
    return (await listLiteRtLmBuilds(ctx.root)).map((record) => ({
      tag: record.tag,
      backend_id: record.backendId,
      origin: 'downloaded',
      dir: record.dir,
      installed_at_ms: record.installedAtMs,
      published_at: record.publishedAt,
      abi: record.abi,
    }))
  },
  /** The newest by `published_at` among the builds whose ABI this core's host binds (design D2). */
  active: (builds) =>
    newest(
      'litert-lm',
      builds.filter((build) => build.abi != null && SUPPORTED_LITERT_LM_ABI.includes(build.abi))
    ),
}

/**
 * GenieX (change `add-geniex-runtime`, task 4.4): the SDK zip of the newest release; `lib/**` of it
 * goes to the build, `geniex-host probe --lib <staging>` of this core proves the library loads and
 * names the devices it sees, which the record keeps for `GET /runtimes/geniex/accelerators`.
 */
const geniex: EngineDescriptor<GeniexManifest> = {
  release: (manifest) => {
    const newest = manifest.releases[0] as GeniexManifest['releases'][number]
    return { tag: newest.version, published_at: newest.published_at, abi: newest.abi }
  },
  hostChoice: async (ctx, manifest) =>
    geniexHostChoice(ctx.hostPlatform as GeniexHostPlatform, manifest?.releases[0] ?? null),
  archives(manifest, backendId) {
    const asset = manifest.releases[0]?.assets.find((candidate) => candidate.platform === backendId)
    return asset ? [{ url: asset.url, name: asset.name, sha256: asset.sha256, size: asset.size }] : []
  },
  prepare: (staging) => prepareGeniexTree(staging),
  async probe(staging, ctx) {
    if (!ctx.hostProbe)
      throw new AtomicCoreError(
        'ENGINE_INSTALL_FAILED',
        'This core has no GenieX host to check the build with.'
      )
    return ctx.hostProbe(staging)
  },
  record: (staging, { cApiVersion: _cApiVersion, probe, ...info }) =>
    writeGeniexInstallRecord(staging, {
      ...info,
      libraryVersion: probe?.libraryVersion ?? null,
      devices: probe?.devices ?? [],
    }),
  async builds(ctx) {
    return (await listGeniexBuilds(ctx.root)).map((record) => ({
      tag: record.tag,
      backend_id: record.backendId,
      origin: 'downloaded',
      dir: record.dir,
      installed_at_ms: record.installedAtMs,
      published_at: record.publishedAt,
      abi: record.abi,
      devices: record.devices,
      library_version: record.libraryVersion,
    }))
  },
  /** The newest by `published_at` among the builds whose ABI this core's host binds (design D2). */
  active: (builds) =>
    newest(
      'geniex',
      builds.filter((build) => build.abi != null && SUPPORTED_GENIEX_ABI.includes(build.abi))
    ),
}

export const ENGINE_DESCRIPTORS: { [K in EngineBuildId]: EngineDescriptor<ManifestOf[K]> } = {
  'sd-cpp': sdcpp,
  'mlx': mlx,
  'foundry-local': foundryLocal,
  'litert-lm': liteRtLm,
  'fastflowlm': fastFlowLmDescriptor,
  'atomic-engine': atomicEngineDescriptor,
  'strata': strataDescriptor,
  'splash': splashDescriptor,
  'geniex': geniex,
  'audio-cpp': audiocpp,
}
