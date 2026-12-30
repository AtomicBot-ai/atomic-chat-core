import atomicFixture from '../../test/fixtures/atomic-engine/manifest.json' with { type: 'json' }
import {
  parseAtomicManifest,
  r2AdditionalWeights,
  r2ModelId,
  r2Uncensored,
  type AtomicManifest,
} from './atomic-engine.js'
import strataFixture from '../../test/fixtures/strata/manifest.json' with { type: 'json' }
import { parseStrataManifest } from './strata-manifest.js'
import { writeStrataBuild } from './strata-install.js'
import type { StrataHostFacts } from '../runtime/strata/index.js'
import type { StrataManifest } from './strata-manifest.js'
import { flmRelease } from '../../test/helpers/fastflowlm-manifest.js'
import { parseFastFlowLmManifest, type FastFlowLmManifest } from './fastflowlm-manifest.js'
import { createHash } from 'node:crypto'
import { chmod, lstat, mkdir, readdir, readFile, readlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { c as tarCreate } from 'tar'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { FixtureHttpServer } from '../../test/helpers/fixture-http-server.js'
import { makeTmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import type { TmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import { AtomicCoreError } from '../contracts/index.js'
import type { EngineBuildId, CoreEvents } from '../contracts/index.js'
import { Downloader } from '../downloads/index.js'
import type { DownloaderEventName } from '../downloads/index.js'
import type { HardwareFacts } from '../hardware/index.js'
import { makeZip } from '../../test/helpers/make-zip.js'
import { OWNER_MARKER } from '../diffusion/install.js'
import { writeLiteRtLmInstallRecord } from './litert-lm.js'
import { writeGeniexInstallRecord } from './geniex.js'
import { ENGINE_DESCRIPTORS } from './engines.js'
import type { Build, EngineContext, EngineProbeFacts } from './engines.js'
import {
  parseAudiocppManifest,
  parseFoundryLocalManifest,
  parseGeniexManifest,
  parseLiteRtLmManifest,
  parseMlxManifest,
  parseSdcppManifest,
} from './manifest.js'
import type {
  AudiocppManifest,
  FoundryLocalManifest,
  GeniexManifest,
  LiteRtLmManifest,
  ManifestRead,
  MlxManifest,
  SdcppManifest,
} from './manifest.js'
import type { FoundryLocalHostPlatform, LiteRtLmHostPlatform } from './select.js'
import type { GeniexHostPlatform } from '../runtime/geniex/chip.js'
import { EngineBuildsService, IDLE_ENGINE_HOST, parseEngineBuildId } from './service.js'
import type { EngineHost } from './service.js'

/** Real child processes (the probes): under a loaded machine a first exec of a fresh script is slow. */
vi.setConfig({ testTimeout: 20_000 })

const POSIX = process.platform !== 'win32'
const server = new FixtureHttpServer()
const MIRROR = 'https://mirror.test/releases'

beforeAll(async () => {
  await server.start()
})
afterAll(async () => {
  await server.stop()
})

let data: TmpDataFolder
beforeEach(async () => {
  data = await makeTmpDataFolder('atomic-engine-builds-')
  server.files.clear()
  server.requests.length = 0
})
afterEach(() => data.cleanup())

const sha = (body: Buffer) => createHash('sha256').update(body).digest('hex')

/** A `.tar.gz` holding executable shell scripts. */
async function archive(name: string, scripts: Record<string, string>): Promise<Buffer> {
  const dir = join(data.root, 'archive-src', name)
  await mkdir(dir, { recursive: true })
  for (const [file, body] of Object.entries(scripts)) {
    await writeFile(join(dir, file), `#!/bin/sh\n${body}\n`)
    await chmod(join(dir, file), 0o755)
  }
  const out = join(data.root, 'archive-src', `${name}.tar.gz`)
  await tarCreate({ gzip: true, cwd: dir, file: out }, Object.keys(scripts))
  return readFile(out)
}

const SD_OK = {
  'sd-server': 'echo stable-diffusion.cpp',
  'sd-cli': 'echo "stable-diffusion.cpp usage: --cfg-scale"',
}
const SD_BROKEN = {
  'sd-server': 'exit 1',
  'sd-cli': 'echo "error while loading shared libraries: libvulkan.so.1" >&2; exit 127',
}
const MLX_OK = { 'mlx-server': 'echo "usage: mlx-server [-h] [--host HOST]"' }
const MLX_BROKEN = { 'mlx-server': 'echo "Library not loaded: @rpath/libmlx.dylib" >&2; exit 134' }

interface Served {
  name: string
  body: Buffer
  sha256?: string
  delayMs?: number
}

/** Serve archives under `/releases/<tag>/<name>` and describe them as a manifest asset each. */
function serve(tag: string, files: Record<string, Served>) {
  for (const file of Object.values(files))
    server.files.set(`/releases/${tag}/${file.name}`, {
      body: file.body,
      ...(file.delayMs ? { delayMs: file.delayMs } : {}),
    })
  return Object.entries(files).map(([backend, file]) => ({
    backend,
    name: file.name,
    sha256: file.sha256 ?? sha(file.body),
    size: file.body.length,
  }))
}

function sdManifest(tag: string, assets: ReturnType<typeof serve>): SdcppManifest {
  return parseSdcppManifest({ tag_name: tag, download_base: MIRROR, assets })
}

function mlxManifest(tag: string, publishedAt: string, assets: ReturnType<typeof serve>): MlxManifest {
  // Served from the same fixture origin: `mlxAssetUrl` is github.com/<repo>/releases/download/…
  return parseMlxManifest({
    tag_name: tag,
    upstream_repo: 'AtomicBot-ai/mlx-vlm',
    published_at: publishedAt,
    assets,
  })
}

const LINUX_VULKAN: Pick<HardwareFacts, 'osType' | 'arch' | 'cpuExtensions' | 'gpus'> = {
  osType: 'linux',
  arch: 'x86_64',
  cpuExtensions: [],
  gpus: [
    {
      name: 'Radeon',
      vendor: 'AMD',
      total_memory: 8192,
      uuid: 'gpu-0',
      driver_version: '',
      nvidia_info: null,
      vulkan_info: { index: 0, device_type: 'DiscreteGpu', api_version: '1.3', device_id: 1 },
    } as never,
  ],
}
const MAC_ARM = { osType: 'macos', arch: 'arm64', cpuExtensions: [], gpus: [] }

class FakeHost implements EngineHost {
  readonly calls: string[] = []
  used: string[] = []
  private tail: Promise<unknown> = Promise.resolve()
  exclusive<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.tail.then(fn)
    this.tail = run.catch(() => {})
    return run
  }
  inUse(): Promise<string[]> {
    return Promise.resolve([...this.used])
  }
  activate(dir: string, replaced: boolean): Promise<void> {
    this.calls.push(`activate ${dir} ${String(replaced)}`)
    return Promise.resolve()
  }
}

function harness(
  opts: {
    strataHardware?: () => Promise<StrataHostFacts>
    strataProbe?: (dir: string) => Promise<void>
    atomicProbe?: (dir: string) => Promise<void>
    facts?: typeof LINUX_VULKAN | typeof MAC_ARM
    space?: number
    resourcesDir?: string
    platform?: NodeJS.Platform
    foundryLocalHost?: FoundryLocalHostPlatform
    foundryProbe?: (dir: string) => Promise<EngineProbeFacts | void>
    liteRtLmHost?: LiteRtLmHostPlatform
    liteRtLmProbe?: (dir: string) => Promise<void>
    geniexHost?: GeniexHostPlatform
    /** The `geniex-host probe` stand-in: what the core's prober returns, as `hostProbes.geniex` does. */
    geniexProbe?: (dir: string) => Promise<EngineProbeFacts | void>
  } = {}
) {
  const manifests: {
    'sd-cpp': ManifestRead<SdcppManifest>
    'mlx': ManifestRead<MlxManifest>
    'foundry-local': ManifestRead<FoundryLocalManifest>
    'litert-lm': ManifestRead<LiteRtLmManifest>
    'atomic-engine': ManifestRead<AtomicManifest>
    'strata': ManifestRead<StrataManifest>
    'fastflowlm': ManifestRead<FastFlowLmManifest>
    'geniex': ManifestRead<GeniexManifest>
    'audio-cpp': ManifestRead<AudiocppManifest>
  } = {
    'sd-cpp': { manifest: null, source: null, fetched_at: null, error: 'offline' },
    'mlx': { manifest: null, source: null, fetched_at: null, error: 'offline' },
    'foundry-local': { manifest: null, source: null, fetched_at: null, error: 'offline' },
    'litert-lm': { manifest: null, source: null, fetched_at: null, error: 'offline' },
    'atomic-engine': { manifest: null, source: null, fetched_at: null, error: 'offline' },
    'strata': { manifest: null, source: null, fetched_at: null, error: 'offline' },
    'fastflowlm': { manifest: null, source: null, fetched_at: null, error: 'offline' },
    'geniex': { manifest: null, source: null, fetched_at: null, error: 'offline' },
    'audio-cpp': { manifest: null, source: null, fetched_at: null, error: 'offline' },
  }
  const events: Array<{ name: string; payload: unknown }> = []
  const changed: Array<CoreEvents['engine-build:changed']> = []
  const engineChanged: Array<CoreEvents['engine:changed']> = []
  const rewrite: typeof fetch = (input, init) => {
    const url = String(input)
      .replace('https://github.com/AtomicBot-ai/atomic-chat-core/releases/download', server.url('/releases'))
      .replace(MIRROR, server.url('/releases'))
      .replace('https://github.com/AtomicBot-ai/atomic-engine/releases/download', server.url('/releases'))
      .replace('https://github.com/AtomicBot-ai/mlx-vlm/releases/download', server.url('/releases'))
      .replace('https://github.com/microsoft/foundry-local/releases/download', server.url('/releases'))
      .replace('https://github.com/0xShug0/audio.cpp/releases/download', server.url('/releases'))
      .replace('https://files.pythonhosted.org/packages', server.url('/releases'))
      .replace(
        'https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-geniex',
        server.url('/releases')
      )
    return fetch(url, init)
  }
  const downloader = new Downloader({
    dataFolder: data.root,
    platform: 'linux',
    fetch: rewrite,
    availableSpace: async () => undefined,
    sleep: async () => {},
    emit: <K extends DownloaderEventName>(name: K, payload: CoreEvents[K]) => events.push({ name, payload }),
  })
  const hosts: Record<EngineBuildId, FakeHost> = {
    'sd-cpp': new FakeHost(),
    'mlx': new FakeHost(),
    'foundry-local': new FakeHost(),
    'litert-lm': new FakeHost(),
    'atomic-engine': new FakeHost(),
    'strata': new FakeHost(),
    'splash': new FakeHost(),
    'fastflowlm': new FakeHost(),
    'geniex': new FakeHost(),
    'audio-cpp': new FakeHost(),
  }
  let clock = 1_000
  const service = new EngineBuildsService({
    ...(opts.strataHardware ? { strataHardware: opts.strataHardware } : {}),
    dataFolder: data.root,
    roots: {
      'sd-cpp': data.layout.diffusion.backendsDir,
      'mlx': data.layout.provider('mlx').backendsDir,
      'foundry-local': FOUNDRY_ROOT(),
      'litert-lm': LITERT_ROOT(),
      'atomic-engine': data.layout.provider('atomic-engine').backendsDir,
      'strata': data.layout.provider('strata').backendsDir,
      'splash': data.layout.provider('splash').backendsDir,
      'fastflowlm': data.layout.provider('fastflowlm').backendsDir,
      'geniex': GENIEX_ROOT(),
      'audio-cpp': data.layout.audio.backendsDir,
    },
    failedBackendsFiles: {
      'sd-cpp': join(data.layout.diffusion.root, 'failed-backends.json'),
      'audio-cpp': data.layout.audio.failedBackendsFile,
    },
    resourcesDir: opts.resourcesDir,
    platform: opts.platform ?? 'linux',
    downloader,
    manifests: {
      'sd-cpp': { read: async () => manifests['sd-cpp'] },
      'mlx': { read: async () => manifests.mlx },
      'foundry-local': { read: async () => manifests['foundry-local'] },
      'litert-lm': { read: async () => manifests['litert-lm'] },
      'atomic-engine': {
        read: async () => manifests['atomic-engine'],
        cached: async () => manifests['atomic-engine'].manifest,
      },
      'strata': { read: async () => manifests.strata },
      'splash': {
        read: async () => ({ manifest: null, source: null, fetched_at: null, error: 'not configured' }),
      },
      'fastflowlm': { read: async () => manifests.fastflowlm },
      'geniex': { read: async () => manifests.geniex },
      'audio-cpp': { read: async () => manifests['audio-cpp'] },
    },
    hostPlatforms: {
      'foundry-local': opts.foundryLocalHost ?? { platform: 'linux-x64' },
      'litert-lm': opts.liteRtLmHost ?? { platform: 'linux-x64' },
      'fastflowlm': { platform: 'linux-x64-npu' },
      'geniex': opts.geniexHost ?? { platform: 'win-arm64', chip: 'x-elite' },
    },
    hostProbes: {
      ...(opts.foundryProbe
        ? {
            'foundry-local': async (dir: string) => {
              const facts = await opts.foundryProbe!(dir)
              const tag = dir.split(/[\\/]/).at(-2)!.replace(/^v/, '')
              return facts ?? { libraryVersion: tag, cApiVersion: tag === '2.4.0' ? 3 : 2, devices: [] }
            },
          }
        : {}),
      ...(opts.geniexProbe ? { geniex: opts.geniexProbe } : {}),
    },
    probe: {
      ...(opts.atomicProbe ? { 'atomic-engine': opts.atomicProbe } : {}),
      ...(opts.strataProbe ? { strata: opts.strataProbe } : {}),
      ...(opts.liteRtLmProbe ? { 'litert-lm': opts.liteRtLmProbe } : {}),
    },
    hardware: async () => opts.facts ?? LINUX_VULKAN,
    hosts,
    availableSpace: async () => opts.space,
    emit: (name, payload) =>
      name === 'engine-build:changed'
        ? changed.push(payload as CoreEvents['engine-build:changed'])
        : engineChanged.push(payload as CoreEvents['engine:changed']),
    now: () => (clock += 1),
  })
  const setSd = (manifest: SdcppManifest) => {
    manifests['sd-cpp'] = { manifest, source: 'remote', fetched_at: 1, error: null }
  }
  const setMlx = (manifest: MlxManifest) => {
    manifests.mlx = { manifest, source: 'remote', fetched_at: 1, error: null }
  }
  const setFoundry = (manifest: FoundryLocalManifest) => {
    manifests['foundry-local'] = { manifest, source: 'remote', fetched_at: 1, error: null }
  }
  const setLiteRtLm = (manifest: LiteRtLmManifest) => {
    manifests['litert-lm'] = { manifest, source: 'remote', fetched_at: 1, error: null }
  }
  const setGeniex = (manifest: GeniexManifest) => {
    manifests.geniex = { manifest, source: 'remote', fetched_at: 1, error: null }
  }
  const setAudio = (manifest: AudiocppManifest) => {
    manifests['audio-cpp'] = { manifest, source: 'remote', fetched_at: 1, error: null }
  }
  return {
    service,
    downloader,
    events,
    changed,
    engineChanged,
    hosts,
    setSd,
    setMlx,
    setFoundry,
    setLiteRtLm,
    setGeniex,
    setAudio,
    manifests,
  }
}

const FOUNDRY_ROOT = () => join(data.root, 'foundry-local', 'backends')
const LITERT_ROOT = () => join(data.root, 'litert-lm', 'backends')
const GENIEX_ROOT = () => join(data.root, 'geniex', 'backends')

/** A Foundry Local archive: the libraries as plain files, plus the debug symbols Microsoft ships. */
async function foundryArchive(name: string, files: Record<string, string>): Promise<Buffer> {
  const dir = join(data.root, 'archive-src', name)
  for (const [file, body] of Object.entries(files)) {
    await mkdir(join(dir, file, '..'), { recursive: true })
    await writeFile(join(dir, file), body)
  }
  const out = join(data.root, 'archive-src', `${name}.tgz`)
  await tarCreate({ gzip: true, cwd: dir, file: out }, ['include', 'lib'])
  return readFile(out)
}

const FOUNDRY_LINUX = {
  'include/foundry_local/foundry_local_c.h': '#define FOUNDRY_LOCAL_API_VERSION 2',
  'lib/libfoundry_local.so': 'so',
  'lib/libfoundry_local.so.dbg': 'debug',
  'lib/libonnxruntime.so': 'ort',
  'lib/libonnxruntime-genai.so': 'genai',
  'lib/foundry_local.pdb': 'pdb',
  'lib/libfoundry_local.dylib.dSYM/Contents/Info.plist': 'plist',
}

function foundryManifest(
  releases: Array<{
    tag: string
    published_at: string
    c_api_version?: number
    assets: ReturnType<typeof serve>
  }>
): FoundryLocalManifest {
  return parseFoundryLocalManifest(
    {
      schema_version: 1,
      upstream_repo: 'microsoft/foundry-local',
      releases: releases.map((release) => ({
        tag: release.tag,
        published_at: release.published_at,
        min_core_version: '0.1.0',
        c_api_version: release.c_api_version ?? 2,
        assets: release.assets.map(({ backend, ...asset }) => ({ platform: backend, ...asset })),
      })),
    },
    { coreVersion: '9.9.9', cApiVersions: [2, 3] }
  )
}

const ls = (dir: string) => readdir(dir).catch(() => [] as string[])
const archiveRequests = () =>
  server.requests.filter((r) => r.method === 'GET' && r.path.startsWith('/releases/'))

describe('IDLE_ENGINE_HOST', () => {
  it('runs what it is handed, holds nothing and activates nothing', async () => {
    expect(await IDLE_ENGINE_HOST.exclusive(async () => 7)).toBe(7)
    expect(await IDLE_ENGINE_HOST.inUse()).toEqual([])
    await expect(IDLE_ENGINE_HOST.activate('/x', false)).resolves.toBeUndefined()
  })
})

describe('parseEngineBuildId', () => {
  it('knows the engine-build ids only', () => {
    expect(parseEngineBuildId('mlx')).toBe('mlx')
    expect(parseEngineBuildId('audio-cpp')).toBe('audio-cpp')
    expect(parseEngineBuildId('foundry-local')).toBe('foundry-local')
    expect(parseEngineBuildId('litert-lm')).toBe('litert-lm')
    expect(() => parseEngineBuildId('llamacpp')).toThrow(
      expect.objectContaining({ code: 'INVALID_ARGUMENT' })
    )
  })
})

describe.skipIf(!POSIX)('EngineBuildsService.install (task 3.1)', () => {
  it('downloads, checks, probes, marks and renames an sd.cpp build into place, then activates it', async () => {
    const h = harness()
    const tag = 'master-900-aaaaaaa'
    h.setSd(
      sdManifest(
        tag,
        serve(tag, { 'linux-vulkan-x64': { name: 'sd-vulkan.tar.gz', body: await archive('v', SD_OK) } })
      )
    )

    const result = await h.service.install('sd-cpp', { task_id: 'diffusion-backend-x' })

    const dir = join(data.layout.diffusion.backendsDir, tag, 'linux-vulkan-x64')
    expect(result).toEqual({
      installed: true,
      build: { tag, backend_id: 'linux-vulkan-x64', origin: 'downloaded' },
      retired: [],
      kept_in_use: [],
    })
    expect((await ls(dir)).sort()).toEqual(['.atomic-owned', 'install.json', 'sd-cli', 'sd-server'])
    expect(JSON.parse(await readFile(join(dir, 'install.json'), 'utf8'))).toMatchObject({
      tag,
      backendId: 'linux-vulkan-x64',
      backend: 'vulkan',
      engine: 'sd-cpp',
    })
    // Nothing but the build is left beside it: no staging, no archive.
    expect(await ls(join(data.layout.diffusion.backendsDir, tag))).toEqual(['linux-vulkan-x64'])
    expect(h.hosts['sd-cpp'].calls).toEqual([`activate ${dir} false`])
    expect(h.changed).toEqual([{ engine: 'sd-cpp', reason: 'install' }])
    expect(
      h.events.some(
        (e) =>
          e.name === 'download:progress' && (e.payload as { taskId: string }).taskId === 'diffusion-backend-x'
      )
    ).toBe(true)
  })

  it('installs MLX the same way, recording the release date', async () => {
    const h = harness({ facts: MAC_ARM })
    const tag = 'mlxvlm-macos-arm64-1234567'
    h.setMlx(
      mlxManifest(
        tag,
        '2026-10-02T00:00:00Z',
        serve(tag, { 'macos-arm64': { name: 'mlx.tar.gz', body: await archive('m', MLX_OK) } })
      )
    )

    const result = await h.service.install('mlx', { task_id: 'mlx-install' })

    const dir = join(data.layout.provider('mlx').backendsDir, tag, 'macos-arm64')
    expect(result.installed).toBe(true)
    expect(JSON.parse(await readFile(join(dir, 'install.json'), 'utf8'))).toMatchObject({
      tag,
      backendId: 'macos-arm64',
      publishedAt: '2026-10-02T00:00:00Z',
    })
    expect(await h.service.resolveMlxBinary()).toBe(join(dir, 'mlx-server'))
  })

  it('refuses a tampered archive: removed, nothing unpacked, ENGINE_INSTALL_FAILED', async () => {
    const h = harness()
    const tag = 'master-900-aaaaaaa'
    h.setSd(
      sdManifest(
        tag,
        serve(tag, {
          'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('v', SD_OK), sha256: '0'.repeat(64) },
        })
      )
    )

    await expect(h.service.install('sd-cpp', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      message: expect.stringMatching(/does not match the manifest/),
    })
    expect(await ls(join(data.layout.diffusion.backendsDir, tag))).toEqual([])
    expect(h.hosts['sd-cpp'].calls).toEqual([])
    expect(h.changed).toEqual([])
  })

  it('fails with the probe output when the last build on the ladder does not run, keeping the active build', async () => {
    const h = harness({ facts: MAC_ARM })
    const tag = 'mlxvlm-macos-arm64-1234567'
    h.setMlx(
      mlxManifest(
        tag,
        '2026-10-02T00:00:00Z',
        serve(tag, { 'macos-arm64': { name: 'mlx.tar.gz', body: await archive('m', MLX_BROKEN) } })
      )
    )

    const error = await h.service.install('mlx', { task_id: 't' }).catch((e: unknown) => e)
    expect(error).toBeInstanceOf(AtomicCoreError)
    expect(error).toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      details: expect.stringMatching(/Library not loaded/),
    })
    expect(await ls(join(data.layout.provider('mlx').backendsDir, tag))).toEqual([])
    expect(await h.service.resolveMlxBinary()).toBeUndefined()
  })

  it('walks down the ladder when a build unpacks but fails its probe, and remembers it', async () => {
    const h = harness()
    const tag = 'master-900-aaaaaaa'
    h.setSd(
      sdManifest(
        tag,
        serve(tag, {
          'linux-vulkan-x64': { name: 'sd-vulkan.tar.gz', body: await archive('v', SD_BROKEN) },
          'linux-cpu-x64': { name: 'sd-cpu.tar.gz', body: await archive('c', SD_OK) },
        })
      )
    )

    const result = await h.service.install('sd-cpp', { task_id: 'one-task' })

    expect(result).toMatchObject({
      installed: true,
      build: { backend_id: 'linux-cpu-x64' },
      failed_backend_ids: ['linux-vulkan-x64'],
    })
    expect(await ls(join(data.layout.diffusion.backendsDir, tag))).toEqual(['linux-cpu-x64'])
    expect(
      JSON.parse(await readFile(join(data.layout.diffusion.root, 'failed-backends.json'), 'utf8'))
    ).toEqual([`${tag}/linux-vulkan-x64`])
    const progress = h.events
      .filter((e) => e.name === 'download:progress')
      .map((e) => (e.payload as { taskId: string }).taskId)
    expect(new Set(progress)).toEqual(new Set(['one-task']))
    expect((await h.service.catalog('sd-cpp')).host_backend_id).toBe('linux-cpu-x64')
  })

  it('does not walk down on a bad hash: that is not "this build does not run here"', async () => {
    const h = harness()
    const tag = 'master-900-aaaaaaa'
    h.setSd(
      sdManifest(
        tag,
        serve(tag, {
          'linux-vulkan-x64': {
            name: 'sd-vulkan.tar.gz',
            body: await archive('v', SD_OK),
            sha256: '0'.repeat(64),
          },
          'linux-cpu-x64': { name: 'sd-cpu.tar.gz', body: await archive('c', SD_OK) },
        })
      )
    )
    await expect(h.service.install('sd-cpp', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
    })
    expect(await ls(join(data.layout.diffusion.backendsDir, tag))).toEqual([])
  })

  it('stops on a cancel mid-download, removes the staging and leaves the installed build alone', async () => {
    const h = harness()
    const old = 'master-883-137f740'
    h.setSd(
      sdManifest(
        old,
        serve(old, { 'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('o', SD_OK) } })
      )
    )
    await h.service.install('sd-cpp', { task_id: 'first' })

    const tag = 'master-900-aaaaaaa'
    h.setSd(
      sdManifest(
        tag,
        serve(tag, {
          'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('n', SD_OK), delayMs: 2_000 },
        })
      )
    )
    const install = h.service.install('sd-cpp', { task_id: 'second' }).catch((e: unknown) => e)
    await waitFor(() => archiveRequests().some((r) => r.path.startsWith(`/releases/${tag}/`)))
    expect(h.downloader.cancel('second')).toBe(true)

    expect(await install).toMatchObject({ code: 'CANCELLED' })
    expect(await ls(join(data.layout.diffusion.backendsDir, tag))).toEqual([])
    expect(await ls(join(data.layout.diffusion.backendsDir, old))).toEqual(['linux-vulkan-x64'])
    expect((await h.service.catalog('sd-cpp')).active).toMatchObject({ tag: old })
  })

  it('answers installed: false for the same build without force, and reinstalls it with force', async () => {
    const h = harness()
    const tag = 'master-900-aaaaaaa'
    h.setSd(
      sdManifest(
        tag,
        serve(tag, { 'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('v', SD_OK) } })
      )
    )
    await h.service.install('sd-cpp', { task_id: 't1' })
    const before = archiveRequests().length

    expect(await h.service.install('sd-cpp', { task_id: 't2' })).toMatchObject({
      installed: false,
      reason: 'already-installed',
    })
    expect(archiveRequests()).toHaveLength(before)

    expect(await h.service.install('sd-cpp', { task_id: 't3', force: true })).toMatchObject({
      installed: true,
    })
    const dir = join(data.layout.diffusion.backendsDir, tag, 'linux-vulkan-x64')
    expect(h.hosts['sd-cpp'].calls.at(-1)).toBe(`activate ${dir} true`)
    expect(await ls(join(data.layout.diffusion.backendsDir, tag))).toEqual(['linux-vulkan-x64'])
  })

  it('never installs a build older than the active one, force or not', async () => {
    const h = harness()
    const newer = 'master-900-aaaaaaa'
    h.setSd(
      sdManifest(
        newer,
        serve(newer, { 'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('n', SD_OK) } })
      )
    )
    await h.service.install('sd-cpp', { task_id: 't1' })
    const older = 'master-883-137f740'
    h.setSd(
      sdManifest(
        older,
        serve(older, { 'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('o', SD_OK) } })
      )
    )
    const before = archiveRequests().length

    for (const force of [false, true])
      expect(await h.service.install('sd-cpp', { task_id: 't', force })).toEqual({
        installed: false,
        reason: 'active-is-newer',
        build: { tag: older, backend_id: 'linux-vulkan-x64', origin: 'downloaded' },
        retired: [],
        kept_in_use: [],
      })
    expect(archiveRequests()).toHaveLength(before)
    expect(await ls(join(data.layout.diffusion.backendsDir, newer))).toEqual(['linux-vulkan-x64'])
  })

  it('refuses a second install of the same engine while one runs', async () => {
    const h = harness()
    const tag = 'master-900-aaaaaaa'
    h.setSd(
      sdManifest(
        tag,
        serve(tag, {
          'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('v', SD_OK), delayMs: 300 },
        })
      )
    )
    const first = h.service.install('sd-cpp', { task_id: 'a' })
    await expect(h.service.install('sd-cpp', { task_id: 'b' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_IN_PROGRESS',
    })
    expect((await first).installed).toBe(true)
  })

  it('downloads nothing when the manifest is unavailable, the disk is too small or the build is unpinned', async () => {
    const offline = harness()
    await expect(offline.service.install('mlx', { task_id: 't' })).rejects.toMatchObject({
      code: 'UPSTREAM_ERROR',
    })

    const small = harness({ space: 10 })
    const tag = 'master-900-aaaaaaa'
    small.setSd(
      sdManifest(
        tag,
        serve(tag, { 'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('v', SD_OK) } })
      )
    )
    await expect(small.service.install('sd-cpp', { task_id: 't' })).rejects.toMatchObject({
      code: 'BACKEND_INSUFFICIENT_DISK_SPACE',
    })

    const unpinned = harness()
    unpinned.setSd(
      parseSdcppManifest({
        tag_name: tag,
        download_base: MIRROR,
        assets: [{ backend: 'linux-vulkan-x64', name: 'sd.tar.gz' }],
      })
    )
    await expect(unpinned.service.install('sd-cpp', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      message: expect.stringMatching(/does not pin/),
    })
    expect(archiveRequests()).toEqual([])
  })

  it('activates under the load lock and deletes no other build, used or not', async () => {
    const h = harness()
    const install = async (tag: string) => {
      h.setSd(
        sdManifest(
          tag,
          serve(tag, { 'linux-vulkan-x64': { name: `${tag}.tar.gz`, body: await archive(tag, SD_OK) } })
        )
      )
      return h.service.install('sd-cpp', { task_id: tag })
    }
    const dirOf = (tag: string) => join(data.layout.diffusion.backendsDir, tag, 'linux-vulkan-x64')
    await install('master-883-137f740')
    // A server whose exit could not be confirmed still runs from master-883.
    h.hosts['sd-cpp'].used = [dirOf('master-883-137f740')]

    const second = await install('master-900-aaaaaaa')
    expect(second).toMatchObject({ retired: [], kept_in_use: [] })
    expect(await ls(data.layout.diffusion.backendsDir)).toEqual(['master-883-137f740', 'master-900-aaaaaaa'])
    const catalog = await h.service.catalog('sd-cpp')
    expect(catalog.installed.map((b) => [b.tag, b.in_use, b.active])).toEqual(
      expect.arrayContaining([
        ['master-883-137f740', true, false],
        ['master-900-aaaaaaa', false, true],
      ])
    )

    h.hosts['sd-cpp'].used = []
    expect(await install('master-901-bbbbbbb')).toMatchObject({ retired: [], kept_in_use: [] })
    expect(await ls(data.layout.diffusion.backendsDir)).toEqual([
      'master-883-137f740',
      'master-900-aaaaaaa',
      'master-901-bbbbbbb',
    ])
    expect((await h.service.catalog('sd-cpp')).active).toMatchObject({ tag: 'master-901-bbbbbbb' })
  })

  it('refuses a host no build fits', async () => {
    const h = harness({ facts: { osType: 'macos', arch: 'x86_64', cpuExtensions: [], gpus: [] } })
    const tag = 'mlxvlm-macos-arm64-1234567'
    h.setMlx(
      mlxManifest(
        tag,
        '2026-10-02T00:00:00Z',
        serve(tag, { 'macos-arm64': { name: 'mlx.tar.gz', body: await archive('m', MLX_OK) } })
      )
    )
    await expect(h.service.install('mlx', { task_id: 't' })).rejects.toMatchObject({
      code: 'UNSUPPORTED_BACKEND',
      message: expect.stringMatching(/Apple Silicon/),
    })
  })
})

async function waitFor(predicate: () => boolean, timeoutMs = 5_000): Promise<void> {
  const start = Date.now()
  while (!predicate()) {
    if (Date.now() - start > timeoutMs) throw new Error('waitFor timed out')
    await new Promise((resolve) => setTimeout(resolve, 10))
  }
}

describe('EngineBuildsService.catalog host_download_bytes', () => {
  const PIN = '0'.repeat(64)
  const WIN_CUDA: typeof LINUX_VULKAN = {
    osType: 'windows',
    arch: 'x86_64',
    cpuExtensions: [],
    gpus: [
      {
        name: 'GeForce',
        vendor: 'NVIDIA',
        total_memory: 8192,
        uuid: 'gpu-0',
        driver_version: '560.94',
        nvidia_info: { index: 0, compute_capability: '8.9' },
        vulkan_info: null,
      } as never,
    ],
  }

  it('sizes the MLX build this host would install with nothing installed, which the update check does not', async () => {
    const h = harness({ facts: MAC_ARM })
    h.setMlx(
      mlxManifest('mlxvlm-macos-arm64-1234567', '2026-10-02T00:00:00Z', [
        { backend: 'macos-arm64', name: 'mlx.tar.gz', sha256: PIN, size: 210_000_000 },
      ])
    )
    expect(await h.service.catalog('mlx')).toMatchObject({
      host_backend_id: 'macos-arm64',
      host_download_bytes: 210_000_000,
      installed: [],
      active: null,
    })
    expect(await h.service.checkUpdates('mlx')).toEqual({ update_needed: false, current: null, target: null })
  })

  it('counts the cudart companion with the Windows CUDA build of sd.cpp', async () => {
    const h = harness({ facts: WIN_CUDA })
    h.setSd(
      parseSdcppManifest({
        tag_name: 'master-900-aaaaaaa',
        download_base: MIRROR,
        assets: [
          { backend: 'win-cuda12-x64', name: 'sd-cuda.zip', sha256: PIN, size: 300 },
          { backend: 'win-cudart-cu12', name: 'cudart.zip', sha256: PIN, size: 200, companion: true },
          { backend: 'win-cpu-x64', name: 'sd-cpu.zip', sha256: PIN, size: 50 },
        ],
      })
    )
    expect(await h.service.catalog('sd-cpp')).toMatchObject({
      host_backend_id: 'win-cuda12-x64',
      host_download_bytes: 500,
    })
  })

  it('is null without a manifest, without a host build, or when the manifest leaves a size out', async () => {
    expect(await harness().service.catalog('mlx')).toMatchObject({
      manifest: null,
      host_backend_id: null,
      host_download_bytes: null,
    })

    const intel = harness({ facts: { osType: 'macos', arch: 'x86_64', cpuExtensions: [], gpus: [] } })
    intel.setMlx(
      mlxManifest('mlxvlm-macos-arm64-1234567', '2026-10-02T00:00:00Z', [
        { backend: 'macos-arm64', name: 'mlx.tar.gz', sha256: PIN, size: 210_000_000 },
      ])
    )
    expect(await intel.service.catalog('mlx')).toMatchObject({
      host_backend_id: null,
      host_download_bytes: null,
    })

    const unsized = harness()
    unsized.setSd(
      parseSdcppManifest({
        tag_name: 'master-900-aaaaaaa',
        download_base: MIRROR,
        assets: [{ backend: 'linux-vulkan-x64', name: 'sd.tar.gz', sha256: PIN }],
      })
    )
    expect(await unsized.service.catalog('sd-cpp')).toMatchObject({
      host_backend_id: 'linux-vulkan-x64',
      host_download_bytes: null,
    })
  })
})

describe('MLX from two origins (task 3.3)', () => {
  const resources = () => join(data.root, 'resources')
  async function bundle(meta?: { tag: string; published_at: string }): Promise<void> {
    await mkdir(resources(), { recursive: true })
    await writeFile(join(resources(), 'mlx-server'), 'bin')
    if (meta) await writeFile(join(resources(), 'mlx-server.json'), JSON.stringify(meta))
  }
  async function download(tag: string, publishedAt: string): Promise<string> {
    const dir = join(data.layout.provider('mlx').backendsDir, tag, 'macos-arm64')
    await mkdir(dir, { recursive: true })
    await writeFile(join(dir, 'mlx-server'), 'bin')
    await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n')
    await writeFile(
      join(dir, 'install.json'),
      JSON.stringify({ tag, backendId: 'macos-arm64', sha256: null, installedAtMs: 1, publishedAt })
    )
    return dir
  }
  const AUG = { tag: 'mlxvlm-macos-arm64-07ba5a1', published_at: '2026-08-28T10:38:38Z' }

  it.each([
    ['only the installer', async (): Promise<void> => bundle(AUG), 'bundled'],
    [
      'only a download',
      async (): Promise<void> => void (await download('mlxvlm-macos-arm64-aaaaaaa', '2026-09-10T00:00:00Z')),
      'downloaded',
    ],
    [
      'a newer download',
      async () => {
        await bundle(AUG)
        await download('mlxvlm-macos-arm64-aaaaaaa', '2026-10-02T00:00:00Z')
      },
      'downloaded',
    ],
    [
      'a newer installer',
      async () => {
        await bundle({ ...AUG, published_at: '2026-10-02T00:00:00Z' })
        await download('mlxvlm-macos-arm64-aaaaaaa', '2026-09-10T00:00:00Z')
      },
      'bundled',
    ],
    [
      'a tie, which the installer wins',
      async () => {
        await bundle(AUG)
        await download('mlxvlm-macos-arm64-aaaaaaa', AUG.published_at)
      },
      'bundled',
    ],
    [
      'an installer without metadata, older than any download',
      async () => {
        await bundle()
        await download('mlxvlm-macos-arm64-aaaaaaa', '2000-01-01T00:00:00Z')
      },
      'downloaded',
    ],
    ['nothing', async () => {}, null],
  ] as const)('resolves %s', async (_name, setup, origin) => {
    await setup()
    const h = harness({ facts: MAC_ARM, resourcesDir: resources() })
    const binary = await h.service.resolveMlxBinary()
    if (origin === null) expect(binary).toBeUndefined()
    else if (origin === 'bundled') expect(binary).toBe(join(resources(), 'mlx-server'))
    else
      expect(binary).toBe(
        join(
          data.layout.provider('mlx').backendsDir,
          'mlxvlm-macos-arm64-aaaaaaa',
          'macos-arm64',
          'mlx-server'
        )
      )
  })

  it('lists the installer build as active and not removable, and refuses to remove it', async () => {
    await bundle(AUG)
    const h = harness({ facts: MAC_ARM, resourcesDir: resources() })
    const catalog = await h.service.catalog('mlx')
    expect(catalog.installed).toEqual([
      {
        tag: AUG.tag,
        backend_id: 'macos-arm64',
        origin: 'bundled',
        installed_at_ms: null,
        published_at: AUG.published_at,
        removable: false,
        in_use: false,
        active: true,
      },
    ])
    expect(catalog.active).toMatchObject({ origin: 'bundled' })
    await expect(h.service.remove('mlx', AUG.tag, 'macos-arm64')).rejects.toMatchObject({
      code: 'INVALID_REQUEST',
      details: 'bundled',
    })
  })

  it('at start keeps the downloads no newer than the installer, which stays the active build', async () => {
    await bundle({ ...AUG, published_at: '2026-10-02T00:00:00Z' })
    await download('mlxvlm-macos-arm64-aaaaaaa', '2026-09-10T00:00:00Z')
    await download('mlxvlm-macos-arm64-bbbbbbb', '2026-10-02T00:00:00Z')
    const h = harness({ facts: MAC_ARM, resourcesDir: resources() })
    await h.service.startupCleanup()
    expect(await ls(data.layout.provider('mlx').backendsDir)).toEqual([
      'mlxvlm-macos-arm64-aaaaaaa',
      'mlxvlm-macos-arm64-bbbbbbb',
    ])
    expect(h.changed).toEqual([])
    expect(await h.service.resolveMlxBinary()).toBe(join(resources(), 'mlx-server'))
  })

  it('does not install a build as recent as the installer one: the installer would still run', async () => {
    await bundle(AUG)
    const h = harness({ facts: MAC_ARM, resourcesDir: resources() })
    const tag = 'mlxvlm-macos-arm64-abcdef0'
    h.setMlx(
      mlxManifest(
        tag,
        AUG.published_at,
        serve(tag, { 'macos-arm64': { name: 'mlx.tar.gz', body: await archive('m', MLX_OK) } })
      )
    )
    expect(await h.service.install('mlx', { task_id: 't', force: true })).toMatchObject({
      installed: false,
      reason: 'already-installed',
      build: { origin: 'bundled' },
    })
    expect(archiveRequests()).toEqual([])
    expect(h.hosts.mlx.calls).toEqual([])
  })

  it('at start keeps a download newer than the installer, and reports nothing when nothing went', async () => {
    await bundle(AUG)
    await download('mlxvlm-macos-arm64-aaaaaaa', '2026-10-02T00:00:00Z')
    const h = harness({ facts: MAC_ARM, resourcesDir: resources() })
    await h.service.startupCleanup()
    expect(await ls(data.layout.provider('mlx').backendsDir)).toEqual(['mlxvlm-macos-arm64-aaaaaaa'])
    expect(h.changed).toEqual([])
  })
})

describe('startup cleanup of sd.cpp', () => {
  it('clears the leftovers of an interrupted install without reporting a change', async () => {
    const leftover = join(
      data.layout.diffusion.backendsDir,
      'master-900-aaaaaaa',
      'linux-vulkan-x64.incoming-7'
    )
    await mkdir(leftover, { recursive: true })
    const h = harness()
    await h.service.startupCleanup()
    expect(await ls(join(data.layout.diffusion.backendsDir, 'master-900-aaaaaaa'))).toEqual([])
    expect(h.changed).toEqual([])
  })

  it('removes the leftovers of an interrupted install and never a build', async () => {
    const root = data.layout.diffusion.backendsDir
    const build = async (tag: string, installedAtMs: number) => {
      const dir = join(root, tag, 'linux-vulkan-x64')
      await mkdir(dir, { recursive: true })
      await writeFile(join(dir, 'sd-server'), 'bin')
      await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n')
      await writeFile(
        join(dir, 'install.json'),
        JSON.stringify({
          tag,
          backendId: 'linux-vulkan-x64',
          backend: 'vulkan',
          engine: 'sd-cpp',
          sha256: null,
          installedAtMs,
        })
      )
      return dir
    }
    await build('master-883-137f740', 1)
    const active = await build('master-900-aaaaaaa', 2)
    await mkdir(`${active}.incoming-5`, { recursive: true })
    await mkdir(`${active}.incoming-5.download`, { recursive: true })
    await mkdir(join(root, 'master-900-aaaaaaa', 'foreign'), { recursive: true })
    const h = harness()
    await h.service.startupCleanup()
    expect(await ls(root)).toEqual(['master-883-137f740', 'master-900-aaaaaaa'])
    expect((await ls(join(root, 'master-900-aaaaaaa'))).sort()).toEqual(['foreign', 'linux-vulkan-x64'])
    expect(h.changed).toEqual([])
  })
})

describe.skipIf(!POSIX)('EngineBuildsService.remove (task 3.4)', () => {
  async function installed(h: ReturnType<typeof harness>, tag: string) {
    h.setSd(
      sdManifest(
        tag,
        serve(tag, { 'linux-vulkan-x64': { name: `${tag}.tar.gz`, body: await archive(tag, SD_OK) } })
      )
    )
    await h.service.install('sd-cpp', { task_id: tag })
    return join(data.layout.diffusion.backendsDir, tag, 'linux-vulkan-x64')
  }

  it('removes a downloaded build under the load lock and says so', async () => {
    const h = harness()
    await installed(h, 'master-900-aaaaaaa')
    const order: string[] = []
    const host = h.hosts['sd-cpp']
    const exclusive = host.exclusive.bind(host)
    host.exclusive = <T>(fn: () => Promise<T>) => {
      order.push('lock')
      return exclusive(fn)
    }
    expect(await h.service.remove('sd-cpp', 'master-900-aaaaaaa', 'linux-vulkan-x64')).toEqual({
      removed: true,
    })
    expect(order).toEqual(['lock'])
    expect(await ls(data.layout.diffusion.backendsDir)).toEqual([])
    expect(h.changed.at(-1)).toEqual({ engine: 'sd-cpp', reason: 'uninstall' })
  })

  it('says every install and removal on engine:changed too, with the same reason; the start removes no build to say', async () => {
    const h = harness()
    const first = await installed(h, 'master-883-aaaaaaa')
    h.hosts['sd-cpp'].used = [first]
    const second = await installed(h, 'master-900-bbbbbbb')
    h.hosts['sd-cpp'].used = []
    await h.service.startupCleanup()
    await h.service.remove('sd-cpp', 'master-900-bbbbbbb', 'linux-vulkan-x64')
    expect(second).toContain('master-900-bbbbbbb')
    expect(h.engineChanged).toEqual(h.changed)
    expect(h.engineChanged.map((event) => event.reason)).toEqual(['install', 'install', 'uninstall'])
  })

  it('refuses the active build when the caller asks, with the reason in details', async () => {
    const h = harness()
    await installed(h, 'master-900-aaaaaaa')
    await expect(
      h.service.remove('sd-cpp', 'master-900-aaaaaaa', 'linux-vulkan-x64', { refuseActive: true })
    ).rejects.toMatchObject({ code: 'INVALID_REQUEST', details: 'active' })
    expect(await ls(join(data.layout.diffusion.backendsDir, 'master-900-aaaaaaa'))).toEqual([
      'linux-vulkan-x64',
    ])
  })

  it('refuses a build in use, a folder it did not mark and anything outside its root; a missing build is removed: false', async () => {
    const h = harness()
    const dir = await installed(h, 'master-900-aaaaaaa')
    h.hosts['sd-cpp'].used = [dir]
    await expect(h.service.remove('sd-cpp', 'master-900-aaaaaaa', 'linux-vulkan-x64')).rejects.toMatchObject({
      code: 'BACKEND_IN_USE',
    })
    expect(await ls(join(data.layout.diffusion.backendsDir, 'master-900-aaaaaaa'))).toEqual([
      'linux-vulkan-x64',
    ])

    await mkdir(join(data.layout.diffusion.backendsDir, 'master-1-aaaaaaa', 'hand-made'), { recursive: true })
    await expect(h.service.remove('sd-cpp', 'master-1-aaaaaaa', 'hand-made')).rejects.toMatchObject({
      code: 'INVALID_REQUEST',
    })
    await expect(h.service.remove('sd-cpp', '..', 'models')).rejects.toMatchObject({
      code: 'INVALID_REQUEST',
    })
    const before = h.changed.length
    expect(await h.service.remove('mlx', 'mlxvlm-macos-arm64-0000000', 'macos-arm64')).toEqual({
      removed: false,
    })
    expect(h.changed).toHaveLength(before)
  })
})

describe.skipIf(!POSIX)('Foundry Local builds (task 4.5)', () => {
  it.each([
    { libraryVersion: '2.1.0', cApiVersion: 3, devices: [] },
    { libraryVersion: '2.4.0', cApiVersion: 2, devices: [] },
    { libraryVersion: null, cApiVersion: 3, devices: [] },
  ])(
    'rejects a Foundry staging identity mismatch %j before activating or stopping the old build',
    async (facts) => {
      const h = harness({ foundryProbe: async () => facts })
      h.setFoundry(
        foundryManifest([
          {
            tag: 'v2.4.0',
            published_at: '2026-11-09T00:00:00Z',
            c_api_version: 3,
            assets: serve('v2.4.0', {
              'linux-x64': {
                name: 'foundry-local-linux-x64.tgz',
                body: await foundryArchive('mismatch', FOUNDRY_LINUX),
              },
            }),
          },
        ])
      )
      await expect(h.service.install('foundry-local', { task_id: 'mismatch' })).rejects.toMatchObject({
        code: 'ENGINE_INSTALL_FAILED',
      })
      expect(h.hosts['foundry-local'].calls).toEqual([])
      expect(await ls(join(FOUNDRY_ROOT(), 'v2.4.0'))).toEqual([])
    }
  )

  it.each([
    ['linux-arm64', '2.31', 'v2.1.0'],
    ['linux-arm64', '2.34', 'v2.4.0'],
    ['linux-x64', '2.28', 'v2.4.0'],
  ] as const)(
    'uses the same compatible Foundry release for %s glibc %s online and offline',
    async (platform, glibcVersion, expected) => {
      const h = harness({ foundryLocalHost: { platform, glibcVersion }, foundryProbe: async () => {} })
      const releases = []
      for (const [tag, date, api] of [
        ['v2.1.0', '2026-09-30T00:00:00Z', 2],
        ['v2.4.0', '2026-11-09T00:00:00Z', 3],
      ] as const) {
        releases.push({
          tag,
          published_at: date,
          c_api_version: api,
          assets: serve(tag, {
            [platform]: {
              name: `foundry-local-${platform}.tgz`,
              body: await foundryArchive(tag, FOUNDRY_LINUX),
            },
          }),
        })
      }
      h.setFoundry(foundryManifest([releases[0]!]))
      await h.service.install('foundry-local', { task_id: 'old-compatible' })
      h.setFoundry(foundryManifest(releases))
      expect((await h.service.catalog('foundry-local')).manifest?.tag).toBe(expected)
      const result = await h.service.install('foundry-local', { task_id: 'compatible' })
      expect(result.build.tag).toBe(expected)
      const record = JSON.parse(
        await readFile(join(FOUNDRY_ROOT(), expected, platform, 'install.json'), 'utf8')
      )
      expect(record.minCoreVersion).toBe('0.1.0')
      expect(await h.service.checkUpdates('foundry-local')).toMatchObject({ update_needed: false })
      const offline = harness({ foundryLocalHost: { platform, glibcVersion } })
      expect(await offline.service.activeDir('foundry-local')).toBe(join(FOUNDRY_ROOT(), expected, platform))
      if (platform === 'linux-arm64') {
        const oldHost = harness({ foundryLocalHost: { platform, glibcVersion: '2.31' } })
        expect(await oldHost.service.activeDir('foundry-local')).toBe(
          join(FOUNDRY_ROOT(), 'v2.1.0', platform)
        )
      }
      const unsupported = harness({ foundryLocalHost: { platform: null, reason: 'unsupported' } })
      expect(await unsupported.service.activeDir('foundry-local')).toBeUndefined()
    }
  )

  it('installs the host archive: debug symbols gone, the Linux soname added, probed in staging, then activated', async () => {
    const probed: string[] = []
    const h = harness({
      foundryProbe: async (dir) => {
        probed.push(dir)
        // The probe runs against the fixed tree, before it takes the target's place.
        expect(await readlink(join(dir, 'lib', 'libonnxruntime.so.1'))).toBe('libonnxruntime.so')
      },
    })
    h.setFoundry(
      foundryManifest([
        {
          tag: 'v2.1.0',
          published_at: '2026-09-30T00:43:42Z',
          assets: serve('v2.1.0', {
            'linux-x64': {
              name: 'foundry-local-linux-x64.tgz',
              body: await foundryArchive('fl', FOUNDRY_LINUX),
            },
          }),
        },
      ])
    )

    const result = await h.service.install('foundry-local', { task_id: 'foundry-local-engine' })

    const dir = join(FOUNDRY_ROOT(), 'v2.1.0', 'linux-x64')
    expect(result).toMatchObject({ installed: true, build: { tag: 'v2.1.0', backend_id: 'linux-x64' } })
    expect(probed).toEqual([expect.stringMatching(/linux-x64\.incoming-\d+$/)])
    expect((await ls(join(dir, 'lib'))).sort()).toEqual([
      'libfoundry_local.so',
      'libonnxruntime-genai.so',
      'libonnxruntime.so',
      'libonnxruntime.so.1',
    ])
    expect((await lstat(join(dir, 'lib', 'libonnxruntime.so.1'))).isSymbolicLink()).toBe(true)
    expect(JSON.parse(await readFile(join(dir, 'install.json'), 'utf8'))).toMatchObject({
      tag: 'v2.1.0',
      backendId: 'linux-x64',
      publishedAt: '2026-09-30T00:43:42Z',
      cApiVersion: 2,
    })
    expect(h.hosts['foundry-local'].calls).toEqual([`activate ${dir} false`])
    const catalog = await h.service.catalog('foundry-local')
    expect(catalog.manifest).toMatchObject({ tag: 'v2.1.0', published_at: '2026-09-30T00:43:42Z' })
    expect(catalog.active).toMatchObject({ tag: 'v2.1.0', backend_id: 'linux-x64', removable: true })
  })

  it('adds no soname off Linux and keeps one the archive already has', async () => {
    const mac = harness({
      platform: 'darwin',
      foundryLocalHost: { platform: 'macos-arm64' },
      foundryProbe: async () => {},
    })
    mac.setFoundry(
      foundryManifest([
        {
          tag: 'v2.1.0',
          published_at: '2026-09-30T00:43:42Z',
          assets: serve('v2.1.0', {
            'macos-arm64': {
              name: 'foundry-local-osx-arm64.tgz',
              body: await foundryArchive('mac', FOUNDRY_LINUX),
            },
          }),
        },
      ])
    )
    await mac.service.install('foundry-local', { task_id: 't-mac' })
    expect(await ls(join(FOUNDRY_ROOT(), 'v2.1.0', 'macos-arm64', 'lib'))).not.toContain(
      'libonnxruntime.so.1'
    )

    const linux = harness({ foundryProbe: async () => {} })
    linux.setFoundry(
      foundryManifest([
        {
          tag: 'v2.2.0',
          published_at: '2026-10-30T00:00:00Z',
          assets: serve('v2.2.0', {
            'linux-x64': {
              name: 'foundry-local-linux-x64.tgz',
              body: await foundryArchive('own-soname', {
                ...FOUNDRY_LINUX,
                'lib/libonnxruntime.so.1': 'real ort',
              }),
            },
          }),
        },
      ])
    )
    await linux.service.install('foundry-local', { task_id: 't-linux' })
    expect(
      await readFile(join(FOUNDRY_ROOT(), 'v2.2.0', 'linux-x64', 'lib', 'libonnxruntime.so.1'), 'utf8')
    ).toBe('real ort')
  })

  it('leaves nothing behind for a tampered archive or a failed probe', async () => {
    const tampered = harness({ foundryProbe: async () => {} })
    tampered.setFoundry(
      foundryManifest([
        {
          tag: 'v2.1.0',
          published_at: '2026-09-30T00:43:42Z',
          assets: serve('v2.1.0', {
            'linux-x64': {
              name: 'foundry-local-linux-x64.tgz',
              body: await foundryArchive('t', FOUNDRY_LINUX),
              sha256: 'e'.repeat(64),
            },
          }),
        },
      ])
    )
    await expect(tampered.service.install('foundry-local', { task_id: 't1' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
    })
    expect(await ls(join(FOUNDRY_ROOT(), 'v2.1.0'))).toEqual([])

    const broken = harness({
      foundryProbe: async () => {
        throw new AtomicCoreError(
          'ENGINE_INSTALL_FAILED',
          'The Foundry Local library does not load on this computer.',
          'libatomic.so.1: cannot open shared object file'
        )
      },
    })
    broken.setFoundry(
      foundryManifest([
        {
          tag: 'v2.1.0',
          published_at: '2026-09-30T00:43:42Z',
          assets: serve('v2.1.0', {
            'linux-x64': {
              name: 'foundry-local-linux-x64.tgz',
              body: await foundryArchive('b', FOUNDRY_LINUX),
            },
          }),
        },
      ])
    )
    await expect(broken.service.install('foundry-local', { task_id: 't2' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      details: expect.stringContaining('libatomic.so.1'),
    })
    expect(await ls(join(FOUNDRY_ROOT(), 'v2.1.0'))).toEqual([])
    expect((await broken.service.catalog('foundry-local')).installed).toEqual([])
  })

  it('makes the newest build by release date active, skipping one this core does not speak', async () => {
    const h = harness({ foundryProbe: async () => {} })
    for (const [tag, published, cApi] of [
      ['v2.0.0', '2026-08-01T00:00:00Z', 2],
      ['v2.1.0', '2026-09-30T00:43:42Z', 2],
    ] as const) {
      h.setFoundry(
        foundryManifest([
          {
            tag,
            published_at: published,
            c_api_version: cApi,
            assets: serve(tag, {
              'linux-x64': {
                name: 'foundry-local-linux-x64.tgz',
                body: await foundryArchive(tag, FOUNDRY_LINUX),
              },
            }),
          },
        ])
      )
      await h.service.install('foundry-local', { task_id: `t-${tag}` })
    }
    expect((await h.service.catalog('foundry-local')).active).toMatchObject({ tag: 'v2.1.0' })
    // What the Foundry Local runtime and accelerators start their host from (task 6.4).
    expect(await h.service.activeDir('foundry-local')).toBe(join(FOUNDRY_ROOT(), 'v2.1.0', 'linux-x64'))
    expect(await harness().service.activeDir('mlx')).toBeUndefined()

    // A newer build whose record names a C API this core no longer binds is never the active one.
    const newer = join(FOUNDRY_ROOT(), 'v3.0.0', 'linux-x64')
    await mkdir(newer, { recursive: true })
    await writeFile(join(newer, '.atomic-owned'), 'atomic-chat\n')
    await mkdir(join(newer, 'lib'), { recursive: true })
    await writeFile(join(newer, 'lib', 'libfoundry_local.so'), 'so')
    await writeFile(
      join(newer, 'install.json'),
      JSON.stringify({
        tag: 'v3.0.0',
        backendId: 'linux-x64',
        sha256: null,
        installedAtMs: 5,
        publishedAt: '2026-12-01T00:00:00Z',
        cApiVersion: 99,
      })
    )
    const catalog = await h.service.catalog('foundry-local')
    expect(catalog.installed.map((build) => build.tag).sort()).toEqual(['v2.0.0', 'v2.1.0', 'v3.0.0'])
    expect(catalog.active).toMatchObject({ tag: 'v2.1.0' })
  })

  it('offers nothing on a host without a Foundry Local archive, saying why', async () => {
    const h = harness({
      foundryLocalHost: { platform: null, reason: 'Foundry Local needs macOS 15 or newer.' },
    })
    h.setFoundry(
      foundryManifest([
        {
          tag: 'v2.1.0',
          published_at: '2026-09-30T00:43:42Z',
          assets: serve('v2.1.0', {
            'linux-x64': {
              name: 'foundry-local-linux-x64.tgz',
              body: await foundryArchive('n', FOUNDRY_LINUX),
            },
          }),
        },
      ])
    )
    expect(await h.service.catalog('foundry-local')).toMatchObject({
      host_backend_id: null,
      host_reason: 'Foundry Local needs macOS 15 or newer.',
    })
    await expect(h.service.install('foundry-local', { task_id: 't' })).rejects.toMatchObject({
      code: 'UNSUPPORTED_BACKEND',
    })
  })
})

const LITERT_WHEEL = 'litert_lm_api-0.18.1-py3-none-manylinux_2_27_x86_64.whl'
const litertWheel = (): Buffer =>
  makeZip([
    { name: 'litert_lm/__init__.py', data: Buffer.from('py') },
    { name: 'litert_lm/liblitert-lm.so', data: Buffer.from('so'), mode: 0o777 },
    { name: 'litert_lm_api-0.18.1.dist-info/RECORD', data: Buffer.from('record') },
  ])

/** Serve one wheel per release under `/releases/<version>/` and describe the releases as conf does. */
function litertManifest(
  releases: Array<{ version: string; published_at: string; body: Buffer; sha256?: string }>
): LiteRtLmManifest {
  return parseLiteRtLmManifest(
    {
      schema_version: 1,
      releases: releases.map((release) => {
        server.files.set(`/releases/${release.version}/${LITERT_WHEEL}`, { body: release.body })
        return {
          version: release.version,
          published_at: release.published_at,
          min_core_version: '0.1.0',
          abi: 1,
          assets: [
            {
              platform: 'linux-x64',
              url: `https://files.pythonhosted.org/packages/${release.version}/${LITERT_WHEEL}`,
              name: LITERT_WHEEL,
              size: release.body.length,
              sha256: release.sha256 ?? sha(release.body),
            },
          ],
        }
      }),
    },
    { coreVersion: '9.9.9', abis: [1] }
  )
}

describe('LiteRT-LM builds (task 4.4)', () => {
  it('installs the host wheel: native files under lib/, probed in staging, recorded with its ABI, activated', async () => {
    const probed: string[] = []
    const h = harness({ liteRtLmProbe: async (dir) => void probed.push(dir) })
    h.setLiteRtLm(
      litertManifest([{ version: '0.18.1', published_at: '2026-10-19T22:44:33Z', body: litertWheel() }])
    )

    const result = await h.service.install('litert-lm', { task_id: 'litert-lm-engine' })

    const dir = join(LITERT_ROOT(), '0.18.1', 'linux-x64')
    expect(result).toMatchObject({ installed: true, build: { tag: '0.18.1', backend_id: 'linux-x64' } })
    expect(probed).toEqual([expect.stringMatching(/linux-x64\.incoming-\d+$/)])
    expect((await ls(dir)).sort()).toEqual([OWNER_MARKER, 'install.json', 'lib'].sort())
    expect(await ls(join(dir, 'lib'))).toEqual(['liblitert-lm.so'])
    expect(JSON.parse(await readFile(join(dir, 'install.json'), 'utf8'))).toMatchObject({
      tag: '0.18.1',
      backendId: 'linux-x64',
      publishedAt: '2026-10-19T22:44:33Z',
      abi: 1,
    })
    expect(h.hosts['litert-lm'].calls).toEqual([`activate ${dir} false`])
    const catalog = await h.service.catalog('litert-lm')
    expect(catalog.manifest).toMatchObject({ tag: '0.18.1', published_at: '2026-10-19T22:44:33Z' })
    expect(catalog.active).toMatchObject({ tag: '0.18.1', backend_id: 'linux-x64', removable: true })
  })

  it('refuses a wheel whose sha256 differs from conf and leaves nothing behind, unprobed', async () => {
    const probed: string[] = []
    const h = harness({ liteRtLmProbe: async (dir) => void probed.push(dir) })
    h.setLiteRtLm(
      litertManifest([
        {
          version: '0.18.1',
          published_at: '2026-10-19T22:44:33Z',
          body: litertWheel(),
          sha256: 'a'.repeat(64),
        },
      ])
    )
    await expect(h.service.install('litert-lm', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
    })
    expect(probed).toEqual([])
    expect(await ls(join(LITERT_ROOT(), '0.18.1'))).toEqual([])
  })

  it('deletes the staging tree when the probe fails, the error carrying what the host printed', async () => {
    const h = harness({
      liteRtLmProbe: async () => {
        throw new AtomicCoreError(
          'ENGINE_INSTALL_FAILED',
          'litert-host probe failed.',
          'dlopen: no such file'
        )
      },
    })
    h.setLiteRtLm(
      litertManifest([{ version: '0.18.1', published_at: '2026-10-19T22:44:33Z', body: litertWheel() }])
    )
    await expect(h.service.install('litert-lm', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      details: 'dlopen: no such file',
    })
    expect(await ls(join(LITERT_ROOT(), '0.18.1'))).toEqual([])
    expect(h.hosts['litert-lm'].calls).toEqual([])
  })

  it('activates the newest build by published_at among those whose ABI this core binds', async () => {
    const h = harness()
    const make = async (version: string, publishedAt: string, abi: number) => {
      const dir = join(LITERT_ROOT(), version, 'linux-x64')
      await mkdir(join(dir, 'lib'), { recursive: true })
      await writeFile(join(dir, 'lib', 'liblitert-lm.so'), 'so')
      await writeLiteRtLmInstallRecord(dir, {
        tag: version,
        backendId: 'linux-x64',
        sha256: null,
        installedAtMs: 1,
        publishedAt,
        abi,
      })
    }
    await make('0.17.0', '2026-08-01T00:00:00Z', 1)
    await make('0.18.1', '2026-10-19T22:44:33Z', 1)
    await make('0.19.0', '2026-12-01T00:00:00Z', 2)
    const catalog = await h.service.catalog('litert-lm')
    expect(catalog.installed.map((build) => build.tag).sort()).toEqual(['0.17.0', '0.18.1', '0.19.0'])
    expect(catalog.active).toMatchObject({ tag: '0.18.1' })
  })

  it('offers nothing on a host without a LiteRT-LM wheel, saying why', async () => {
    const h = harness({ liteRtLmHost: { platform: null, reason: 'LiteRT-LM runs on Windows x64 only.' } })
    h.setLiteRtLm(
      litertManifest([{ version: '0.18.1', published_at: '2026-10-19T22:44:33Z', body: litertWheel() }])
    )
    const catalog = await h.service.catalog('litert-lm')
    expect(catalog).toMatchObject({
      host_backend_id: null,
      host_reason: 'LiteRT-LM runs on Windows x64 only.',
    })
  })
})

// ---------------------------------------------------------------------------------------------
// GenieX (change add-geniex-runtime, task 4.4)
// ---------------------------------------------------------------------------------------------

const GENIEX_ZIP = (version: string) => `geniex-sdk-windows-arm64-v${version}.zip`
const geniexSdk = (): Buffer =>
  makeZip([
    { name: 'sdk-windows-arm64/lib/geniex.dll', data: Buffer.from('core') },
    { name: 'sdk-windows-arm64/lib/llama_cpp/geniex_plugin.dll', data: Buffer.from('plugin') },
    { name: 'sdk-windows-arm64/lib/llama_cpp/libggml-htp-v73.so', data: Buffer.from('htp') },
    { name: 'sdk-windows-arm64/bin/geniex-bench.exe', data: Buffer.from('bench') },
    { name: 'sdk-windows-arm64/include/geniex.h', data: Buffer.from('h') },
  ])

/** Serve one zip per release under `/releases/<version>/` and describe the releases as conf does. */
function geniexManifest(
  releases: Array<{ version: string; published_at: string; body: Buffer; sha256?: string; abi?: number }>
): GeniexManifest {
  return parseGeniexManifest(
    {
      schema_version: 1,
      releases: releases.map((release) => {
        server.files.set(`/releases/${release.version}/${GENIEX_ZIP(release.version)}`, {
          body: release.body,
        })
        return {
          version: release.version,
          published_at: release.published_at,
          min_core_version: '0.1.0',
          abi: release.abi ?? 1,
          assets: [
            {
              platform: 'win-arm64',
              url: `https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-geniex/${release.version}/${GENIEX_ZIP(release.version)}`,
              name: GENIEX_ZIP(release.version),
              size: release.body.length,
              sha256: release.sha256 ?? sha(release.body),
            },
          ],
        }
      }),
    },
    { coreVersion: '9.9.9', abis: [1] }
  )
}

describe('GenieX builds (task 4.4)', () => {
  it('installs the SDK: lib/** under the build, probed in staging, recorded with its ABI and the devices the probe found, activated', async () => {
    const probed: string[] = []
    const h = harness({
      geniexProbe: async (dir) => {
        probed.push(dir)
        return { libraryVersion: '0.9.3', devices: ['HTP0', 'GPUOpenCL', 'CPU'] }
      },
    })
    h.setGeniex(
      geniexManifest([{ version: '0.9.3', published_at: '2026-10-19T23:09:06Z', body: geniexSdk() }])
    )

    const result = await h.service.install('geniex', { task_id: 'geniex-engine' })

    const dir = join(GENIEX_ROOT(), '0.9.3', 'win-arm64')
    expect(result).toMatchObject({ installed: true, build: { tag: '0.9.3', backend_id: 'win-arm64' } })
    expect(probed).toEqual([expect.stringMatching(/win-arm64\.incoming-\d+$/)])
    expect((await ls(dir)).sort()).toEqual([OWNER_MARKER, 'install.json', 'lib'].sort())
    expect((await ls(join(dir, 'lib'))).sort()).toEqual(['geniex.dll', 'llama_cpp'])
    expect(JSON.parse(await readFile(join(dir, 'install.json'), 'utf8'))).toMatchObject({
      tag: '0.9.3',
      backendId: 'win-arm64',
      publishedAt: '2026-10-19T23:09:06Z',
      abi: 1,
      libraryVersion: '0.9.3',
      devices: ['HTP0', 'GPUOpenCL', 'CPU'],
    })
    expect(h.hosts.geniex.calls).toEqual([`activate ${dir} false`])
    const catalog = await h.service.catalog('geniex')
    expect(catalog.manifest).toMatchObject({ tag: '0.9.3', published_at: '2026-10-19T23:09:06Z' })
    expect(catalog.active).toMatchObject({ tag: '0.9.3', backend_id: 'win-arm64', removable: true })
  })

  it('refuses a zip whose sha256 differs from conf and leaves nothing behind, unprobed', async () => {
    const probed: string[] = []
    const h = harness({ geniexProbe: async (dir) => void probed.push(dir) })
    h.setGeniex(
      geniexManifest([
        { version: '0.9.3', published_at: '2026-10-19T23:09:06Z', body: geniexSdk(), sha256: 'a'.repeat(64) },
      ])
    )
    await expect(h.service.install('geniex', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
    })
    expect(probed).toEqual([])
    expect(await ls(join(GENIEX_ROOT(), '0.9.3'))).toEqual([])
  })

  it('deletes the staging tree when the probe fails, the error carrying what the host printed', async () => {
    const h = harness({
      geniexProbe: async () => {
        throw new AtomicCoreError('ENGINE_INSTALL_FAILED', 'geniex-host probe failed.', 'LoadLibraryW: 126')
      },
    })
    h.setGeniex(
      geniexManifest([{ version: '0.9.3', published_at: '2026-10-19T23:09:06Z', body: geniexSdk() }])
    )
    await expect(h.service.install('geniex', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      details: 'LoadLibraryW: 126',
    })
    expect(await ls(join(GENIEX_ROOT(), '0.9.3'))).toEqual([])
    expect(h.hosts.geniex.calls).toEqual([])
  })

  it('refuses to install without a host of its own to probe with', async () => {
    const h = harness()
    h.setGeniex(
      geniexManifest([{ version: '0.9.3', published_at: '2026-10-19T23:09:06Z', body: geniexSdk() }])
    )
    await expect(h.service.install('geniex', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      message: expect.stringMatching(/no GenieX host/),
    })
    expect(await ls(join(GENIEX_ROOT(), '0.9.3'))).toEqual([])
  })

  it('activates the newest build by published_at among those whose ABI this core binds', async () => {
    const h = harness()
    const make = async (version: string, publishedAt: string, abi: number) => {
      const dir = join(GENIEX_ROOT(), version, 'win-arm64')
      await mkdir(join(dir, 'lib'), { recursive: true })
      await writeFile(join(dir, 'lib', 'geniex.dll'), 'dll')
      await writeGeniexInstallRecord(dir, {
        tag: version,
        backendId: 'win-arm64',
        sha256: null,
        installedAtMs: 1,
        publishedAt,
        abi,
        libraryVersion: version,
        devices: ['CPU'],
      })
    }
    await make('0.9.2', '2026-09-01T00:00:00Z', 1)
    await make('0.9.3', '2026-10-19T23:09:06Z', 1)
    await make('0.10.0', '2026-12-01T00:00:00Z', 2)
    const catalog = await h.service.catalog('geniex')
    expect(catalog.installed.map((build) => build.tag).sort()).toEqual(['0.10.0', '0.9.2', '0.9.3'])
    expect(catalog.active).toMatchObject({ tag: '0.9.3' })
    expect(await h.service.activeDir('geniex')).toBe(join(GENIEX_ROOT(), '0.9.3', 'win-arm64'))
  })

  it('offers nothing on a host without a Snapdragon X, saying why', async () => {
    const h = harness({
      geniexHost: { platform: null, reason: 'GenieX runs on Windows arm64 only, not darwin arm64.' },
    })
    h.setGeniex(
      geniexManifest([{ version: '0.9.3', published_at: '2026-10-19T23:09:06Z', body: geniexSdk() }])
    )
    expect(await h.service.catalog('geniex')).toMatchObject({
      host_backend_id: null,
      host_reason: 'GenieX runs on Windows arm64 only, not darwin arm64.',
    })
    expect(parseEngineBuildId('geniex')).toBe('geniex')
  })
})

// --- audio.cpp -------------------------------------------------------------------------------------

/** `audiocpp_server` answering the install probe as v0.9.3 does, built with `backends` and seeing `devices`. */
const audioServer = (backends: string, devices: string[]) => ({
  audiocpp_server: [
    'case "$1" in',
    `  --version) printf 'audio.cpp 0.9.3\\ngit: 41c1f8ff 2026-10-26\\nbuild: Release\\nbackends: ${backends}\\n' ;;`,
    `  --list-devices) printf 'available_devices=${devices.length + 1}\\n${devices.join('\\n')}\\nCPU:0 "cpu" [CPU]\\n' ;;`,
    '  *) exit 1 ;;',
    'esac',
  ].join('\n'),
})
const AUDIO_VULKAN = audioServer('cpu,vulkan', ['Vulkan:0 "Radeon" [GPU]'])
/** A Vulkan build on a machine whose driver shows it no GPU. */
const AUDIO_VULKAN_BLIND = audioServer('cpu,vulkan', [])
const AUDIO_CPU = audioServer('cpu', [])

function audioManifest(tag: string, assets: ReturnType<typeof serve>): AudiocppManifest {
  return parseAudiocppManifest({
    tag_name: tag,
    upstream_repo: 'AtomicBot-ai/audio.cpp',
    download_base: MIRROR,
    assets,
  })
}

const AUDIO_ROOT = () => data.layout.audio.backendsDir

describe.skipIf(!POSIX)('audio.cpp builds', () => {
  it('installs the host build under <data>/audio/backends, probed, recorded and activated', async () => {
    const h = harness()
    const tag = 'v0.9.3-a1b2c3d4'
    h.setAudio(
      audioManifest(
        tag,
        serve(tag, {
          'linux-vulkan-x64': { name: 'audio-vulkan.tar.gz', body: await archive('av', AUDIO_VULKAN) },
          'linux-cpu-x64': { name: 'audio-cpu.tar.gz', body: await archive('ac', AUDIO_CPU) },
        })
      )
    )
    expect(await h.service.catalog('audio-cpp')).toMatchObject({
      engine: 'audio-cpp',
      manifest: { tag, source: 'remote' },
      host_backend_id: 'linux-vulkan-x64',
      installed: [],
      active: null,
    })

    const result = await h.service.install('audio-cpp', { task_id: 'audio-backend-1' })

    const dir = join(AUDIO_ROOT(), tag, 'linux-vulkan-x64')
    expect(result).toEqual({
      installed: true,
      build: { tag, backend_id: 'linux-vulkan-x64', origin: 'downloaded' },
      retired: [],
      kept_in_use: [],
    })
    expect((await ls(dir)).sort()).toEqual(['.atomic-owned', 'audiocpp_server', 'install.json'])
    expect(JSON.parse(await readFile(join(dir, 'install.json'), 'utf8'))).toEqual({
      tag,
      backendId: 'linux-vulkan-x64',
      backend: 'vulkan',
      engine: 'audio-cpp',
      sha256: expect.stringMatching(/^[0-9a-f]{64}$/),
      installedAtMs: expect.any(Number),
    })
    expect(h.hosts['audio-cpp'].calls).toEqual([`activate ${dir} false`])
    expect(h.hosts['sd-cpp'].calls).toEqual([])
    expect(h.changed).toEqual([{ engine: 'audio-cpp', reason: 'install' }])
    expect(h.engineChanged).toEqual([{ engine: 'audio-cpp', reason: 'install' }])
    expect((await h.service.catalog('audio-cpp')).active).toMatchObject({
      tag,
      backend_id: 'linux-vulkan-x64',
    })
    expect(await h.service.activeDir('audio-cpp')).toBe(dir)
  })

  it('walks down the ladder when the GPU build sees no device, remembering it in <data>/audio only', async () => {
    const h = harness()
    const tag = 'v0.9.3'
    h.setAudio(
      audioManifest(
        tag,
        serve(tag, {
          'linux-vulkan-x64': { name: 'audio-vulkan.tar.gz', body: await archive('ab', AUDIO_VULKAN_BLIND) },
          'linux-cpu-x64': { name: 'audio-cpu.tar.gz', body: await archive('ac', AUDIO_CPU) },
        })
      )
    )

    const result = await h.service.install('audio-cpp', { task_id: 'audio-ladder' })

    expect(result).toMatchObject({
      installed: true,
      build: { backend_id: 'linux-cpu-x64' },
      failed_backend_ids: ['linux-vulkan-x64'],
    })
    expect(await ls(join(AUDIO_ROOT(), tag))).toEqual(['linux-cpu-x64'])
    expect(JSON.parse(await readFile(data.layout.audio.failedBackendsFile, 'utf8'))).toEqual([
      `${tag}/linux-vulkan-x64`,
    ])
    expect(await ls(data.layout.diffusion.root)).not.toContain('failed-backends.json')
    expect((await h.service.catalog('audio-cpp')).host_backend_id).toBe('linux-cpu-x64')
    // sd.cpp's ladder on the same tag-shaped key is untouched.
    h.setSd(
      sdManifest(
        'master-900-aaaaaaa',
        serve('master-900-aaaaaaa', {
          'linux-vulkan-x64': { name: 'sd.tar.gz', body: await archive('sv', SD_OK) },
        })
      )
    )
    expect((await h.service.catalog('sd-cpp')).host_backend_id).toBe('linux-vulkan-x64')
  })

  it('fails with the probe output when the last build is not audio.cpp, leaving nothing behind', async () => {
    const h = harness()
    const tag = 'v0.9.3'
    h.setAudio(
      audioManifest(
        tag,
        serve(tag, {
          'linux-cpu-x64': {
            name: 'audio-cpu.tar.gz',
            body: await archive('ax', { audiocpp_server: 'echo "stable-diffusion.cpp"' }),
          },
        })
      )
    )
    await expect(h.service.install('audio-cpp', { task_id: 't' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      message: 'The downloaded binary is not audio.cpp.',
      details: expect.stringContaining('stable-diffusion.cpp'),
    })
    expect(await ls(join(AUDIO_ROOT(), tag))).toEqual([])
    expect(h.hosts['audio-cpp'].calls).toEqual([])
  })

  it("installs conf's bootstrap build from upstream 0xShug0/audio.cpp: a flat .tar.gz with tools/ and model_specs/", async () => {
    const h = harness()
    const src = join(data.root, 'archive-src', 'upstream')
    await mkdir(join(src, 'tools', 'models'), { recursive: true })
    await mkdir(join(src, 'model_specs'), { recursive: true })
    await writeFile(join(src, 'audiocpp_server'), `#!/bin/sh\n${AUDIO_CPU.audiocpp_server}\n`, {
      mode: 0o755,
    })
    await writeFile(join(src, 'audiocpp_cli'), '#!/bin/sh\nexit 0\n', { mode: 0o644 })
    await writeFile(join(src, 'LICENSE'), 'MIT')
    await writeFile(join(src, 'tools', 'models', 'prepare_kokoro_gguf.py'), 'py')
    await writeFile(join(src, 'model_specs', 'kokoro_tts.json'), '{}')
    const name = 'audio-v0.9.3-bin-ubuntu-x64-cpu-portable.tar.gz'
    const out = join(data.root, 'archive-src', name)
    // Upstream packs `./`-prefixed entries.
    await tarCreate({ gzip: true, cwd: src, file: out }, ['.'])
    const body = await readFile(out)
    server.files.set(`/releases/v0.9.3/${name}`, { body })
    h.setAudio(
      parseAudiocppManifest({
        upstream_repo: '0xShug0/audio.cpp',
        tag_name: 'v0.9.3',
        assets: [{ backend: 'linux-cpu-x64', name, sha256: sha(body), size: body.length }],
      })
    )

    const result = await h.service.install('audio-cpp', { task_id: 'audio-bootstrap' })

    expect(result).toMatchObject({ installed: true, build: { tag: 'v0.9.3', backend_id: 'linux-cpu-x64' } })
    expect(archiveRequests().map((r) => r.path)).toEqual([`/releases/v0.9.3/${name}`])
    const dir = join(AUDIO_ROOT(), 'v0.9.3', 'linux-cpu-x64')
    expect((await ls(dir)).sort()).toEqual([
      '.atomic-owned',
      'LICENSE',
      'audiocpp_cli',
      'audiocpp_server',
      'install.json',
      'model_specs',
      'tools',
    ])
    // The probe made the CLI beside the server executable too.
    expect((await lstat(join(dir, 'audiocpp_cli'))).mode & 0o111).not.toBe(0)
    expect(JSON.parse(await readFile(join(dir, 'install.json'), 'utf8'))).toMatchObject({ backend: 'cpu' })
  })

  it('offers the fork build of the same version as an update, keeps the old one and removes it on request', async () => {
    const h = harness()
    const first = 'v0.9.3'
    h.setAudio(
      audioManifest(
        first,
        serve(first, { 'linux-vulkan-x64': { name: 'a.tar.gz', body: await archive('a1', AUDIO_VULKAN) } })
      )
    )
    await h.service.install('audio-cpp', { task_id: 'a1' })
    expect(await h.service.checkUpdates('audio-cpp')).toMatchObject({ update_needed: false })

    const rebuild = 'v0.9.3-a1b2c3d4'
    h.setAudio(
      audioManifest(
        rebuild,
        serve(rebuild, { 'linux-vulkan-x64': { name: 'a.tar.gz', body: await archive('a2', AUDIO_VULKAN) } })
      )
    )
    expect(await h.service.checkUpdates('audio-cpp')).toMatchObject({
      update_needed: true,
      current: { tag: first, backend_id: 'linux-vulkan-x64', origin: 'downloaded' },
      target: { tag: rebuild, backend_id: 'linux-vulkan-x64' },
    })
    expect(await h.service.install('audio-cpp', { task_id: 'a2' })).toMatchObject({ installed: true })
    expect(await ls(AUDIO_ROOT())).toEqual([first, rebuild])
    const catalog = await h.service.catalog('audio-cpp')
    expect(catalog.active).toMatchObject({ tag: rebuild })
    expect(catalog.installed.map((build) => [build.tag, build.active, build.removable])).toEqual([
      [rebuild, true, true],
      [first, false, true],
    ])

    // conf rolled back to the bare tag: neither offered nor installed.
    h.setAudio(
      audioManifest(
        first,
        serve(first, { 'linux-vulkan-x64': { name: 'a.tar.gz', body: await archive('a3', AUDIO_VULKAN) } })
      )
    )
    expect(await h.service.checkUpdates('audio-cpp')).toMatchObject({ update_needed: false })
    expect(await h.service.install('audio-cpp', { task_id: 'a3', force: true })).toMatchObject({
      installed: false,
      reason: 'active-is-newer',
    })

    await expect(
      h.service.remove('audio-cpp', rebuild, 'linux-vulkan-x64', { refuseActive: true })
    ).rejects.toMatchObject({ code: 'INVALID_REQUEST', details: 'active' })
    expect(await h.service.remove('audio-cpp', first, 'linux-vulkan-x64')).toEqual({ removed: true })
    expect(await ls(AUDIO_ROOT())).toEqual([rebuild])
    expect(h.changed.at(-1)).toEqual({ engine: 'audio-cpp', reason: 'uninstall' })
  })

  it('sizes the Windows CUDA 12 build with its cudart companion, and offers no ROCm build to an AMD card', async () => {
    const cuda = harness({
      facts: {
        osType: 'windows',
        arch: 'x86_64',
        cpuExtensions: [],
        gpus: [
          {
            name: 'GeForce',
            vendor: 'NVIDIA',
            total_memory: 8192,
            uuid: 'gpu-0',
            driver_version: '560.94',
            nvidia_info: { index: 0, compute_capability: '8.9' },
            vulkan_info: null,
          } as never,
        ],
      },
    })
    const PIN = '0'.repeat(64)
    const assets = [
      { backend: 'win-cuda12-x64', name: 'audio-cuda.zip', sha256: PIN, size: 300 },
      { backend: 'win-cudart-cu12', name: 'cudart.zip', sha256: PIN, size: 200, companion: true },
      { backend: 'win-rocm-7.14-x64', name: 'audio-rocm.zip', sha256: PIN, size: 100 },
      { backend: 'win-cpu-x64', name: 'audio-cpu.zip', sha256: PIN, size: 50 },
    ]
    cuda.setAudio(audioManifest('v0.9.3', assets))
    expect(await cuda.service.catalog('audio-cpp')).toMatchObject({
      host_backend_id: 'win-cuda12-x64',
      host_download_bytes: 500,
    })
  })

  it('says why there is nothing to install without a manifest', async () => {
    expect(await harness().service.catalog('audio-cpp')).toMatchObject({
      manifest: null,
      manifest_error: 'offline',
      host_backend_id: null,
      host_reason: 'The audio.cpp manifest is unavailable.',
    })
    await expect(harness().service.install('audio-cpp', { task_id: 't' })).rejects.toMatchObject({
      code: 'UPSTREAM_ERROR',
    })
  })

  it('clears the leftovers of an interrupted install under <data>/audio/backends at start, never a build', async () => {
    const h = harness()
    const tag = 'v0.9.3'
    h.setAudio(
      audioManifest(
        tag,
        serve(tag, { 'linux-vulkan-x64': { name: 'a.tar.gz', body: await archive('al', AUDIO_VULKAN) } })
      )
    )
    await h.service.install('audio-cpp', { task_id: 'al' })
    const build = join(AUDIO_ROOT(), tag, 'linux-vulkan-x64')
    await mkdir(`${build}.incoming-9`, { recursive: true })
    await mkdir(`${build}.incoming-9.download`, { recursive: true })
    await mkdir(join(AUDIO_ROOT(), 'v0.9.4', 'linux-cpu-x64.retired-3'), { recursive: true })
    h.changed.length = 0

    await h.service.startupCleanup()

    expect(await ls(join(AUDIO_ROOT(), tag))).toEqual(['linux-vulkan-x64'])
    expect(await ls(join(AUDIO_ROOT(), 'v0.9.4'))).toEqual([])
    expect(h.changed).toEqual([])
  })
})

describe('the audio-cpp row of ENGINE_DESCRIPTORS', () => {
  const row = ENGINE_DESCRIPTORS['audio-cpp']
  const manifest = parseAudiocppManifest({
    upstream_repo: '0xShug0/audio.cpp',
    tag_name: 'v0.9.3-a1b2c3d4',
    assets: [
      { backend: 'win-cuda12-x64', name: 'cuda.zip', sha256: 'a'.repeat(64), size: 3 },
      { backend: 'win-cudart-cu12', name: 'cudart.zip', sha256: 'b'.repeat(64), size: 2, companion: true },
      { backend: 'win-cpu-x64', name: 'cpu.zip' },
    ],
  })
  const ctx = (): EngineContext => ({
    root: data.layout.audio.backendsDir,
    failedBackendsFile: undefined,
    platform: 'linux',
    hardware: async () => LINUX_VULKAN,
    hostPlatform: { platform: null, reason: 'unused' },
  })

  it('releases the manifest tag, unordered by date, and downloads the CUDA 12 build with its cudart', () => {
    expect(row.release(manifest)).toEqual({ tag: 'v0.9.3-a1b2c3d4', published_at: null })
    expect(row.archives(manifest, 'win-cuda12-x64')).toEqual([
      {
        url: 'https://github.com/0xShug0/audio.cpp/releases/download/v0.9.3/cuda.zip',
        name: 'cuda.zip',
        sha256: 'a'.repeat(64),
        size: 3,
      },
      {
        url: 'https://github.com/0xShug0/audio.cpp/releases/download/v0.9.3/cudart.zip',
        name: 'cudart.zip',
        sha256: 'b'.repeat(64),
        size: 2,
      },
    ])
    // Unpinned: listed for the catalog, refused by the install.
    expect(row.archives(manifest, 'win-cpu-x64')).toEqual([
      { url: 'https://github.com/0xShug0/audio.cpp/releases/download/v0.9.3/cpu.zip', name: 'cpu.zip' },
    ])
    expect(row.archives(manifest, 'linux-cpu-x64')).toEqual([])
  })

  it('refuses to probe or record a build audio.cpp has no backend for', async () => {
    await expect(row.probe(data.root, ctx(), 'win-rocm-7.14-x64')).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
      message: 'audio.cpp has no build for win-rocm-7.14-x64.',
    })
    const info = {
      tag: 'v0.9.3',
      backendId: 'win-cudart-cu12',
      sha256: null,
      installedAtMs: 1,
      publishedAt: null,
      cApiVersion: null,
      abi: null,
      probe: null,
    }
    await expect(row.record(data.root, info)).rejects.toMatchObject({ code: 'ENGINE_INSTALL_FAILED' })
  })

  it('without a failed-backends file remembers nothing and skips nothing', async () => {
    await row.rememberFailedRung?.(ctx(), 'v0.9.3-a1b2c3d4', 'linux-vulkan-x64')
    const vulkan = parseAudiocppManifest({
      tag_name: 'v0.9.3-a1b2c3d4',
      assets: [
        { backend: 'linux-vulkan-x64', name: 'v.zip' },
        { backend: 'linux-cpu-x64', name: 'c.zip' },
      ],
    })
    expect(await row.hostChoice(ctx(), vulkan)).toEqual({
      ladder: ['linux-vulkan-x64', 'linux-cpu-x64'],
      backend_id: 'linux-vulkan-x64',
      reason: null,
    })
    expect(await row.hostChoice(ctx(), null)).toMatchObject({
      reason: 'The audio.cpp manifest is unavailable.',
    })
  })

  it('makes the newest install active', () => {
    const build = (tag: string, at: number): Build => ({
      tag,
      backend_id: 'linux-cpu-x64',
      origin: 'downloaded',
      dir: `/b/${tag}`,
      installed_at_ms: at,
      published_at: null,
    })
    expect(row.active([build('v0.9.4', 2), build('v0.9.3', 1)])?.tag).toBe('v0.9.4')
    expect(row.active([])).toBeUndefined()
  })
})

describe.skipIf(!POSIX)('FastFlowLM archive installation', () => {
  const platform = 'linux-x64-npu'
  async function publish(
    h: ReturnType<typeof harness>,
    rev: number,
    opts: {
      sha256?: string
      identity?: Record<string, unknown>
      delayMs?: number
      script?: string
    } = {}
  ) {
    const r = flmRelease(rev)
    const id = {
      upstream_commit: r.upstream_commit,
      atomic_revision: rev,
      local_only_protocol: 1,
      ...opts.identity,
    }
    const body = await archive(r.version, {
      flm:
        opts.script ??
        `[ "$*" = 'atomic-capabilities --json' ] || exit 9\nprintf '%s' '${JSON.stringify(id)}'`,
    })
    const a = r.assets.find((a) => a.platform === platform)!
    a.sha256 = opts.sha256 ?? sha(body)
    a.size = body.length
    server.files.set('/releases/' + r.version + '/' + a.url.split('/').at(-1), {
      body,
      delayMs: opts.delayMs ?? 0,
    })
    h.manifests.fastflowlm = {
      source: 'remote',
      fetched_at: 1,
      error: null,
      manifest: parseFastFlowLmManifest({ schema_version: 1, releases: [r] }),
    }
    return r.version
  }
  const install = (h: ReturnType<typeof harness>) => h.service.install('fastflowlm', { task_id: 'flm' })
  it('swaps to the newer verified build, keeps the old one and protects active and busy builds', async () => {
    const h = harness()
    const old = await publish(h, 2)
    await install(h)
    const oldDir = (await h.service.activeDir('fastflowlm'))!
    const tag = await publish(h, 10)
    expect(await h.service.checkUpdates('fastflowlm')).toMatchObject({ update_needed: true, target: { tag } })
    await install(h)
    expect(await h.service.catalog('fastflowlm')).toMatchObject({
      active: { tag },
      installed: expect.arrayContaining([
        {
          tag: old,
          backend_id: platform,
          active: false,
          removable: true,
          origin: 'downloaded',
          in_use: false,
          published_at: expect.any(String),
          installed_at_ms: expect.any(Number),
        },
      ]),
    })
    expect(h.changed).toEqual(Array(2).fill({ engine: 'fastflowlm', reason: 'install' }))
    await expect(h.service.remove('fastflowlm', tag, platform, { refuseActive: true })).rejects.toMatchObject(
      { code: 'INVALID_REQUEST' }
    )
    expect((await h.service.catalog('fastflowlm')).active?.removable).toBe(false)
    h.hosts.fastflowlm.used = [oldDir]
    await expect(h.service.remove('fastflowlm', old, platform)).rejects.toMatchObject({
      code: 'BACKEND_IN_USE',
    })
    h.hosts.fastflowlm.used = []
    expect(await h.service.remove('fastflowlm', old, platform)).toEqual({ removed: true })
    expect(archiveRequests().every((r) => r.path.endsWith('.tar.gz'))).toBe(true)
  })
  it.each([
    [{ sha256: '0'.repeat(64) }, 'ENGINE_INSTALL_FAILED'],
    [{ identity: { local_only_protocol: 2 } }, 'FASTFLOWLM_LOCAL_ONLY_MISMATCH'],
    [{ identity: { atomic_revision: 1 } }, 'FASTFLOWLM_LOCAL_ONLY_MISMATCH'],
    [{ identity: { upstream_commit: '0'.repeat(40) } }, 'FASTFLOWLM_LOCAL_ONLY_MISMATCH'],
    [{ script: 'echo stock-flm' }, 'FASTFLOWLM_LOCAL_ONLY_MISMATCH'],
  ] as const)('keeps the previous installation on a rejected archive %j', async (bad, code) => {
    const h = harness()
    const old = await publish(h, 1)
    await install(h)
    const next = await publish(h, 2, bad)
    await expect(install(h)).rejects.toMatchObject({ code })
    expect((await h.service.catalog('fastflowlm')).active?.tag).toBe(old)
    expect(await ls(join(data.layout.provider('fastflowlm').backendsDir, next))).toEqual([])
    expect(h.changed).toHaveLength(1)
  })
  it('cancels during download, without publishing the new revision', async () => {
    const h = harness()
    const old = await publish(h, 1)
    await install(h)
    const next = await publish(h, 2, { delayMs: 2000 })
    const pending = install(h).catch((e: unknown) => e)
    await waitFor(() => archiveRequests().some((r) => r.path.includes(next)))
    expect(h.downloader.cancel('flm')).toBe(true)
    expect(await pending).toMatchObject({ code: 'CANCELLED' })
    expect((await h.service.catalog('fastflowlm')).active?.tag).toBe(old)
  })
})

it.skipIf(!POSIX)(
  'honours cancellation after SHA verification while the FLM capability probe runs',
  async () => {
    const h = harness()
    const r = flmRelease()
    const flag = join(data.root, 'probe-started')
    const body = await archive('cancel-probe', { flm: `touch "${flag}"\nexec sleep 10` })
    const asset = r.assets[1]!
    asset.sha256 = sha(body)
    asset.size = body.length
    server.files.set('/releases/' + r.version + '/' + asset.url.split('/').at(-1), { body })
    h.manifests.fastflowlm = {
      source: 'remote',
      fetched_at: 1,
      error: null,
      manifest: parseFastFlowLmManifest({ schema_version: 1, releases: [r] }),
    }
    const pending = h.service.install('fastflowlm', { task_id: 'late-cancel' }).catch((e: unknown) => e)
    await vi.waitFor(async () => expect((await lstat(flag)).isFile()).toBe(true), { timeout: 5000 })
    expect(h.service.cancelInstall('late-cancel')).toBe(true)
    expect(await pending).toMatchObject({ code: 'CANCELLED' })
    expect(await h.service.activeDir('fastflowlm')).toBeUndefined()
    expect(h.changed).toEqual([])
  }
)

it('recovers the parked FLM build after a crash between the two renames', async () => {
  const h = harness()
  const dir = join(data.layout.provider('fastflowlm').backendsDir, 'flm-1.0.11-r1', 'linux-x64-npu')
  await mkdir(dir + '.retired-100', { recursive: true })
  await writeFile(join(dir + '.retired-100', 'old'), 'working')
  await mkdir(dir + '.incoming-100')
  await h.service.startupCleanup()
  expect(await readFile(join(dir, 'old'), 'utf8')).toBe('working')
  expect(await ls(join(dir, '..'))).toEqual(['linux-x64-npu'])
})

describe('Strata atomic bundles', () => {
  async function installed(h: ReturnType<typeof harness>) {
    const release = parseStrataManifest(strataFixture, '0.23.6').releases[0]!
    const variant = release.variants[0]!
    const dir = join(data.layout.provider('strata').backendsDir, release.release_id, variant.id)
    await mkdir(join(dir, 'control/python/bin'), { recursive: true })
    await writeFile(join(dir, variant.bundle.python), 'old Python')
    await writeFile(join(dir, 'bundle.json'), '{}')
    if (variant.bundle.source === 'upstream') throw new Error('Expected hosted Strata fixture')
    variant.bundle.bundle_manifest_sha256 = sha(Buffer.from('{}'))
    await writeStrataBuild(dir, release, variant, 1)
    h.manifests.strata = {
      manifest: { schema_version: 1, releases: [release] },
      source: 'remote',
      fetched_at: 1,
      error: null,
    }
    return { dir, release, variant }
  }
  const facts = async (): Promise<StrataHostFacts> => ({
    os: 'macos',
    arch: 'arm64',
    osVersion: '26.6.2',
    ramBytes: 128e9,
    devices: [
      { id: 'apple:0', vendor: 'apple', architecture: 'apple-gpu', memoryBytes: 128e9, unified: true },
    ],
  })
  it('uses the newest compatible Strata release for the catalog, update and download', async () => {
    const h = harness({ strataHardware: facts, strataProbe: async () => {} })
    const old = await installed(h)
    const release = structuredClone(old.release)
    release.release_id = 'strata-0.1.59-r3'
    const variant = release.variants[0]!
    const out = join(data.root, 'compatible-strata.tar.gz')
    await tarCreate({ cwd: old.dir, file: out, gzip: true }, ['control', 'bundle.json'])
    const body = await readFile(out)
    if (variant.bundle.source === 'upstream') throw new Error('Expected hosted Strata fixture')
    variant.bundle.url = MIRROR + '/strata/compatible-strata.tar.gz'
    variant.bundle.size = body.length
    variant.bundle.sha256 = sha(body)
    server.files.set('/releases/strata/compatible-strata.tar.gz', { body })
    const incompatible = structuredClone(release)
    incompatible.release_id = 'strata-0.1.59-r4'
    incompatible.variants[0]!.host.minimum_os_version = '99.0'
    const incompatibleBundle = incompatible.variants[0]!.bundle
    if (incompatibleBundle.source === 'upstream') throw new Error('Expected hosted Strata fixture')
    incompatibleBundle.url = MIRROR + '/strata/incompatible-strata.tar.gz'
    h.manifests.strata = {
      manifest: parseStrataManifest(
        {
          schema_version: 1,
          releases: [
            { ...release, release_id: 'strata-0.1.59-r5', minimum_core_version: '99.0.0' },
            old.release,
            release,
            incompatible,
          ],
        },
        '0.24.0'
      ),
      source: 'remote',
      fetched_at: 2,
      error: null,
    }

    expect(await h.service.catalog('strata')).toMatchObject({
      manifest: { tag: release.release_id },
      host_backend_id: variant.id,
      host_download_bytes: body.length,
    })
    expect(await h.service.checkUpdates('strata')).toMatchObject({
      update_needed: true,
      target: { tag: release.release_id, backend_id: variant.id, download_bytes: body.length },
    })
    expect(await h.service.install('strata', { task_id: 'compatible-release' })).toMatchObject({
      installed: true,
      build: { tag: release.release_id, backend_id: variant.id },
    })
    expect((await h.service.catalog('strata')).active?.tag).toBe(release.release_id)
    expect(await h.service.checkUpdates('strata')).toMatchObject({ update_needed: false })
  })
  it('keeps an installed immutable release when its metadata changes despite the same archive hash', async () => {
    const h = harness({ strataHardware: facts })
    const t = await installed(h)
    t.release.components[0]!.version = '0.1.60'
    await expect(h.service.install('strata', { task_id: 'changed' })).rejects.toThrow(/immutable/)
    expect(server.requests).toEqual([])
  })
  it('restores a retired Strata build after a crash between the two renames', async () => {
    const h = harness({ strataHardware: facts })
    const t = await installed(h)
    const { rename } = await import('node:fs/promises')
    await rename(t.dir, t.dir + '.retired-1000')
    await h.service.startupCleanup()
    expect(await h.service.activeDir('strata')).toBe(t.dir)
  })
  it('reports one provider, refuses removal in use, and emits only after removal', async () => {
    const h = harness({ strataHardware: facts })
    const t = await installed(h)
    expect((await h.service.catalog('strata')).active).toMatchObject({
      tag: t.release.release_id,
      backend_id: t.variant.id,
    })
    h.hosts.strata.used = [t.dir]
    await expect(h.service.remove('strata', t.release.release_id, t.variant.id)).rejects.toMatchObject({
      code: 'BACKEND_IN_USE',
    })
    expect(h.changed).toEqual([])
    h.hosts.strata.used = []
    expect(await h.service.remove('strata', t.release.release_id, t.variant.id)).toEqual({ removed: true })
    expect(h.changed).toEqual([{ engine: 'strata', reason: 'uninstall' }])
  })
  it('rolls back publication if the host cannot confirm stop, retaining the previous active bundle', async () => {
    const h = harness({ strataHardware: facts, strataProbe: async () => {} })
    const old = await installed(h)
    const release = structuredClone(old.release)
    release.release_id = 'strata-0.1.59-r3'
    const variant = release.variants[0]!
    const out = join(data.root, 'new-strata.tar.gz')
    await tarCreate({ cwd: old.dir, file: out, gzip: true }, ['control', 'bundle.json'])
    const body = await readFile(out)
    if (variant.bundle.source === 'upstream') throw new Error('Expected hosted Strata fixture')
    variant.bundle.url = MIRROR + '/strata/new-strata.tar.gz'
    variant.bundle.size = body.length
    variant.bundle.sha256 = sha(body)
    server.files.set('/releases/strata/new-strata.tar.gz', { body })
    h.manifests.strata = {
      manifest: { schema_version: 1, releases: [release] },
      source: 'remote',
      fetched_at: 2,
      error: null,
    }
    h.hosts.strata.activate = async () => {
      throw new AtomicCoreError('GPU_BUSY', 'Previous process tree still alive')
    }
    await expect(h.service.install('strata', { task_id: 'blocked-stop' })).rejects.toMatchObject({
      code: 'GPU_BUSY',
    })
    expect(await h.service.activeDir('strata')).toBe(old.dir)
    expect(await readFile(join(old.dir, old.variant.bundle.python), 'utf8')).toBe('old Python')
    expect(h.changed).toEqual([])
  })
})

it('reserves Strata task IDs across engines until the installation finishes', async () => {
  let release!: () => void
  const pending = new Promise<void>((resolve) => {
    release = resolve
  })
  const h = harness({
    strataHardware: async () => {
      await pending
      return { os: 'unknown', arch: 'unknown', ramBytes: 0, devices: [] }
    },
  })
  h.manifests.strata = {
    manifest: parseStrataManifest(strataFixture, '0.23.6'),
    source: 'remote',
    fetched_at: 1,
    error: null,
  }
  const first = h.service.install('strata', { task_id: 'shared-task' })
  const rejected = expect(first).rejects.toMatchObject({ code: 'UNSUPPORTED_BACKEND' })
  try {
    await expect(h.service.install('fastflowlm', { task_id: 'shared-task' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_IN_PROGRESS',
    })
  } finally {
    release()
    await rejected
  }
})

const iq2xs = r2ModelId.replace('IQ2_XXS', 'IQ2_XS')
const iq2xsV2 = r2Uncensored.model_id.replace('IQ2_XXS', 'v2-IQ2_XS')
it.each([
  { source: 'release', os: 'linux', eligible: true, id: r2ModelId, expanded: false },
  { source: 'extra_quants', os: 'linux', eligible: true, id: r2ModelId, expanded: false },
  { source: 'Uncensored', os: 'windows', eligible: true, id: r2Uncensored.model_id, expanded: false },
  { source: 'release', os: 'windows', eligible: true, id: r2ModelId, expanded: true },
  { source: 'missing DSpark', os: 'linux', eligible: true, id: iq2xs, expanded: true },
  { source: 'older catalog', os: 'linux', eligible: false, id: iq2xs, expanded: false },
  { source: 'expanded catalog', os: 'linux', eligible: true, id: iq2xs, expanded: true },
  { source: 'Uncensored v2', os: 'windows', eligible: true, id: iq2xsV2, expanded: true },
  {
    source: 'Uncensored pre-v2',
    os: 'windows',
    eligible: false,
    id: iq2xsV2.replace('-v2-', '-'),
    expanded: true,
  },
  { source: 'without Maya', os: 'linux', eligible: false, id: r2ModelId, expanded: true },
])(
  'DeepSeek R2 activeBuild scopes the cached profile to eligible Maya quants on $os ($source)',
  async ({ source, os, eligible, id, expanded }) => {
    const h = harness()
    const base = atomicFixture.releases[0]!
    const metal = base.variants[0]!
    const pin = metal.quants[0]!.weights[0]!
    const r2: NonNullable<AtomicManifest['deepseek_r2']> = {
      uncensored: r2Uncensored,
      ...(expanded ? { additional_weights: r2AdditionalWeights } : {}),
      worker: 'DS41_POLY 1 B40 VERIFY_SWAP' as const,
      micro_revision: '931c0558b3d0e441276e4f3b8ae09a1ed9370cf8',
      model_id: r2ModelId,
      micro: { ...pin, name: 'micro.bin' },
      draft_revision: 'f'.repeat(40),
    }
    const quant = {
      ...metal.quants[0]!,
      model_repo: id.includes('-Uncensored-')
        ? r2Uncensored.model_repo
        : r2ModelId.replace('IQ2_XXS', 'GGUF'),
      model_id: id,
      mtp: false,
      weights: Array.from({ length: 7 }, () => pin),
      ...(source === 'without Maya'
        ? {}
        : {
            runtime: 'maya-ds4',
            dspark:
              source === 'missing DSpark' ? [] : [{ ...pin, name: 'DeepSeek-V4.1-Flash-1214-DSpark.gguf' }],
          }),
    }
    const extra = source === 'extra_quants'
    const variant = {
      ...metal,
      target: os + '-x86_64-cuda13',
      minimum_driver: '580.65',
      gpu_architectures: ['sm_120'],
      maya_executable: os === 'linux' ? 'maya-ds4' : 'maya-ds4.exe',
      quants: extra ? metal.quants : [...metal.quants, quant],
    }
    const release = { ...base, adapter_version: 3, variants: [variant] }
    const dir = join(data.layout.provider('atomic-engine').backendsDir, release.tag, variant.target)
    await mkdir(dir, { recursive: true })
    const install = JSON.stringify({ release, installed_at: 1 })
    await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n')
    await writeFile(join(dir, 'install.json'), install)
    const catalog = {
      schema_version: 1,
      releases: [release],
      ...(extra ? { extra_quants: [{ tag: release.tag, targets: [variant.target], quants: [quant] }] } : {}),
    }
    const cache = h.manifests['atomic-engine']
    cache.manifest = { ...parseAtomicManifest(catalog), deepseek_r2: r2 }
    const active = () => h.service.activeBuild('atomic-engine')
    const build = await active()
    expect(build?.atomicRelease).toEqual(release)
    expect(build?.atomicVariant).toEqual({
      ...variant,
      quants: [...metal.quants, quant],
      ...(eligible ? { deepseek_r2: r2 } : {}),
    })
    if (eligible) {
      cache.manifest = {
        ...parseAtomicManifest({ ...catalog, releases: [{ ...release, minimum_core_version: '0.25.0' }] }),
        deepseek_r2: r2,
      }
      expect((await active())?.atomicVariant).toEqual(variant)
      cache.manifest = parseAtomicManifest(catalog)
      expect((await active())?.atomicVariant).toEqual({ ...variant, quants: [...metal.quants, quant] })
      expect(await readFile(join(dir, 'install.json'), 'utf8')).toBe(install)
    }
  }
)

it.each(['linux', 'windows'])(
  'applies cached extra quants only to the exact installed %s CUDA release',
  async (os) => {
    const h = harness({
      strataHardware: async () => ({
        os,
        arch: 'x64',
        glibcVersion: '2.35',
        ramBytes: 64e9,
        devices: [
          {
            id: 'cuda:0',
            vendor: 'nvidia',
            ordinal: 0,
            architecture: 'sm_89',
            driverVersion: '580.65',
            memoryBytes: 24e9,
            unified: false,
          },
        ],
      }),
    })
    const base = atomicFixture.releases[0]!
    const metal = base.variants[0]!
    const cuda = (platform: string) => ({
      ...metal,
      target: platform + '-x86_64-cuda13',
      minimum_driver: '580.65',
      gpu_architectures: ['sm_89'],
      maya_executable: platform === 'linux' ? 'maya-ds4' : 'maya-ds4.exe',
    })
    const release = { ...base, adapter_version: 3, variants: [metal, cuda('linux'), cuda('windows')] }
    const dir = join(data.layout.provider('atomic-engine').backendsDir, release.tag, cuda(os).target)
    await mkdir(dir, { recursive: true })
    await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n')
    const install = JSON.stringify({ release, installed_at: 1 })
    await writeFile(join(dir, 'install.json'), install)
    const quant = { ...metal.quants[0]!, model_id: 'Lab/Flash', runtime: 'maya-ds4', mtp: false }
    const group = { tag: release.tag, targets: [cuda(os).target], quants: [quant] }
    const cached = h.manifests['atomic-engine']
    const active = async () => (await h.service.activeBuild('atomic-engine'))?.atomicVariant?.quants
    expect(await active()).toEqual(metal.quants)
    const weights = [{ size: 12, sha256: 'd'.repeat(64) }]
    const layout = {
      tag: release.tag,
      targets: [cuda(os).target],
      model_id: metal.quants[0]!.model_id,
      weights,
    }
    cached.manifest = parseAtomicManifest({
      schema_version: 1,
      releases: [release],
      extra_weight_layouts: [layout],
    })
    const extended = { ...metal.quants[0]!, alternativeWeights: [weights] }
    expect(await active()).toEqual([extended])
    const refresh = (targets: string[], record = release) => {
      cached.manifest = parseAtomicManifest({
        schema_version: 1,
        releases: [record],
        extra_quants: [{ ...group, targets }],
        extra_weight_layouts: [{ ...layout, targets }],
      })
    }
    refresh([cuda(os === 'windows' ? 'linux' : 'windows').target])
    expect(await active()).toEqual(metal.quants)
    refresh(group.targets)
    expect(await active()).toEqual([extended, quant])
    expect((await h.service.checkUpdates('atomic-engine')).update_needed).toBe(false)
    expect(await readFile(join(dir, 'install.json'), 'utf8')).toBe(install)
    refresh(group.targets, { ...release, minimum_core_version: '0.25.0' })
    expect(await active()).toEqual(metal.quants)
    cached.manifest = parseAtomicManifest({ schema_version: 1, releases: [release] })
    expect(await active()).toEqual(metal.quants)
  }
)

it('installs the Atomic Engine executable, preserves the active build on a bad update and then activates a qualified rebuild', async () => {
  const h = harness({
    strataHardware: async () => ({
      os: 'macos',
      arch: 'arm64',
      osVersion: '15.1',
      ramBytes: 64e9,
      devices: [
        { id: 'apple:0', vendor: 'apple', architecture: 'apple-gpu', memoryBytes: 64e9, unified: true },
      ],
    }),
    atomicProbe: async (dir) => {
      expect(await readFile(join(dir, 'strata-poly'), 'utf8')).toContain('native')
    },
  })
  const native = Buffer.from('native')
  function publish(tag: string, bad = false) {
    const manifest = parseAtomicManifest(structuredClone(atomicFixture))
    const release = manifest.releases[0]!,
      variant = release.variants[0]!
    release.tag = tag
    variant.executable = 'strata-poly'
    variant.engine = { name: variant.executable, size: native.length, sha256: sha(native) }
    serve(tag, { native: { name: variant.engine.name, body: bad ? Buffer.from('broken') : native } })
    h.manifests['atomic-engine'] = { manifest, source: 'remote', fetched_at: 1, error: null }
  }
  const first = 'atomic-v0.1.0-r1',
    next = 'atomic-v0.1.0-r2'
  publish(first)
  expect(await h.service.install('atomic-engine', { task_id: 'first' })).toMatchObject({ installed: true })
  publish(next, true)
  expect(await h.service.checkUpdates('atomic-engine')).toMatchObject({
    update_needed: true,
    target: { tag: next },
  })
  await expect(h.service.install('atomic-engine', { task_id: 'bad-update' })).rejects.toThrow()
  expect((await h.service.activeBuild('atomic-engine'))?.tag).toBe(first)
  publish(next)
  expect(await h.service.install('atomic-engine', { task_id: 'retry-update' })).toMatchObject({
    installed: true,
  })
  expect((await h.service.activeBuild('atomic-engine'))?.tag).toBe(next)
})
