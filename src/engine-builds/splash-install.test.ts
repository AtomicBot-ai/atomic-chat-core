import { createHash } from 'node:crypto'
import { mkdir, readFile, realpath, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { c as tarCreate } from 'tar'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import fixture from '../../test/fixtures/splash/manifest.json' with { type: 'json' }
import { makeTmpDataFolder, type TmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import { dataLayout } from '../config/index.js'
import { ENGINE_BUILD_IDS } from '../contracts/index.js'
import { Downloader } from '../downloads/index.js'
import { type ManifestOf } from './manifest.js'
import { EngineBuildsService, IDLE_ENGINE_HOST, type EngineBuildsDeps } from './service.js'
import { parseSplashManifest, type SplashRelease } from './splash-manifest.js'

const backend = 'macos-arm64'
const sha256 = (bytes: Buffer | string) => createHash('sha256').update(bytes).digest('hex')

let data: TmpDataFolder
beforeEach(async () => {
  data = await makeTmpDataFolder('atomic-splash-install-')
})
afterEach(() => data.cleanup())

async function pack(revision = 1, shape: 'valid' | 'escaping' | 'truncated' = 'valid') {
  const release = parseSplashManifest(fixture, '0.25.0').releases[0]!
  release.release_id = `splash-1.8.0-r${revision}`
  const base = join(data.root, 'source-' + revision)
  const root = join(base, release.bundle.root)
  const payload = {
    'release.json': '{"version":"1.8.0"}',
    'engine/splash': 'engine executable',
    'python/bin/python3.13': 'embedded interpreter',
    'server/server.py': 'server module',
    'install/local.py': 'prepare module',
  } as Record<string, string>
  for (const notice of Object.values(release.notices)) {
    payload[notice.path] = notice.license
    notice.sha256 = sha256(notice.license)
  }
  for (const [file, body] of Object.entries(payload)) {
    await mkdir(join(root, file, '..'), { recursive: true })
    await writeFile(join(root, file), body, { mode: 0o755 })
  }
  await symlink(
    shape === 'escaping' ? '../../../outside' : 'python3.13',
    join(root, release.entrypoints.python)
  )
  const path = join(base, 'archive.tar.gz')
  await tarCreate({ gzip: true, cwd: base, file: path }, [release.bundle.root])
  const archive = await readFile(path)
  release.bundle.size = archive.length
  release.bundle.sha256 = sha256(archive)
  release.bundle.unpacked_bytes =
    Object.values(payload).reduce((sum, content) => sum + Buffer.byteLength(content), 0) +
    (shape === 'truncated' ? 1 : 0)
  return { release, archive }
}

function service(initial: { release: SplashRelease; archive: Buffer }) {
  let supplied = initial
  let inUse: string[] = []
  const emit = vi.fn<EngineBuildsDeps['emit']>()
  const probe = vi.fn().mockResolvedValue(undefined)
  const root = dataLayout(data.root).provider('splash').backendsDir
  const fetchBundle = vi.fn<typeof fetch>(async () => new Response(Uint8Array.from(supplied.archive)))
  const downloader = new Downloader({
    fetch: fetchBundle,
    emit: () => {},
    dataFolder: data.root,
    platform: 'darwin',
  })
  const deps: EngineBuildsDeps = {
    dataFolder: data.root,
    platform: 'darwin',
    splashHardware: async () => ({
      os_type: 'macos',
      os_name: 'macOS 26.4',
      cpu: { arch: 'arm64', name: 'Apple M3' },
    }),
    hardware: async () => ({ osType: 'macos', arch: 'arm64', cpuExtensions: [], gpus: [] }),
    roots: Object.fromEntries(
      ENGINE_BUILD_IDS.map((id) => [id, id === 'splash' ? root : join(data.root, id, 'backends')])
    ) as EngineBuildsDeps['roots'],
    hosts: Object.fromEntries(
      ENGINE_BUILD_IDS.map((id) => [
        id,
        id === 'splash' ? { ...IDLE_ENGINE_HOST, inUse: async () => inUse } : IDLE_ENGINE_HOST,
      ])
    ) as EngineBuildsDeps['hosts'],
    manifests: {
      splash: {
        read: async () => ({
          manifest: { schema_version: 1, releases: [supplied.release] } satisfies ManifestOf['splash'],
          source: 'remote',
          fetched_at: 1,
          error: null,
        }),
      },
    } as EngineBuildsDeps['manifests'],
    failedBackendsFiles: {},
    availableSpace: async () => 1e9,
    hostProbes: { splash: probe },
    downloader,
    emit,
  }
  return {
    builds: new EngineBuildsService(deps),
    root,
    probe,
    emit,
    setUse: (dir: string) => {
      inUse = [dir]
    },
    setSource: (next: typeof initial) => {
      supplied = next
    },
  }
}

it.skipIf(process.platform === 'win32')(
  'activates the verified bundle and refuses to replace or remove a build in use',
  async () => {
    const { release, archive } = await pack()
    const { builds, root, probe, emit, setUse } = service({ release, archive })
    const active = join(root, release.release_id, backend)
    const install = await builds.install('splash', { task_id: 'install' })
    expect(install.build).toEqual({ tag: release.release_id, backend_id: backend, origin: 'downloaded' })
    expect(await builds.activeBuild('splash')).toMatchObject({ dir: await realpath(active) })
    expect(probe).toHaveBeenCalledWith(expect.stringContaining(release.bundle.root))
    expect(emit).toHaveBeenCalledWith('engine-build:changed', { engine: 'splash', reason: 'install' })
    expect(await readFile(join(active, release.bundle.root, release.entrypoints.python), 'utf8')).toBe(
      'embedded interpreter'
    )
    setUse(active)
    await expect(builds.install('splash', { task_id: 'replace', force: true })).rejects.toMatchObject({
      code: 'BACKEND_IN_USE',
    })
    await expect(builds.remove('splash', release.release_id, backend)).rejects.toMatchObject({
      code: 'BACKEND_IN_USE',
    })
  }
)

it.skipIf(process.platform === 'win32')(
  'keeps the active build when an update fails integrity or is cancelled before activation',
  async () => {
    const initial = await pack()
    const { builds, setSource, probe } = service(initial)
    await builds.install('splash', { task_id: 'install' })
    for (const shape of ['escaping', 'truncated'] as const) {
      setSource(await pack(shape === 'escaping' ? 2 : 3, shape))
      await expect(builds.install('splash', { task_id: shape })).rejects.toMatchObject({
        code: 'ENGINE_INSTALL_FAILED',
      })
    }
    setSource({
      ...initial,
      release: {
        ...initial.release,
        release_id: 'splash-1.8.0-r4',
        bundle: { ...initial.release.bundle, sha256: '0'.repeat(64) },
      },
    })
    await expect(builds.install('splash', { task_id: 'bad-sha' })).rejects.toMatchObject({
      code: 'ENGINE_INSTALL_FAILED',
    })
    setSource(await pack(5))
    probe.mockImplementationOnce(async () => {
      builds.cancelInstall('cancel')
    })
    await expect(builds.install('splash', { task_id: 'cancel' })).rejects.toMatchObject({ code: 'CANCELLED' })
    expect((await builds.activeBuild('splash'))?.tag).toBe(initial.release.release_id)
  }
)
