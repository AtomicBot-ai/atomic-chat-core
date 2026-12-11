import { execFile } from 'node:child_process'
import { access, lstat, mkdtemp, mkdir, readdir, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { constants } from 'node:fs'
import { join, relative, sep } from 'node:path'
import { promisify } from 'node:util'
import { AtomicCoreError } from '../contracts/index.js'
import { sha256File } from '../downloads/index.js'
import { CORE_VERSION } from '../version.js'
import type { Build, BuildRelease, EngineDescriptor } from './engines.js'
import { compareBuilds } from './order.js'
import { parseSplashManifest, selectSplashRelease, splashBuildKey } from './splash-manifest.js'
import type { SplashManifest, SplashRelease } from './splash-manifest.js'

const backend = 'macos-arm64'
const run = promisify(execFile)

const releaseInfo = (release: SplashRelease): BuildRelease => ({
  tag: release.release_id,
  published_at: null,
  min_core_version: release.minimum_core_version,
  splashRelease: release,
})

async function bundledFile(root: string, name: string, allowLink = false) {
  const path = join(root, name)
  const resolved = await realpath(path)
  const rel = relative(root, resolved)
  if (rel === '..' || rel.startsWith('..' + sep) || (!allowLink && resolved !== path))
    throw new Error(`Invalid bundled Splash file ${name}.`)
  if (!(await lstat(resolved)).isFile()) throw new Error(`Invalid bundled Splash file ${name}.`)
  return path
}

async function verifyBundle(dir: string, release: SplashRelease, verifyNotices: boolean) {
  const root = join(await realpath(dir), release.bundle.root)
  if (!(await lstat(root)).isDirectory()) throw new Error('Missing Splash archive root.')
  const paths = release.entrypoints
  const metadata = JSON.parse(await readFile(await bundledFile(root, paths.release_metadata), 'utf8')) as {
    version?: string
  }
  if (metadata.version !== release.engine_version)
    throw new Error('Splash release version differs from the manifest.')
  const python = await bundledFile(root, paths.python, true)
  const engine = await bundledFile(root, paths.engine)
  await Promise.all([access(python, constants.X_OK), access(engine, constants.X_OK)])
  if (verifyNotices) {
    for (const notice of Object.values(release.notices)) {
      if ((await sha256File(await bundledFile(root, notice.path))) !== notice.sha256)
        throw new Error(`Splash notice digest differs for ${notice.path}.`)
    }
  }
  return { root, python }
}

const importProbe = `
import importlib, sys
from pathlib import Path
root = Path(sys.argv[1])
server = importlib.import_module(sys.argv[2])
prepare = importlib.import_module(sys.argv[3])
if (not Path(sys.executable).resolve().is_relative_to(root)
    or not Path(server.__file__).resolve().is_relative_to(root)
    or not Path(prepare.__file__).resolve().is_relative_to(root)
    or not callable(getattr(prepare, sys.argv[4], None))):
    raise RuntimeError("Splash bundle imports did not resolve inside the selected build")
`

async function probePython(root: string, python: string, release: SplashRelease, signal?: AbortSignal) {
  // The cwd and all writeable Python/HF state are private to the probe and discarded.
  const cwd = await mkdtemp(join(root, '..', '.probe-'))
  try {
    const home = join(cwd, 'home')
    const temp = join(cwd, 'tmp')
    await Promise.all([mkdir(home), mkdir(temp)])
    await run(
      python,
      [
        '-B',
        '-s',
        '-P',
        '-c',
        importProbe,
        root,
        release.entrypoints.server_module,
        release.entrypoints.prepare_module,
        release.entrypoints.prepare_function,
      ],
      {
        cwd,
        env: {
          HOME: home,
          TMPDIR: temp,
          PATH: '/nonexistent',
          PYTHONPATH: root,
          PYTHONNOUSERSITE: '1',
          HF_HOME: join(home, 'huggingface'),
          HF_HUB_OFFLINE: '1',
          SPLASH_DATA_DIR: join(home, 'splash'),
        },
        signal,
        timeout: 30_000,
        maxBuffer: 128 * 1024,
      }
    )
  } finally {
    await rm(cwd, { force: true, recursive: true })
  }
}

export const splashDescriptor: EngineDescriptor<SplashManifest> = {
  release: (manifest) => (manifest.releases[0] ? releaseInfo(manifest.releases[0]) : null),
  async hostChoice(ctx, manifest) {
    const hardware = await ctx.splashHardware?.()
    const choice = hardware && selectSplashRelease(manifest, hardware)
    if (!choice?.release)
      return { backend_id: null, ladder: [], reason: choice?.reason ?? 'Splash hardware is unavailable.' }
    return { backend_id: backend, ladder: [backend], reason: null, release: releaseInfo(choice.release) }
  },
  archives(manifest, backendId, selected) {
    const release = selected?.splashRelease ?? manifest.releases[0]
    if (backendId !== backend || !release) return []
    const { bundle } = release
    return [
      {
        url: bundle.url,
        name: `${release.release_id}.tar.gz`,
        size: bundle.size,
        sha256: bundle.sha256,
        unpackedBytes: bundle.unpacked_bytes,
        archiveRoot: bundle.root,
      },
    ]
  },
  async probe(dir, ctx, _backendId, info, signal) {
    if (!info?.splashRelease)
      throw new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Missing Splash bundle identity.')
    const { root, python } = await verifyBundle(dir, info.splashRelease, true)
    if (ctx.hostProbe) return ctx.hostProbe(root)
    await probePython(root, python, info.splashRelease, signal)
  },
  async record(dir, info) {
    await writeFile(join(dir, '.atomic-owned'), 'atomic-chat\n', { flag: 'wx', mode: 0o600 })
    await writeFile(
      join(dir, 'install.json'),
      JSON.stringify({
        release: info.splashRelease,
        installed_at_ms: info.installedAtMs,
      }),
      { flag: 'wx', mode: 0o600 }
    )
  },
  async builds(ctx) {
    const root = await realpath(ctx.root).catch(() => null)
    if (
      !root ||
      root !== join(await realpath(join(ctx.root, '../..')), relative(join(ctx.root, '../..'), ctx.root))
    )
      return []
    const hardware = await ctx.splashHardware?.()
    const result: Build[] = []
    for (const entry of await readdir(root, { withFileTypes: true }).catch(() => [])) {
      if (!entry.isDirectory() || !splashBuildKey(entry.name)) continue
      const dir = join(root, entry.name, backend)
      try {
        if (!(await lstat(dir)).isDirectory()) continue
        if ((await readFile(await bundledFile(dir, '.atomic-owned'), 'utf8')) !== 'atomic-chat\n') continue
        const record = JSON.parse(await readFile(await bundledFile(dir, 'install.json'), 'utf8')) as {
          release: unknown
          installed_at_ms: number
        }
        const manifest = parseSplashManifest({ schema_version: 1, releases: [record.release] }, CORE_VERSION)
        const release = manifest.releases[0]
        if (!release || release.release_id !== entry.name || !Number.isSafeInteger(record.installed_at_ms))
          continue
        await verifyBundle(dir, release, false)
        result.push({
          tag: entry.name,
          backend_id: backend,
          origin: 'downloaded',
          dir,
          installed_at_ms: record.installed_at_ms,
          published_at: null,
          min_core_version: release.minimum_core_version,
          immutable_sha256: release.bundle.sha256,
          splashRelease: release,
          splashHostCompatible: !!hardware && selectSplashRelease(manifest, hardware).release !== null,
        })
      } catch {
        // A missing file, redirected tree, or invalid marker is not a usable installed bundle.
      }
    }
    return result.sort((a, b) => compareBuilds('splash', b, a))
  },
  active: (builds) => builds.find((build) => build.splashHostCompatible),
}
