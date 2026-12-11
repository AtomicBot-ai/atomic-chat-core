import { execFile } from 'node:child_process'
import { basename, join } from 'node:path'
import { promisify } from 'node:util'
import { AtomicCoreError } from '../contracts/index.js'
import { selectStrataDevice } from '../runtime/strata/index.js'
import { CORE_VERSION } from '../version.js'
import type { BuildRelease, EngineDescriptor } from './engines.js'
import type { StrataManifest, StrataRelease } from './strata-manifest.js'
import { readStrataBuilds, verifyStrataBundle, writeStrataBuild } from './strata-install.js'
import { assembleStrataUpstream, strataUpstreamArchives } from './strata-upstream.js'
import { compareBuilds } from './order.js'
const run = promisify(execFile)

const buildRelease = (release: StrataRelease): BuildRelease => ({
  tag: release.release_id,
  published_at: null,
  min_core_version: release.minimum_core_version,
  strataRelease: release,
})

export const strataDescriptor: EngineDescriptor<StrataManifest> = {
  release(manifest) {
    const latest = manifest.releases[0]
    return latest ? buildRelease(latest) : null
  },
  async hostChoice(ctx, manifest) {
    const unavailable = (reason: string) => ({ backend_id: null, ladder: [], reason })
    if (!manifest?.releases.length)
      return unavailable('No compatible Strata bundle is available for this core.')
    if (!ctx.strataHardware) return unavailable('Strata hardware requirements have not been checked.')
    const facts = await ctx.strataHardware()
    let reason: string | undefined
    for (const release of manifest.releases) {
      if (!release.variants.some(({ host }) => host.os === facts.os && host.arch === facts.arch)) continue
      const selection = selectStrataDevice(release, facts)
      if (selection.variant) {
        const id = selection.variant.id
        return { backend_id: id, ladder: [id], reason: null, release: buildRelease(release) }
      }
      reason ??= selection.reason
    }
    return unavailable(reason ?? 'No Strata bundle supports this operating system and CPU architecture.')
  },
  archives(manifest, backendId, release) {
    const strataRelease = release?.strataRelease ?? manifest.releases[0]
    const variant = strataRelease?.variants.find((v) => v.id === backendId)
    if (!strataRelease || !variant) return []
    const b = variant.bundle
    return b.source === 'upstream'
      ? strataUpstreamArchives(strataRelease, variant)
      : [
          {
            url: b.url,
            name: basename(new URL(b.url).pathname),
            size: b.size,
            unpackedBytes: b.unpacked_bytes,
            sha256: b.sha256,
          },
        ]
  },
  unpack(backendId, info, ctx, signal) {
    const release = info.strataRelease
    const variant = release?.variants.find((v) => v.id === backendId)
    if (release && variant?.bundle.source === 'upstream')
      return (staging, downloads) =>
        assembleStrataUpstream(staging, downloads, release, variant, ctx.platform, signal)
  },
  async probe(dir, ctx, backendId, info, signal) {
    const release = info?.strataRelease,
      variant = release?.variants.find((v) => v.id === backendId)
    if (!release || !variant)
      throw new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Missing Strata bundle identity.')
    await verifyStrataBundle(dir, release, variant)
    if (ctx.hostProbe) return ctx.hostProbe(dir)
    const systemRoot = ctx.env?.SystemRoot ?? ctx.env?.SYSTEMROOT ?? 'C:\\Windows'
    const env =
      ctx.platform === 'win32'
        ? { SystemRoot: systemRoot, PATH: join(systemRoot, 'System32') }
        : { PATH: '/usr/bin:/bin' }
    for (const id of variant.components) {
      const c = release.components.find((component) => component.id === id)!
      const componentRoot = join(dir, variant.bundle.component_roots[c.kind]!)
      if (c.kind === 'control' || c.kind === 'control-deepseek') {
        const python = join(
          componentRoot,
          c.kind === 'control' ? variant.bundle.python.slice('control/'.length) : c.executable_paths[0]!
        )
        // Isolated Python ignores user site packages and inherited Python variables.
        const imports = [
          ...new Set([
            'jinja2',
            'yaml',
            'regex',
            'psutil',
            'requests',
            'numpy',
            'PIL',
            'gguf',
            ...c.python_modules!,
          ]),
        ]
        if (imports.some((m) => !/^[A-Za-z_][A-Za-z0-9_]*$/.test(m)))
          throw new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Invalid Strata Python module name.')
        const script =
          'import importlib,json,sys; sys.path.insert(0,sys.argv[2]); [importlib.import_module(m) for m in json.loads(sys.argv[1])]; print(sys.version.split()[0])'
        const result = await run(
          python,
          [
            '-I',
            '-B',
            '-c',
            script,
            JSON.stringify(imports),
            join(componentRoot, 'third_party/llama.cpp/gguf-py'),
          ],
          { env, cwd: dir, signal, timeout: 30000, maxBuffer: 128 * 1024, windowsHide: true }
        )
        if (result.stdout.trim() !== c.python_version)
          throw new AtomicCoreError(
            'ENGINE_INSTALL_FAILED',
            'Packaged Python version differs from Strata manifest.'
          )
        const probe = await run(
          python,
          [
            '-I',
            '-B',
            '-c',
            'import sys; sys.path.insert(0,sys.argv[1]); from strata_control.atomic_owner import OWNER_CONTRACT; assert OWNER_CONTRACT == 3, "Atomic external-owner contract unavailable"; import strata_cli; print(strata_cli.version())',
            componentRoot,
          ],
          { env, cwd: dir, signal, timeout: 30000, maxBuffer: 128 * 1024, windowsHide: true }
        )
        if (probe.stdout.trim() !== c.version)
          throw new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Control version differs from Strata manifest.')
      } else {
        const binary = join(componentRoot, c.executable_paths[0]!)
        const probe = await run(binary, ['--version'], {
          env,
          cwd: dir,
          signal,
          timeout: 30000,
          maxBuffer: 128 * 1024,
          windowsHide: true,
        })
        if (!(probe.stdout + probe.stderr).includes(c.version))
          throw new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Compute version differs from Strata manifest.')
      }
    }
  },
  async record(dir, info) {
    const release = info.strataRelease,
      variant = release?.variants.find((v) => v.id === info.backendId)
    if (!release || !variant)
      throw new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Missing Strata install identity.')
    await writeStrataBuild(dir, release, variant, info.installedAtMs)
  },
  builds: (ctx) => readStrataBuilds(ctx.root, CORE_VERSION),
  active: (builds) => [...builds].sort((a, b) => compareBuilds('strata', b, a))[0],
}
