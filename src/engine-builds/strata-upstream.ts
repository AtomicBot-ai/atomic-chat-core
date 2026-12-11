import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { cp, lstat, mkdir, readdir, readlink, realpath, unlink, writeFile } from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'
import { promisify } from 'node:util'
import { AtomicCoreError } from '../contracts/index.js'
import { extractArchive } from '../downloads/index.js'
import type { EngineContext } from './engines.js'
import type { BuildArchive } from './install.js'
import type { StrataRelease, StrataVariant } from './strata-manifest.js'
import { strataOwnerPatch, strataOwnerRuntime } from './strata-upstream-overlay.js'
import sources from './strata-upstream-sources.json' with { type: 'json' }

const run = promisify(execFile)
const entitlement = `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>com.apple.security.cs.disable-library-validation</key><true/>
</dict></plist>
`

/** Keep the component order so the installed record identifies the same immutable first input. */
export function strataUpstreamArchives(release: StrataRelease, variant: StrataVariant): BuildArchive[] {
  const components = variant.components.map((id) => release.components.find((c) => c.id === id)!)
  const assets = components.map((c) => ({
    url: c.url,
    name: basename(new URL(c.url).pathname),
    size: c.size,
    sha256: c.sha256,
    unpackedBytes: c.unpacked_bytes,
  }))
  return [...assets, sources.gguf, ...wheelsFor(variant), ...sources.notices]
}

function wheelsFor(variant: StrataVariant) {
  if (variant.platform === 'linux-arm64-spark') invalid('unsupported platform')
  return [...sources.wheels, sources.nativeWheels[variant.platform]]
}

function invalid(reason: string): never {
  throw new AtomicCoreError('ENGINE_INSTALL_FAILED', 'Could not assemble Strata: ' + reason)
}

async function stageFiles(
  dir: string,
  visit: (path: string, file: string) => Promise<void>,
  signal?: AbortSignal,
  prefix = ''
): Promise<void> {
  for (const entry of await readdir(join(dir, prefix), { withFileTypes: true })) {
    signal?.throwIfAborted()
    const path = prefix ? prefix + '/' + entry.name : entry.name
    if (entry.isDirectory()) await stageFiles(dir, visit, signal, path)
    else await visit(path, join(dir, path))
  }
}

async function inventory(dir: string, signal?: AbortSignal) {
  const files: Array<
    | { path: string; link: string }
    | {
        path: string
        size: number
        sha256: string
        executable: boolean
      }
  > = []
  await stageFiles(
    dir,
    async (path, file) => {
      const stat = await lstat(file)
      if (stat.isSymbolicLink()) {
        files.push({ path, link: await readlink(file) })
        return
      }
      if (!stat.isFile()) invalid('special payload file ' + path)
      const hash = createHash('sha256')
      for await (const chunk of createReadStream(file, { signal })) hash.update(chunk)
      files.push({ path, size: stat.size, sha256: hash.digest('hex'), executable: !!(stat.mode & 0o111) })
    },
    signal
  )
  return files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))
}

export async function assembleStrataUpstream(
  dir: string,
  downloads: string[],
  release: StrataRelease,
  variant: StrataVariant,
  ctx: Pick<EngineContext, 'platform' | 'env'>,
  signal?: AbortSignal
): Promise<void> {
  const windows = variant.platform === 'windows-x64'
  const linux = variant.platform === 'linux-x64'
  const platform = windows ? 'win32' : linux ? 'linux' : 'darwin'
  if (ctx.platform !== platform || !downloads.length) invalid('the matching native platform is required')
  signal?.throwIfAborted()
  const downloadDir = dirname(downloads[0]!)
  const input = new Map(downloads.map((file) => [basename(file), file]))
  const lookup = (name: string) => input.get(name) ?? invalid('missing input ' + name)
  const scratch = join(downloadDir, 'assembly')
  const gguf = join(scratch, 'llama', sources.gguf.root)
  await extractArchive(lookup(sources.gguf.name), join(scratch, 'llama'))
  const wheels = join(scratch, 'wheels')
  for (const wheel of wheelsFor(variant)) {
    signal?.throwIfAborted()
    await extractArchive(lookup(wheel.name), wheels, true)
  }
  const installLicense = async (file: string, path: string) => {
    const target = join(dir, path)
    await mkdir(dirname(target), { recursive: true })
    await cp(file, target, { force: false, errorOnExist: true })
  }
  await installLicense(join(gguf, 'LICENSE'), 'licenses/llama.cpp/LICENSE')
  for (const notice of sources.notices) await installLicense(lookup(notice.name), notice.path)
  const overlay = join(scratch, 'atomic_owner_patch.py')
  const entitlements = join(scratch, 'entitlements.plist')
  await writeFile(overlay, strataOwnerPatch, { flag: 'wx' })
  await writeFile(join(scratch, 'atomic_owner_runtime.py'), strataOwnerRuntime, { flag: 'wx' })
  if (platform === 'darwin') await writeFile(entitlements, entitlement, { flag: 'wx' })
  const systemRoot = ctx.env?.SystemRoot ?? ctx.env?.SYSTEMROOT ?? 'C:\\Windows'
  const env = windows
    ? { SystemRoot: systemRoot, PATH: join(systemRoot, 'System32') }
    : { PATH: '/usr/bin:/bin' }
  const options = { cwd: dir, env, signal, timeout: 30000, maxBuffer: 128 * 1024, windowsHide: true }
  for (const id of variant.components) {
    signal?.throwIfAborted()
    const component = release.components.find((c) => c.id === id)!
    const componentRoot = join(dir, variant.bundle.component_roots[component.kind]!)
    const control = component.kind === 'control' || component.kind === 'control-deepseek'
    // Standalone Linux Python ships a case-sensitive ncurses database. Control is noninteractive.
    await extractArchive(
      lookup(basename(new URL(component.url).pathname)),
      componentRoot,
      'sibling-symlinks',
      linux && control ? 'python/share/terminfo' : undefined
    )
    if (!control) continue
    // Remove shipped experimental projection weights. Hub downloads model files separately.
    await stageFiles(
      componentRoot,
      async (path, file) => {
        if (/\.(gguf|safetensors|pack)$/i.test(path)) await unlink(file)
      },
      signal
    )
    await cp(join(gguf, 'gguf-py'), join(componentRoot, 'third_party/llama.cpp/gguf-py'), {
      recursive: true,
      force: false,
      errorOnExist: true,
    })
    const sitePackages = join(
      componentRoot,
      windows ? 'python/Lib/site-packages' : 'python/lib/python3.12/site-packages'
    )
    const installedModules = new Set((await readdir(sitePackages)).map((name) => name.toLowerCase()))
    // Copy each wheel entry by name. Bun refuses a directory copy into an existing site-packages.
    for (const name of await readdir(wheels)) {
      if (installedModules.has(name.toLowerCase())) invalid('Python dependency already exists: ' + name)
      await cp(join(wheels, name), join(sitePackages, name), {
        recursive: true,
        force: false,
        errorOnExist: true,
      })
      installedModules.add(name.toLowerCase())
    }
    const pythonDir = await realpath(join(componentRoot, windows ? 'python' : 'python/bin'))
    const python = join(pythonDir, windows ? 'python.exe' : 'python3')
    const binary = await realpath(python)
    if (dirname(binary) !== pythonDir || !(await lstat(binary)).isFile())
      invalid('invalid bundled Python link')
    if (platform === 'darwin') {
      // The pinned rpds extension uses a different signing identity from upstream Python.
      await run(
        '/usr/bin/codesign',
        [
          '--force',
          '--sign',
          '-',
          '--options',
          'runtime',
          '--timestamp=none',
          '--entitlements',
          entitlements,
          binary,
        ],
        options
      )
      await run('/usr/bin/codesign', ['--verify', '--strict', binary], options)
    }
    await run(
      python,
      [
        '-I',
        '-S',
        '-B',
        '-c',
        'import runpy,sys; runpy.run_path(sys.argv[1])["apply"](sys.argv[2])',
        overlay,
        componentRoot,
      ],
      options
    )
    if (component.kind === 'control') {
      await run(
        python,
        [
          '-I',
          '-B',
          '-c',
          'import sys; sys.path.insert(0,sys.argv[1]); from strata_control.qwen4_family import write_uniform_profile; write_uniform_profile(sys.argv[2])',
          componentRoot,
          join(componentRoot, 'data/atomic-qwen4-expert-profile.bin'),
        ],
        options
      )
    }
  }
  const files = await inventory(dir, signal)
  await writeFile(
    join(dir, 'bundle.json'),
    JSON.stringify({
      schema_version: 1,
      release_id: release.release_id,
      variant: variant.id,
      platform: variant.platform,
      preparation_abi: release.preparation_abi,
      adapter_contract_version: release.adapter_contract_version,
      python: variant.bundle.python,
      files,
    }),
    { flag: 'wx', mode: 0o600 }
  )
}
