/** Stage an unpublished CUDA archive and local GGUFs in a disposable, offline data folder. */
import { copyFile, mkdir, readFile, stat, writeFile } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'
import { dataLayout } from '../src/config/index.js'
import { CORE_VERSION } from '../src/version.js'
import { sha256File } from '../src/downloads/index.js'
import { ModelRegistry, ggufShardSetPaths, readGgufMetadataFromFile } from '../src/models/index.js'
import {
  atomicEngineDescriptor as descriptor,
  parseAtomicManifest,
  installStaged,
} from '../src/engine-builds/index.js'

const { values: v } = parseArgs({
  options: {
    archive: { type: 'string' },
    model: { type: 'string' },
    id: { type: 'string' },
    repo: { type: 'string' },
    data: { type: 'string' },
    dspark: { type: 'string' },
    mmproj: { type: 'string' },
    engram: { type: 'string', multiple: true },
    arch: { type: 'string' },
    tag: { type: 'string' },
    pins: { type: 'string' },
  },
})
if (!v.model || !v.id || !v.repo)
  throw new Error(
    'Provide --model FIRST.gguf --id OWNER/ID --repo OWNER/REPO [--data NEW_FOLDER --arch sm_120 --archive FILE].'
  )
const model = resolve(v.model)
const { metadata } = await readGgufMetadataFromFile(model)
if (metadata['general.architecture'] !== 'deepseek41') throw new Error('Expected deepseek41.')
const pins: Record<string, string> = v.pins ? JSON.parse(await readFile(v.pins, 'utf8')) : {}
async function pin(path: string, archive = false) {
  const size = (await stat(path)).size
  const sha256 = (!archive && pins[basename(path)]) || (await sha256File(path, undefined, 4 * 1024 * 1024))
  return { size, sha256 }
}
async function companions(paths: string[]) {
  const rows = []
  for (const p of paths) {
    if (dirname(resolve(p)) !== dirname(model)) throw new Error('Stage companions beside the model: ' + p)
    rows.push({ name: basename(p), ...(await pin(p)) })
  }
  return rows
}
const weights = []
const shards = ggufShardSetPaths(model)
const external = v.engram?.length ?? 0
for (const [i, path] of shards.entries()) {
  if (external && i === shards.length - external && !(await stat(path).catch(() => undefined))) break
  weights.push(await pin(path))
}
const quant = {
  model_id: v.id,
  model_repo: v.repo,
  runtime: 'maya-ds4',
  weights,
  context_length: Number(metadata['deepseek41.context_length']),
  tools: true,
  reasoning: true,
  mtp: false,
  dspark: await companions(v.dspark ? [v.dspark] : []),
  projectors: await companions(v.mmproj ? [v.mmproj] : []),
  engram: await companions(v.engram ?? []),
}
if (!v.archive) console.log(JSON.stringify(quant, null, 2))
else {
  if (!v.data || !v.arch) throw new Error('Provide --data NEW_FOLDER --arch sm_120 when staging.')
  if (!['win32', 'linux'].includes(process.platform) || process.arch !== 'x64')
    throw new Error('Stage the CUDA archive on Linux or Windows x64.')
  const layout = dataLayout(resolve(v.data))
  const win = process.platform === 'win32'
  const target = (win ? 'windows' : 'linux') + '-x86_64-cuda13'
  const tag = v.tag ?? 'atomic-v0.0.0-r1'
  const engine = { name: basename(v.archive), ...(await pin(v.archive, true)) }
  const manifest = parseAtomicManifest({
    schema_version: 1,
    releases: [
      {
        tag,
        adapter_version: 3,
        minimum_core_version: CORE_VERSION,
        variants: [
          {
            target,
            engine,
            executable: win ? 'strata-poly.exe' : 'strata-poly',
            maya_executable: win ? 'maya-ds4.exe' : 'maya-ds4',
            minimum_driver: '580.65',
            gpu_architectures: [v.arch],
            args: ['--model', '{weights}', '--max-context', '{context}'],
            mtp_args: [],
            quants: [quant],
          },
        ],
      },
    ],
  })
  const release = manifest.releases[0]!
  const root = layout.provider('atomic-engine').backendsDir
  await mkdir(layout.root)
  const manifestPath = join(layout.root, 'atomic-engine.json')
  await writeFile(manifestPath, JSON.stringify(manifest, null, 2))
  const ctx = { root, platform: process.platform, env: process.env } as Parameters<typeof descriptor.probe>[1]
  const selected = { tag, published_at: null, atomicRelease: release }
  const archive = resolve(v.archive)
  await installStaged({
    dataFolder: layout.root,
    target: join(root, tag, target),
    archives: [{ ...engine, url: pathToFileURL(archive).href }],
    taskId: 'atomic-maya-local',
    availableSpace: async () => undefined,
    now: Date.now,
    downloader: {
      async download(_task, [item]) {
        if (!item) throw new Error('Missing local archive.')
        await copyFile(archive, item.save_path)
        const actual = await pin(item.save_path, true)
        if (actual.sha256 !== engine.sha256 || actual.size !== engine.size)
          throw new Error('Archive changed during staging.')
      },
    },
    verify: async (dir) => {
      await descriptor.probe(dir, ctx, target, selected)
    },
    record: (dir) =>
      descriptor.record(dir, {
        atomicRelease: release,
        tag,
        backendId: target,
        sha256: engine.sha256,
        installedAtMs: Date.now(),
        publishedAt: null,
        cApiVersion: null,
        abi: null,
        probe: null,
      }),
  })
  if (descriptor.active(await descriptor.builds(ctx))?.tag !== tag) throw new Error('Local build not active.')
  await new ModelRegistry(layout, 'atomic-engine').write(v.id, {
    name: v.id,
    model_path: model,
    model_sha256: weights[0]!.sha256,
  })
  console.log('ATOMIC_ENGINE_MANIFEST_URL=' + pathToFileURL(manifestPath).href)
}
