import { type BigIntStats } from 'node:fs'
import { link, lstat, mkdir, mkdtemp, readFile, realpath, rename, stat } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, sep } from 'node:path'
import type { DataLayout } from '../config/index.js'
import { AtomicCoreError, type ProxyConfig } from '../contracts/index.js'
import { sidecarPath, type Downloader } from '../downloads/index.js'
import { r2Layout, type AtomicFilePin, type AtomicQuant, type AtomicVariant } from '../engine-builds/index.js'
import { ggufShardSetPaths, type ModelEntry } from '../models/index.js'
import type { StrataDevice } from '../runtime/strata/index.js'
import { r2Profile } from './r2-profile.js'

interface AutoOptions {
  layout: DataLayout
  device: StrataDevice
  entry: ModelEntry
  modelPath: string
  quant: AtomicQuant
  variant: AtomicVariant
  buildDir: string
  signal: AbortSignal
  proxy?: ProxyConfig
  downloader?: Pick<Downloader, 'download' | 'cancel'> | undefined
  matches(path: string, pin: AtomicFilePin): Promise<boolean>
  warn(message: string): void
}

// r16 matches CUDA device names exactly. Total memory can only rule out a profile.
// The worker checks free memory and its full working set when it starts.
const linuxMuseLimitsGiB = new Map([
  ['NVIDIA GeForce RTX 3060', 11],
  ['NVIDIA GeForce RTX 3090', 14],
  ['NVIDIA GeForce RTX 4090', 14],
  ['NVIDIA GeForce RTX 5090', 14],
  ['NVIDIA GeForce RTX 5060 Ti', 14],
  ['NVIDIA GB10', 14],
])

function linuxMuseDraft(device: StrataDevice) {
  const limit = linuxMuseLimitsGiB.get(device.name ?? '')
  return limit !== undefined && device.memoryBytes > limit * 2 ** 30
}

function inside(parent: string, path: string) {
  const rest = relative(parent, path)
  return !!rest && !isAbsolute(rest) && rest.split(sep)[0] !== '..'
}

async function managedModel({ layout, entry, modelPath }: AutoOptions) {
  if (
    entry.yml.source !== undefined ||
    isAbsolute(entry.yml.model_path) ||
    !inside(layout.provider('atomic-engine').modelsDir, entry.dir) ||
    !inside(entry.dir, modelPath)
  )
    return false
  const root = await realpath(layout.root)
  return (
    (await lstat(modelPath)).isFile() &&
    relative(root, await realpath(modelPath)) === relative(layout.root, modelPath)
  )
}

async function existing(path: string) {
  return lstat(path, { bigint: true }).catch((error: NodeJS.ErrnoException) => {
    if (error.code !== 'ENOENT') throw error
    return undefined
  })
}

// Walk from the data root without following links, including dangling links and Windows junctions.
async function ensureDirectory(root: string, path: string) {
  if (!inside(root, path)) throw new Error('Invalid cache directory.')
  let dir = root
  for (const part of relative(root, path).split(sep)) {
    dir = join(dir, part)
    const info = await existing(dir)
    if (!info) await mkdir(dir)
    else if (!info.isDirectory()) throw new Error('Unsafe cache directory.')
  }
}

// The native presets key on the original basename. Never rename a registry file or replace a collision.
async function musePath(path: string, target: string, dir = dirname(path)) {
  const name =
    target === 'macos-arm64-metal'
      ? 'Muse-Glimmer-1.5-30B-IQ4_XS.gguf'
      : 'Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf'
  const alias = join(dir, name)
  const source = await lstat(path, { bigint: true })
  if (!(await existing(alias))) await link(path, alias)
  const linked = await lstat(alias, { bigint: true })
  if (!linked.isFile() || !source.ino || source.dev !== linked.dev || source.ino !== linked.ino)
    throw new Error('Conflicting Muse filename.')
  return alias
}

async function museAssets(o: AutoOptions) {
  const dir = join(o.buildDir, 'muse-assets')
  const assets = o.variant.muse_assets
  if (!assets || !(await lstat(dir)).isDirectory()) throw new Error('Missing Muse assets.')
  for (const pin of assets.files) {
    const path = join(dir, pin.name)
    if (!(await lstat(path)).isFile() || !(await o.matches(path, pin))) throw new Error('Invalid Muse asset.')
  }
  return dir
}

async function unchanged(o: AutoOptions, path: string, before: BigIntStats) {
  await ensureDirectory(o.layout.root, dirname(path))
  o.signal.throwIfAborted()
  const after = await lstat(path, { bigint: true })
  checkIdentity(before, after)
  return after
}

function checkIdentity(before: BigIntStats, after: BigIntStats) {
  if (
    !after.isFile() ||
    before.dev !== after.dev ||
    before.ino !== after.ino ||
    before.size !== after.size ||
    before.mtimeNs !== after.mtimeNs ||
    before.ctimeNs !== after.ctimeNs
  )
    throw new Error('File changed during verification.')
}

// Never move a model sibling, symlink or shared file. Recheck each entry immediately
// before moving it into a fresh directory, including after a long hash or interrupted write.
async function quarantine(o: AutoOptions, dir: string, entries: [string, BigIntStats][]) {
  await ensureDirectory(o.layout.root, dir)
  o.signal.throwIfAborted()
  const target = await mkdtemp(join(dir, '.invalid-'))
  for (const [path, before] of entries) {
    const after = await unchanged(o, path, before)
    if (!after.ino || after.nlink !== 1n) throw new Error('Refusing to move a shared cache entry.')
    await rename(path, join(target, basename(path)))
  }
}

// Failed or cancelled validation can leave a final file in the cache.
async function verifiedCache(o: AutoOptions, cache: string, pin: AtomicFilePin) {
  const before = await existing(cache)
  if (!before) return
  if (!before.isFile()) throw new Error('Unsafe cache entry.')
  const valid = await o.matches(cache, pin)
  o.signal.throwIfAborted()
  if (valid) return unchanged(o, cache, before)
  if (!before.ino || before.nlink !== 1n) throw new Error('Unsafe cache entry.')
  await quarantine(o, dirname(cache), [[cache, before]])
}

async function prepareSidecars(o: AutoOptions, cache: string, pin: AtomicFilePin, url: string) {
  const partial = sidecarPath(cache, 'tmp')
  const marker = sidecarPath(cache, 'url')
  const tmp = await existing(partial)
  const meta = await existing(marker)
  const entries: [string, BigIntStats][] = []
  if (tmp) entries.push([partial, tmp])
  if (meta) entries.push([marker, meta])
  if (!entries.length) return
  if (entries.some(([, info]) => !info.isFile() || !info.ino || info.nlink !== 1n))
    throw new Error('Unsafe download sidecars.')
  if (
    (!tmp || tmp.size <= pin.size) &&
    meta &&
    meta.size === BigInt(Buffer.byteLength(url)) &&
    (await readFile(marker, 'utf8')) === url
  )
    return
  // A torn or missing marker cannot establish the partial's origin. Preserve both,
  // moving the partial first so an interruption cannot attach it to a new URL.
  await quarantine(o, dirname(cache), entries)
}

async function cachedFile(
  o: AutoOptions,
  family: 'dflash2' | 'r2',
  name: string,
  pin: AtomicFilePin,
  url: string
) {
  const { layout, signal, downloader } = o
  const dir = join(layout.provider('atomic-engine').cacheDir!, family, pin.sha256)
  const cache = join(dir, name)
  await ensureDirectory(layout.root, dir)
  let verified = await verifiedCache(o, cache, pin)
  if (!verified) {
    if (!downloader) throw new Error('Optional download unavailable.')
    await prepareSidecars(o, cache, pin, url)
    const task = 'atomic-engine-' + family + '-' + pin.sha256
    const cancel = () => downloader.cancel(task)
    signal.throwIfAborted()
    signal.addEventListener('abort', cancel, { once: true })
    try {
      await downloader.download(
        task,
        [
          {
            url,
            save_path: cache,
            sha256: pin.sha256,
            size: pin.size,
            model_id: o.entry.id,
            ...(o.proxy ? { proxy: o.proxy } : {}),
          },
        ],
        { resume: true, opportunistic: { connectTimeoutMs: 3000, idleTimeoutMs: 8000 } }
      )
    } finally {
      signal.removeEventListener('abort', cancel)
    }
    signal.throwIfAborted()
    verified = await verifiedCache(o, cache, pin)
    if (!verified) throw new Error('Invalid downloaded component.')
  }
  signal.throwIfAborted()
  return { cache, verified }
}

// StrataRuntime serializes preparation across models. One cache file per digest serves every quant.
// Only the cache has resumable sidecars. Publish beside the GGUF with an exclusive hard link.
async function installDraft(o: AutoOptions, file: string, destination: string) {
  const { downloader, quant, layout } = o
  const pin = quant.dflash2
  if (!downloader || !pin?.revision) throw new Error('Missing DFlash2 download pin.')
  const url = `https://huggingface.co/${quant.model_repo}/resolve/${pin.revision}/${file}`
  await ensureDirectory(layout.root, dirname(destination))
  const { cache, verified } = await cachedFile(o, 'dflash2', basename(destination), pin, url)
  if (!(await managedModel(o))) throw new Error('The model path changed during download.')
  await ensureDirectory(layout.root, dirname(destination))
  await link(cache, destination)
  return verified
}

export async function prepareAtomicAuto(o: AutoOptions) {
  const { signal, quant, modelPath, variant } = o
  const muse = quant.runtime === 'muse-glimmer'
  const file = muse ? 'dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf' : 'dflash2/model.safetensors'
  const managed = await managedModel(o).catch(() => false)
  let path = modelPath
  let assets: string | undefined
  if (muse) {
    try {
      assets = await museAssets(o)
      const repeatOnly =
        variant.target === 'windows-x86_64-cuda13' ||
        (variant.target === 'linux-x86_64-cuda13' && !linuxMuseDraft(o.device))
      if (repeatOnly && managed && (await existing(join(dirname(path), file)))) {
        // A sibling blocks the 3070 staged path. --no-draft would also disable its repeat tree.
        // Imports stay read-only, so only managed weights can get an isolated alias.
        const dir = join(dirname(path), '.atomic-muse-repeat')
        await ensureDirectory(o.layout.root, dir)
        path = await musePath(path, variant.target, dir)
      } else if (managed && basename(path) === 'model.gguf') path = await musePath(path, variant.target)
      if (repeatOnly) {
        const sibling = await existing(join(dirname(path), file))
        signal.throwIfAborted()
        if (managed && sibling) throw new Error('Unexpected draft in Muse repeat directory.')
        return { path, assets, disableDraft: !!sibling }
      }
    } catch (cause) {
      signal.throwIfAborted()
      throw new AtomicCoreError(
        'MODEL_INCOMPATIBLE',
        'Could not verify Muse assets or model filename.',
        undefined,
        { cause }
      )
    }
  }
  const dir = dirname(path)
  const candidates = [join(dir, file)]
  if (!muse && basename(path).includes('-of-')) candidates.push(join(dirname(dir), file))
  const pin = quant.dflash2
  async function inspect(published?: BigIntStats) {
    let found = false
    for (const candidate of candidates) {
      const info = await existing(candidate)
      if (!info) continue
      const linked =
        published &&
        published.ino &&
        info.dev === published.dev &&
        info.ino === published.ino &&
        info.size === published.size &&
        info.mtimeNs === published.mtimeNs
      if (!pin || !info.isFile() || (!linked && !(await o.matches(candidate, pin)))) return 'unsafe'
      found = true
    }
    return found ? 'verified' : 'missing'
  }
  let state = await inspect().catch(() => 'unsafe')
  if (state === 'missing' && managed && o.downloader && pin?.revision) {
    let published: BigIntStats | undefined
    try {
      published = await installDraft(o, file, candidates[0]!)
    } catch {
      signal.throwIfAborted()
      o.warn('Could not install DFlash2. Continuing with local Auto options.')
    }
    state = await inspect(published).catch(() => 'unsafe')
  }
  signal.throwIfAborted()
  // With no sibling, Auto can still use Muse repeat or Nano prompt lookup.
  if (state === 'unsafe') o.warn('Ignoring unverified DFlash2 weights.')
  return { path, assets, disableDraft: state === 'unsafe' }
}

// The installed worker supplies its own Auto profile and initial expert ranking.
export async function prepareDeepSeekR2(
  o: AutoOptions,
  shards: string[],
  localDraft: string | undefined,
  downloadDraft: boolean,
  inherited: NodeJS.ProcessEnv
) {
  const r2 = o.variant.deepseek_r2
  const draft = o.quant.dspark?.[0]
  const layout = r2Layout(r2, o.quant.model_id)
  const { signal, modelPath } = o
  signal.throwIfAborted()
  if (
    !r2 ||
    !layout ||
    o.quant.model_repo !== layout.model_repo ||
    !draft ||
    r2.micro_revision !== r2Profile.microRevision ||
    r2.micro.name !== basename(r2Profile.microPath) ||
    r2.micro.sha256 !== r2Profile.micro ||
    r2.micro.size !== r2Profile.microSize ||
    r2.draft_revision !== r2Profile.draftRevision ||
    draft.name !== r2Profile.draftName ||
    draft.sha256 !== r2Profile.draft ||
    draft.size !== r2Profile.draftSize
  )
    throw new Error('Unexpected R2 companion pin.')
  const expected = ggufShardSetPaths(modelPath)
  if (
    !isAbsolute(modelPath) ||
    expected.length !== 7 ||
    o.quant.weights.length !== 7 ||
    shards.length !== 7 ||
    modelPath !== expected[0] ||
    !expected.every((path, i) => path === shards[i])
  )
    throw new Error('Expected seven ordered R2 shards.')

  // Both checkpoints share the pinned DSpark and MICRO files from the original repository.
  const hf = 'https://huggingface.co/' + r2Profile.repo + '/resolve/'
  const draftUrl = hf + r2Profile.draftRevision + '/' + draft.name
  const inputs = new Map<string, BigIntStats>()
  async function verifyInput(path: string, pin: AtomicFilePin) {
    signal.throwIfAborted()
    try {
      const before = await stat(path, { bigint: true })
      if (before.isFile() && (await o.matches(path, pin))) {
        inputs.set(path, before)
        return
      }
    } catch {
      signal.throwIfAborted()
    }
    throw new AtomicCoreError('MODEL_INCOMPATIBLE', 'Unverified R2 model input.')
  }

  // Avoid hashing all seven shards if the required draft is unavailable.
  let dspark = localDraft
  let cachedDraft: BigIntStats | undefined
  if (dspark) {
    await verifyInput(dspark, draft)
  } else if (!downloadDraft || !o.downloader) {
    const dir = join(o.layout.provider('atomic-engine').cacheDir!, 'r2', draft.sha256)
    await ensureDirectory(o.layout.root, dir)
    dspark = join(dir, draft.name)
    cachedDraft = await verifiedCache(o, dspark, draft)
    if (!cachedDraft) return
  }
  for (const [i, file] of shards.entries()) await verifyInput(file, o.quant.weights[i]!)
  if (!dspark) {
    const downloaded = await cachedFile(o, 'r2', draft.name, draft, draftUrl)
    dspark = downloaded.cache
    cachedDraft = downloaded.verified
  }
  const micro = !layout.micro
    ? undefined
    : await cachedFile(
        o,
        'r2',
        r2.micro.name,
        r2.micro,
        hf + r2Profile.microRevision + '/' + r2Profile.microPath
      ).catch(() => {
        signal.throwIfAborted()
        o.warn('R2 MICRO unavailable. Using all six experts.')
        return undefined
      })
  if (micro) await unchanged(o, micro.cache, micro.verified)
  if (cachedDraft) await unchanged(o, dspark, cachedDraft)
  try {
    for (const [file, before] of inputs) checkIdentity(before, await stat(file, { bigint: true }))
  } catch {
    throw new AtomicCoreError('MODEL_INCOMPATIBLE', 'File changed during verification.')
  }
  signal.throwIfAborted()

  const env = { ...inherited }
  for (const key of Object.keys(env))
    if (/^(STRATA_POLY_DS41|MICRO_V2_CUTOFF$|STRATA_ROUTE_TAIL_SKIP$)/i.test(key)) delete env[key]
  env.STRATA_ROUTE_TAIL_SKIP = '0'
  const args = ['--serve', '--auto', '--model', modelPath, '--ds41-draft', dspark]
  if (!layout.micro) args.push('--ds41-mode', 'full')
  else if (micro) args.push('--ds41-micro', micro.cache)
  return { binary: join(o.buildDir, o.variant.executable), args, env, dspark }
}
