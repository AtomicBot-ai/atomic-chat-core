import type { BigIntStats } from 'node:fs'
import { createHash } from 'node:crypto'
import { lstat, mkdir, readFile, readlink, realpath, rm, stat, symlink } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, sep } from 'node:path'
import { AtomicCoreError } from '../../contracts/index.js'
import type {
  SplashCheckResult,
  SplashCatalogCollection,
  SplashFileInput,
  SplashFileRole,
  SplashPrepareRequest,
  SplashVariantDescriptor,
} from '../../contracts/index.js'
import { canonicalizeExistingPrefix, defaultAvailableSpace, sha256File } from '../../downloads/index.js'
import type { Build } from '../../engine-builds/index.js'
import { parseSplashDescriptor, splashLoopAdapterDirectory } from './descriptor.js'
import { splashDiskPlan, type SplashDiskAllocation } from './resources.js'
import { matchesSplashProfile, splashProfileChoices } from './profile.js'
import { inspectSplashHeaders } from './metadata.js'
import type { SplashLocalBinding } from './operations.js'

type Input = { entry: SplashFileInput; path: string; identity: string }
type Exec = (
  file: string,
  args: string[],
  options: { cwd: string; env: Record<string, string>; signal: AbortSignal; modelId: string; build: string }
) => Promise<string>

interface Options {
  build(): Promise<Build | undefined>
  authorize?: (descriptor: SplashVariantDescriptor, entry: SplashFileInput, path: string) => Promise<void>
  execute: Exec
  catalog?: () => Promise<SplashCatalogCollection>
  checkAccess?: <T>(descriptor: SplashVariantDescriptor, read: () => Promise<T>) => Promise<T>
  destination?: (descriptor: SplashVariantDescriptor, group: SplashFileInput['group']) => string
  previousFiles?: (descriptor: SplashVariantDescriptor) => SplashFileInput[]
  memoryFacts?: () => Promise<{
    host_unified_bytes?: number
    requested_context_tokens?: number
    requested_concurrent_requests?: number
  }>
  availableSpace?: (path: string) => Promise<number | undefined>
}

const adapter = `
import json
import sys
from contextlib import redirect_stdout
from install.local import prepare_local_model
plan = json.loads(sys.argv[1])
with redirect_stdout(sys.stderr):
    path = prepare_local_model(
        plan["target"], draft=plan["draft"], mmproj=plan.get("projector"),
        language_only=plan["language_only"], models_dir=plan["models"],
    )
print(json.dumps(str(path)), flush=True)
`

const identityOf = (info: BigIntStats) =>
  [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(':')

const isWithin = (parent: string, child: string) => {
  const part = relative(parent, child)
  return part !== '' && part !== '..' && !part.startsWith('..' + sep) && !isAbsolute(part)
}

const unavailable = () =>
  new AtomicCoreError('MODEL_FILE_NOT_FOUND', 'Splash source files changed or are unavailable.')
const conflicted = () =>
  new AtomicCoreError(
    'SPLASH_OPERATION_CONFLICT',
    'Splash source or build changed. Refresh the preparation plan.'
  )

function layoutProblems(descriptor: SplashVariantDescriptor) {
  const reasons: string[] = []
  const missing = new Set<SplashFileRole>()
  const files = descriptor.files
  const get = (group: SplashFileInput['group'], role: SplashFileRole) =>
    files.filter((file) => file.group === group && file.role === role)
  const targetFiles = new Set(
    files.filter((file) => file.group === 'target').map((file) => file.relative_path)
  )
  const weights = get('target', 'weight')
  const projectors = get('vision', 'projector')
  const draftWeight = get('draft', 'weight')
  if (descriptor.quant.toUpperCase() === 'PTQ1_0') reasons.push('Splash does not load PTQ1_0 weights.')
  if (!weights.length || !draftWeight.length) missing.add('weight')
  if (!get('draft', 'config').some(({ relative_path }) => relative_path === 'config.json'))
    missing.add('config')
  if (descriptor.family === 'Qwen3.5-122B-A10B' && !get('draft', 'mask_embedding').length)
    missing.add('mask_embedding')
  if (draftWeight.length > 1 && !get('draft', 'index').length) missing.add('index')
  if (descriptor.format === 'gguf' && weights.length) {
    const parts = files.filter(
      ({ group, role }) => group === 'target' && (role === 'weight' || role === 'ple')
    )
    const paths = parts.map(({ relative_path }) => relative_path)
    const shards = paths.map((path) => /^(.*)-(\d{5})-of-(\d{5})\.gguf$/.exec(path))
    const split = shards[0]?.[1]
    if (
      !(parts.length === 1 && paths[0]!.endsWith('.gguf') && !split) &&
      !(
        split &&
        shards.every(
          (part, i) => part?.[1] === split && Number(part[2]) === i + 1 && Number(part[3]) === parts.length
        ) &&
        parts.slice(0, -1).every(({ role }) => role === 'weight')
      )
    )
      reasons.push('The selected split GGUF or PLE layout is incomplete.')
    if (!descriptor.language_only && projectors.length !== 1) missing.add('projector')
  }
  if (descriptor.format !== 'gguf') {
    const tokens = (prefix: string) =>
      targetFiles.has(prefix + 'tokenizer.json') && targetFiles.has(prefix + 'tokenizer_config.json')
    if (!tokens('') && !tokens('tokenizer-compat/')) missing.add('tokenizer')
    if (!targetFiles.has('config.json')) missing.add('config')
    if (weights.length > 1 && !get('target', 'index').length) missing.add('index')
    if (projectors.length) reasons.push('A safetensors checkpoint uses its own vision tower.')
  }
  if (!descriptor.language_only && descriptor.family === 'Flint') reasons.push('Flint supports text only.')
  if (descriptor.language_only && projectors.length)
    reasons.push('Remove the projector from a text-only variant.')
  if (files.some(({ group }) => group === 'adapter') && !splashLoopAdapterDirectory(descriptor)) {
    reasons.push(
      'A Qwen4 loop adapter needs loop_adapter_mlx.json and loop_adapter_mlx.safetensors in the same folder.'
    )
  }
  return { reasons, missing }
}

function fingerprint(descriptor: SplashVariantDescriptor, buildId: string, files: Input[]) {
  const keys = [
    descriptor.model_id,
    descriptor.variant_id,
    descriptor.owner.provider,
    descriptor.owner.model_id,
    descriptor.owner.variant_id,
    descriptor.language_only,
    descriptor.family,
    descriptor.format,
    descriptor.quant,
  ]
  const entries = files.map(({ entry, path }) => [
    entry.group,
    entry.role,
    entry.relative_path,
    entry.sha256,
    entry.size,
    path,
  ])
  return createHash('sha256')
    .update(JSON.stringify([buildId, keys, entries]))
    .digest('hex')
}

function draftKey(descriptor: SplashVariantDescriptor): string | undefined {
  const pins = descriptor.files
    .filter(({ group }) => group === 'draft')
    .map(({ role, relative_path, size, sha256 }) => JSON.stringify([role, relative_path, size, sha256]))
    .sort()
  if (pins.length) return createHash('sha256').update(JSON.stringify(pins)).digest('hex')
}

/** Environment starts empty; the embedded interpreter and all of its children use the same local scope. */
export async function splashEnvironment(bundleRoot: string, state: string): Promise<Record<string, string>> {
  const home = join(state, 'home')
  const tmp = join(state, 'tmp')
  await Promise.all([
    mkdir(home, { recursive: true, mode: 0o700 }),
    mkdir(tmp, { recursive: true, mode: 0o700 }),
  ])
  return {
    PATH: '/nonexistent',
    HOME: home,
    TMPDIR: tmp,
    XDG_CACHE_HOME: join(home, 'cache'),
    PYTHONPATH: bundleRoot,
    PYTHONNOUSERSITE: '1',
    PYTHONDONTWRITEBYTECODE: '1',
    HF_HOME: join(home, 'huggingface'),
    HF_HUB_OFFLINE: '1',
    SPLASH_DATA_DIR: join(home, 'splash'),
  }
}

export class SplashPreparation {
  private readonly verified = new Map<string, { identity: string; sha256: string }>()

  constructor(
    private readonly root: string,
    private readonly options: Options
  ) {}

  async check(raw: unknown): Promise<SplashCheckResult> {
    const descriptor = parseSplashDescriptor(raw)
    const inspect = async () => this.inspect(descriptor, await this.options.build())
    const { result, inputs } = await (this.options.checkAccess
      ? this.options.checkAccess(descriptor, inspect)
      : inspect())
    if (result.memory.source === 'unknown') Object.assign(result.memory, await this.options.memoryFacts?.())
    const volumes = await this.volumes(descriptor, inputs)
    if (volumes.length) result.disk.volumes = volumes
    if (descriptor.profile_id && this.options.catalog) {
      const catalog = await this.options.catalog().catch(() => undefined)
      if (catalog) {
        result.choices = splashProfileChoices(descriptor.profile_id, catalog)
        if (result.compatibility !== 'incompatible' && matchesSplashProfile(descriptor, catalog))
          result.compatibility = 'metadata-compatible'
      }
    }
    return result
  }

  async prepare(
    request: SplashPrepareRequest,
    preparing: () => Promise<void>,
    signal: AbortSignal
  ): Promise<SplashLocalBinding> {
    const descriptor = request.descriptor
    const build = await this.options.build()
    const release = build?.splashRelease
    if (!build || !release)
      throw new AtomicCoreError('UNSUPPORTED_BACKEND', 'Install a compatible Splash build first.')
    const { result, inputs } = await this.inspect(descriptor, build)
    if (result.compatibility === 'incompatible')
      throw new AtomicCoreError('MODEL_ENGINE_INCOMPATIBLE', result.reasons.join(' '))
    if (result.missing_roles.length) throw unavailable()
    if (result.fingerprint !== request.expected_fingerprint) throw conflicted()
    await this.verify(inputs, signal)
    await preparing()

    const stagingBytes = this.stagingBytes(descriptor)
    const free = await (this.options.availableSpace ?? defaultAvailableSpace)(this.root).catch(
      () => undefined
    )
    if (free !== undefined && free < stagingBytes)
      throw new AtomicCoreError(
        'BACKEND_INSUFFICIENT_DISK_SPACE',
        'The Splash preparation volume has insufficient free space.'
      )
    const cache = join(this.root, release.release_id, request.expected_fingerprint)
    if ((await canonicalizeExistingPrefix(cache)) !== cache)
      throw new AtomicCoreError('IO_ERROR', 'The Splash preparation cache is redirected.')
    await mkdir(cache, { recursive: true, mode: 0o700 })
    const target = join(cache, 'target')
    const draft = join(cache, 'draft')
    const models = join(cache, 'prepared')
    await mkdir(models, { recursive: true, mode: 0o700 })
    let projector: string | undefined
    let targetGguf: string | undefined
    for (const { entry, path } of inputs) {
      signal.throwIfAborted()
      const group = entry.group === 'vision' && descriptor.format !== 'gguf' ? 'target' : entry.group
      const link = join(cache, group, entry.relative_path)
      await mkdir(dirname(link), { recursive: true, mode: 0o700 })
      if ((await realpath(dirname(link))) !== dirname(link))
        throw new AtomicCoreError('IO_ERROR', 'The Splash inputs are redirected.')
      await symlink(path, link).catch(async (error: NodeJS.ErrnoException) => {
        if (error.code !== 'EEXIST' || (await readlink(link)) !== path) throw error
      })
      if (entry.group === 'vision' && entry.role === 'projector') projector = link
      if (entry.group === 'target' && entry.role === 'weight') targetGguf ??= link
    }

    const bundle = join(build.dir, release.bundle.root)
    const cwd = join(cache, 'python')
    const env = await splashEnvironment(bundle, cwd)
    const plan = {
      target: descriptor.format === 'gguf' ? targetGguf : target,
      draft,
      projector,
      language_only: descriptor.language_only,
      models,
    }
    let preparedPath: string
    try {
      const printed = await this.options.execute(
        join(bundle, release.entrypoints.python),
        ['-B', '-s', '-P', '-c', adapter, JSON.stringify(plan)],
        { cwd, env, signal, modelId: descriptor.model_id, build: build.dir }
      )
      const returned: unknown = JSON.parse(printed)
      if (typeof returned !== 'string' || !isAbsolute(returned)) throw new Error('Invalid prepared directory')
      preparedPath = await realpath(returned)
      if (!isWithin(models, preparedPath) || !(await lstat(preparedPath)).isDirectory())
        throw new Error('Invalid prepared directory')
      const prepared = JSON.parse(await readFile(join(preparedPath, 'model.json'), 'utf8')) as {
        family?: string
      }
      if (prepared.family !== descriptor.family)
        throw new Error('The prepared files belong to a different Splash family')
    } catch (error) {
      if (error instanceof AtomicCoreError && error.code === 'GPU_BUSY') throw error
      signal.throwIfAborted()
      throw new AtomicCoreError(
        'MODEL_ENGINE_INCOMPATIBLE',
        'Splash could not prepare these local model files.',
        undefined,
        { cause: error }
      )
    }
    await this.verify(inputs, signal)
    if ((await this.options.build())?.tag !== build.tag) throw conflicted()
    const draft_key = draftKey(descriptor)
    return {
      model_id: descriptor.model_id,
      ...(draft_key && { draft_key }),
      variant_id: descriptor.variant_id,
      owner: descriptor.owner,
      fingerprint: request.expected_fingerprint,
      release_id: release.release_id,
      preparedPath,
      descriptor,
    }
  }

  /** Revalidate the sources for every launch, re-hashing a file when its measured identity changes. */
  async validate(binding: SplashLocalBinding, build: Build, signal: AbortSignal) {
    const { result, inputs } = await this.inspect(binding.descriptor, build)
    if (result.missing_roles.length) throw unavailable()
    if (result.fingerprint !== binding.fingerprint) throw conflicted()
    await this.verify(inputs, signal)
    const cache = join(this.root, binding.release_id, binding.fingerprint)
    const prepared = await realpath(binding.preparedPath).catch(() => undefined)
    if (!prepared || prepared !== binding.preparedPath || !isWithin(join(cache, 'prepared'), prepared))
      throw unavailable()
    return { cache, prepared }
  }

  async checkBinding(binding: SplashLocalBinding): Promise<SplashCheckResult> {
    const result = await this.check(binding.descriptor)
    if (
      result.compatibility !== 'incompatible' &&
      result.fingerprint === binding.fingerprint &&
      result.disk.verification_required_bytes === 0
    ) {
      const prepared = await realpath(binding.preparedPath).catch(() => undefined)
      const cache = join(this.root, binding.release_id, binding.fingerprint, 'prepared')
      if (prepared === binding.preparedPath && isWithin(cache, prepared))
        result.compatibility = 'local-compatible'
    }
    return result
  }

  async checkSourceIdentities(binding: SplashLocalBinding, signal: AbortSignal) {
    const { inputs, result } = await this.inspect(binding.descriptor, undefined)
    if (
      result.missing_roles.length ||
      result.compatibility === 'incompatible' ||
      fingerprint(binding.descriptor, binding.release_id, inputs) !== binding.fingerprint
    )
      throw unavailable()
    await this.verify(inputs, signal)
  }

  async cleanup(binding: SplashLocalBinding): Promise<void> {
    if (
      !/^splash-\d+\.\d+\.\d+-r[1-9]\d*$/.test(binding.release_id) ||
      !/^[a-f0-9]{64}$/.test(binding.fingerprint)
    ) {
      throw new AtomicCoreError('IO_ERROR', 'Invalid Splash derivative ownership record.')
    }
    const cache = join(this.root, binding.release_id, binding.fingerprint)
    if (
      (await canonicalizeExistingPrefix(cache)) !== cache ||
      !isWithin(join(cache, 'prepared'), binding.preparedPath)
    )
      throw new AtomicCoreError('IO_ERROR', 'The Splash derivative cache is redirected.')
    await rm(cache, { force: true, recursive: true })
  }

  private async inspect(descriptor: SplashVariantDescriptor, build: Build | undefined) {
    const { reasons, missing } = layoutProblems(descriptor)
    const inputs: Input[] = []
    let missingBytes = 0
    let uncheckedBytes = 0
    for (const entry of descriptor.files) {
      const path = entry.local_path && (await realpath(entry.local_path).catch(() => undefined))
      if (path) {
        const info = await stat(path, { bigint: true }).catch(() => undefined)
        if (info?.isFile() && info.size === BigInt(entry.size)) {
          await this.options.authorize?.(descriptor, entry, path)
          const identity = identityOf(info)
          inputs.push({ entry, path, identity })
          const measured = this.verified.get(path)
          if (measured?.identity !== identity || measured.sha256 !== entry.sha256)
            uncheckedBytes += entry.size
          continue
        }
      }
      missing.add(entry.role)
      missingBytes += entry.size - (entry.staged_bytes ?? 0)
    }
    reasons.push(...(await inspectSplashHeaders(inputs, descriptor.family, descriptor.files)))
    const draft_key = draftKey(descriptor)
    const result: SplashCheckResult = {
      ...(draft_key && { draft_key }),
      compatibility: reasons.length ? 'incompatible' : 'needs-local-check',
      reasons,
      missing_roles: [...missing],
      owner: descriptor.owner,
      disk: {
        transfer_bytes: missingBytes,
        verification_required_bytes: uncheckedBytes,
        source: 'declared-files',
      },
      memory: {
        source: 'unknown',
        warning: 'Splash measures usable unified memory and context when it starts.',
      },
      fingerprint:
        build?.splashRelease && !reasons.length && !missing.size
          ? fingerprint(descriptor, build.tag, inputs)
          : null,
    }
    return { inputs, result }
  }

  private stagingBytes(descriptor: SplashVariantDescriptor) {
    // Inputs are links. Reserve filesystem metadata and a conservative space estimate for a generated tower.
    return (
      (descriptor.files.length + 64) * 4096 +
      descriptor.files.reduce((bytes, entry) => bytes + (entry.group === 'vision' ? entry.size : 0), 0)
    )
  }

  private async volumes(descriptor: SplashVariantDescriptor, inputs: Input[]) {
    const destination = this.options.destination
    if (!destination) return []
    const allocations: SplashDiskAllocation[] = [
      { path: this.root, kind: 'staging', bytes: this.stagingBytes(descriptor) },
    ]
    const present = new Set(inputs.map(({ entry }) => entry))
    for (const entry of descriptor.files) {
      if (present.has(entry)) continue
      const path = destination(descriptor, entry.group)
      const staged = entry.staged_bytes ?? 0
      if (staged) allocations.push({ path, bytes: staged, kind: 'retained' })
      allocations.push({ path, kind: 'transfer', bytes: entry.size - staged })
    }
    for (const { path, entry, identity } of inputs) {
      allocations.push({ path, bytes: entry.size, identity, kind: 'retained' })
    }
    for (const entry of this.options.previousFiles?.(descriptor) ?? []) {
      if (!entry.local_path) continue
      const info = await stat(entry.local_path, { bigint: true }).catch(() => undefined)
      if (info?.isFile() && info.size === BigInt(entry.size))
        allocations.push({
          path: entry.local_path,
          bytes: entry.size,
          identity: identityOf(info),
          kind: 'retained',
        })
    }
    const freeSpace = this.options.availableSpace ?? defaultAvailableSpace
    const freeByDevice = new Map<string, number | null>()
    return splashDiskPlan(allocations, async (path) => {
      const parent = await canonicalizeExistingPrefix(path)
      let probe = parent
      let info = await stat(probe, { bigint: true }).catch(() => undefined)
      while (!info && dirname(probe) !== probe) {
        probe = dirname(probe)
        info = await stat(probe, { bigint: true }).catch(() => undefined)
      }
      if (!info) return undefined
      const device = String(info.dev)
      if (!freeByDevice.has(device))
        freeByDevice.set(device, (await freeSpace(probe).catch(() => undefined)) ?? null)
      return { device, free: freeByDevice.get(device)! }
    })
  }

  private async verify(inputs: Input[], signal: AbortSignal) {
    for (const { entry, path, identity } of inputs) {
      signal.throwIfAborted()
      const current = await stat(path, { bigint: true }).catch(() => undefined)
      if (!current || identityOf(current) !== identity || (await realpath(entry.local_path!)) !== path)
        throw unavailable()
      const cached = this.verified.get(path)
      if (cached?.identity === identity && cached.sha256 === entry.sha256) continue
      const digest = await sha256File(path, signal)
      if (identityOf(await stat(path, { bigint: true })) !== identity) throw unavailable()
      if (digest !== entry.sha256)
        throw new AtomicCoreError(
          'MODEL_FILE_CORRUPT',
          'A Splash file hash does not match the selected variant.'
        )
      if (this.verified.size >= 4096) this.verified.clear()
      this.verified.set(path, { identity, sha256: digest })
    }
  }
}
