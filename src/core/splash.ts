import { createHash } from 'node:crypto'
import { lstat, mkdir, readFile, readdir, realpath, stat } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { AtomicCoreError } from '../contracts/index.js'
import type {
  LocalProviderId,
  SplashBinding,
  SplashFileInput,
  SplashMaintenanceRequest,
  SplashCatalogCollection,
  SplashOwnerKey,
  SplashReplacementPlan,
  SplashReplacementRegistry,
  SplashVariantDescriptor,
} from '../contracts/index.js'
import { MODEL_YML, modelDirFromId, type DataLayout } from '../config/index.js'
import { canonicalizeExistingPrefix } from '../downloads/index.js'
import type { Build } from '../engine-builds/index.js'
import { processStartId, verifyProcessIdentity } from '../lock/index.js'
import { parseModelYml, type ModelRegistry } from '../models/index.js'
import { FifoLock, type EmitFn, type GpuClaimHook } from '../runtime/shared/index.js'
import {
  SplashMaintenanceService,
  SplashOperations,
  SplashPreparation,
  SplashProcessJournal,
  SplashRuntime,
  splashResourcesOverlap,
  parseSplashOwner,
  type SplashResource,
  type SplashLocalBinding,
} from '../runtime/splash/index.js'
import { sharesSplashRegistry } from '../runtime/splash/descriptor.js'
import { legacyWriteOverlaps, SplashLegacyWrites } from '../runtime/splash/legacy-writes.js'

interface Reader {
  provider: LocalProviderId
  modelId: string
  path?: string
}

interface Options {
  layout: DataLayout
  build(): Promise<Build | undefined>
  catalog(): Promise<SplashCatalogCollection>
  registry(provider: string): ModelRegistry | undefined
  settings(): Record<string, unknown>
  unifiedMemory(): Promise<number>
  allowedHosts: string[]
  claimGpu: GpuClaimHook
  emit: EmitFn
  sessions(): Reader[]
  stop(provider: LocalProviderId, modelId: string): Promise<boolean>
}

const installConflict = (message: string) => new AtomicCoreError('SPLASH_OPERATION_CONFLICT', message)

async function ifPresent<T>(operation: Promise<T>): Promise<T | undefined> {
  try {
    return await operation
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
  }
}

const ownerKey = (owner: SplashOwnerKey) => [owner.provider, owner.model_id, owner.variant_id].join('\0')

const sameBinding = (left: SplashBinding, right: SplashBinding) =>
  left.model_id === right.model_id &&
  left.variant_id === right.variant_id &&
  ownerKey(left.owner) === ownerKey(right.owner)
const isOwnedInput = ({ group }: SplashFileInput) => group === 'target' || group === 'vision'
const inputSlot = ({ group, role, relative_path }: SplashFileInput) =>
  JSON.stringify([group, role, relative_path])

function within(root: string, file: string) {
  const part = relative(root, file)
  return part !== '' && part !== '..' && !part.startsWith('..' + sep) && !isAbsolute(part)
}

async function resources(paths: string[]): Promise<SplashResource[]> {
  const result = new Map<string, SplashResource>()
  for (const raw of paths) {
    const path = resolve(raw)
    const actual = await canonicalizeExistingPrefix(path).catch(() => undefined)
    const info = actual && (await stat(actual, { bigint: true }).catch(() => undefined))
    const facts = info
      ? { identity: `${info.dev}:${info.ino}`, stamp: `${info.size}:${info.mtimeNs}:${info.ctimeNs}` }
      : {}
    result.set(path, { path, ...facts })
    if (actual && path !== actual) result.set(actual, { path: actual, ...facts })
  }
  return [...result.values()].sort((a, b) => a.path.localeCompare(b.path))
}

function pathsOf(descriptor: SplashVariantDescriptor) {
  return descriptor.files.flatMap(({ local_path }) => local_path ?? [])
}

const overlap = (left: SplashResource[], right: SplashResource[]) =>
  left.some((a) => right.some((b) => splashResourcesOverlap(a, b)))

export async function wireSplash(options: Options) {
  const { layout, emit } = options
  const data = await realpath(layout.root)
  const coreRoot = await realpath(layout.core.dir)
  if (coreRoot !== join(data, 'atomic-core'))
    throw new AtomicCoreError('IO_ERROR', 'The Splash owner scope is redirected.')
  const privateRoot = join(coreRoot, 'splash')
  await mkdir(privateRoot, { recursive: true, mode: 0o700 })
  if ((await realpath(privateRoot)) !== privateRoot)
    throw new AtomicCoreError('IO_ERROR', 'The Splash state directory is redirected.')
  const paths = layout.provider('splash')
  const cache = join(data, relative(layout.root, paths.cacheDir!))
  const lock = new FifoLock()
  const fileAccess = new FifoLock()
  const legacyWrites = await SplashLegacyWrites.open(join(privateRoot, 'legacy-writes'))
  const preparationBuilds = new Map<string, string>()
  const readers = new Map<symbol, Reader>()
  const ownerDirectory = (provider: string, modelId: string): string[] => {
    const registry = options.registry(provider)
    return registry ? [modelDirFromId(registry.modelsDir, modelId)] : []
  }
  const sameRemovalOwner = (source: SplashOwnerKey, other: SplashOwnerKey) => {
    if (source.model_id !== other.model_id || other.provider === 'external') return false
    const [directory] = ownerDirectory(source.provider, source.model_id)
    return !!directory && ownerDirectory(other.provider, other.model_id).includes(directory)
  }
  const usesOwner = (request: SplashMaintenanceRequest, owner: SplashOwnerKey) =>
    ownerKey(owner) === ownerKey(request.owner) ||
    (request.action === 'remove' && sameRemovalOwner(request.owner, owner))

  const guard = async (descriptor: SplashVariantDescriptor) => {
    const { reservation_id: reservation, owner } = descriptor
    if (reservation) maintenance.reservation(reservation, owner)
    const inputs = await resources(pathsOf(descriptor))
    const claimed = [...inputs, ...(await resources(ownerDirectory(owner.provider, owner.model_id)))]
    maintenance.assertReadable(claimed, inputs, owner, reservation)
    await legacyWrites.assertAvailable(claimed)
  }
  const processJournal = await SplashProcessJournal.open(join(privateRoot, 'processes'))
  const splashModels = layout.provider('splash').modelsDir
  const preparation = new SplashPreparation(cache, {
    build: options.build,
    catalog: options.catalog,
    checkAccess: (descriptor, read) =>
      fileAccess.run(async () => {
        await guard(descriptor)
        return read()
      }),
    destination: ({ owner }, group) =>
      group === 'draft' || group === 'adapter'
        ? join(paths.root, 'auxiliary')
        : owner.provider === 'external'
          ? splashModels
          : layout.provider(owner.provider).modelsDir,
    previousFiles: (descriptor) =>
      operations
        .localBindings()
        .filter(({ owner }) => ownerKey(owner) === ownerKey(descriptor.owner))
        .flatMap((binding) => binding.descriptor.files),
    memoryFacts: async () => {
      const { context_length, parallel_requests } = options.settings()
      const host = await options.unifiedMemory()
      return {
        ...(host > 0 && { host_unified_bytes: host }),
        ...(typeof context_length === 'number' &&
          context_length > 0 && { requested_context_tokens: context_length }),
        ...(typeof parallel_requests === 'number' &&
          parallel_requests > 0 && { requested_concurrent_requests: parallel_requests }),
      }
    },
    execute: (exe, args, { cwd, env, signal, modelId, build }) =>
      processJournal.runPreparation(modelId, build, { exe, args, cwd, env }, signal),
    authorize: async (descriptor, file, path) => {
      const { owner } = descriptor
      if (file.group === 'draft' || file.group === 'adapter') return
      if (descriptor.reservation_id) {
        const generation = maintenance.reservation(descriptor.reservation_id, owner)
        const expected = join(generation, file.relative_path)
        if (
          within(generation, expected) &&
          expected === path &&
          resolve(file.local_path!) === expected &&
          !file.relative_path.split('/').some((part) => part.toLowerCase() === MODEL_YML)
        )
          return
        throw new AtomicCoreError('INVALID_ARGUMENT', 'The Splash source is outside the reserved generation.')
      }
      if (owner.provider === 'external') return
      const registry = options.registry(owner.provider)
      const model = await registry?.find(owner.model_id)
      if (!model || !within(await realpath(model.dir), path)) {
        const resolved = model && registry?.resolvePaths(model.yml)
        const paths = resolved ? [resolved.modelPath, resolved.mmprojPath] : []
        const fromLegacy = await Promise.all(
          paths.map((entry) => (entry ? realpath(entry).catch(() => undefined) : undefined))
        )
        if (!fromLegacy.includes(path))
          throw new AtomicCoreError(
            'INVALID_ARGUMENT',
            'The claimed Splash source is outside the owner’s registered files.'
          )
      }
    },
  })
  const operations = await SplashOperations.open(privateRoot, {
    emit,
    groupsCandidates: (id) => maintenance.get(id).action === 'replace',
    publicationLock: fileAccess,
    async beforePublish(binding, request) {
      await guard(binding.descriptor)
      if (request.rebind_from === undefined) return
      const previous = operations.binding(binding.model_id, binding.variant_id, binding.owner)
      if (previous && runtime.holdsBinding(previous))
        throw new AtomicCoreError('BACKEND_IN_USE', 'Unload the existing Splash session before rebinding it.')
    },
    async run(request, preparing, signal) {
      await fileAccess.run(() => guard(request.descriptor))
      await lock.run(async () => {
        signal.throwIfAborted()
        const build = await options.build()
        if (!build)
          throw new AtomicCoreError('UNSUPPORTED_BACKEND', 'Install a compatible Splash build first.')
        preparationBuilds.set(request.request_id, build.dir)
      })
      try {
        return await preparation.prepare(request, preparing, signal)
      } finally {
        preparationBuilds.delete(request.request_id)
      }
    },
  })
  const runtime: SplashRuntime = new SplashRuntime({
    ...options,
    lock,
    processJournal,
    binding: (id, variant, owner) => operations.launchBinding(id, variant, owner),
    stopPreparations: () => operations.shutdown(),
    prepBuilds: () => [
      ...preparationBuilds.values(),
      ...maintenance.heldCandidateOperations().flatMap((id) => {
        const candidate = operations.candidate(id)
        return candidate ? [join(paths.backendsDir, candidate.release_id, 'macos-arm64')] : []
      }),
    ],
    validate: async (binding, build, signal) => {
      await fileAccess.run(() => guard(binding.descriptor))
      return preparation.validate(binding, build, signal)
    },
  })

  async function firstOwnerDir(owner: SplashOwnerKey) {
    const registry = options.registry(owner.provider)
    if (!registry) throw installConflict('The Splash owner has no local model registry.')
    const models = join(data, relative(layout.root, registry.modelsDir))
    const dir = modelDirFromId(models, owner.model_id)
    if (
      !within(models, dir) ||
      !owner.model_id.split('/').every((part) => /^[\w][\w.-]*$/.test(part) && !part.endsWith('.')) ||
      (await canonicalizeExistingPrefix(dir)) !== dir
    )
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid or redirected Splash owner directory.')
    return { dir, models }
  }

  async function registryPaths(provider: string, modelId: string) {
    const registry = options.registry(provider)
    const model = await registry?.find(modelId)
    if (!registry || !model) return null
    const { modelPath, mmprojPath } = registry.resolvePaths(model.yml)
    return { dir: model.dir, files: [model.dir, modelPath, ...(mmprojPath ? [mmprojPath] : [])] }
  }

  async function inspectLegacyWrite(destinations: string[]) {
    const requested = await resources(
      destinations.flatMap((path) =>
        basename(path).toLowerCase() === MODEL_YML ? [path, dirname(path)] : [path]
      )
    )
    maintenance.assertAvailable(requested)
    const privateSources = await resources([join(paths.root, 'auxiliary'), join(paths.root, 'transfers')])
    if (requested.some((path) => privateSources.some((source) => legacyWriteOverlaps(path, source)))) {
      throw new AtomicCoreError(
        'BACKEND_IN_USE',
        'Splash manages the lifetime of its transfers and shared drafts.'
      )
    }
    return inspectSourceWrite(requested, false)
  }

  async function inspectSourceWrite(requested: SplashResource[], draft: boolean) {
    await processJournal.pruneExited()
    const activeDescriptors = operations.retainedDescriptors()
    for (const { modelId, kind } of processJournal.holds()) {
      if (!draft && kind !== 'preparation') continue
      const plausible = operations.sourceDescriptors(modelId)
      if (draft && !plausible.length)
        throw new AtomicCoreError('BACKEND_IN_USE', 'A recovered Splash process may still use the draft.')
      activeDescriptors.push(...plausible)
    }
    const conflicts = (sources: SplashResource[]) =>
      requested.some((path) => sources.some((source) => legacyWriteOverlaps(path, source)))
    for (const descriptor of activeDescriptors) {
      const { provider, model_id } = descriptor.owner
      const registry = await registryPaths(provider, model_id)
      if (conflicts(await resources([...pathsOf(descriptor), ...(registry?.files ?? [])]))) {
        throw new AtomicCoreError(
          'BACKEND_IN_USE',
          `Splash variant ${descriptor.variant_id} uses these files or their model record. Detach it in Model Hub before changing the source.`
        )
      }
    }
    if (draft) {
      for (const reader of [...options.sessions(), ...readers.values()]) {
        const registry = await registryPaths(reader.provider, reader.modelId)
        const paths = [...(registry?.files ?? []), ...(reader.path ? [reader.path] : [])]
        if (conflicts(await resources(paths)))
          throw new AtomicCoreError('BACKEND_IN_USE', 'A running model uses the Splash draft.')
      }
    }
    return requested
  }

  async function ownerState(owner: SplashOwnerKey, request?: SplashMaintenanceRequest) {
    const exact = operations
      .localBindings()
      .filter(
        ({ owner: value, model_id, variant_id }) =>
          (request ? usesOwner(request, value) : ownerKey(value) === ownerKey(owner)) &&
          (request?.action !== 'detach' ||
            (request.binding.model_id === model_id && request.binding.variant_id === variant_id))
      )
    if (request?.action === 'detach' || owner.provider === 'external') {
      const first = exact[0]
      return {
        exact,
        version: first?.fingerprint ?? null,
        scope: await resources(exact.flatMap(({ descriptor }) => pathsOf(descriptor))),
      }
    }
    const model = await registryPaths(owner.provider, owner.model_id)
    if (!model) return { exact, version: null, scope: [] as SplashResource[] }
    const version = createHash('sha256')
      .update(await readFile(join(model.dir, 'model.yml')))
      .digest('hex')
    const ownedPaths = exact.flatMap(({ descriptor }) =>
      descriptor.files.flatMap((file) =>
        (file.group === 'target' || file.group === 'vision') && file.local_path ? [file.local_path] : []
      )
    )
    return { exact, version, scope: await resources([...model.files, ...ownedPaths]) }
  }

  function replacementDescriptors(primary: SplashLocalBinding, dependencies: SplashBinding[]) {
    const dependents = dependencies.filter((previous) => !sameBinding(previous, primary))
    if (dependents.length === 0) return []
    const { family, format, quant, reservation_id } = primary.descriptor
    if (!reservation_id) throw installConflict('Splash needs a reserved generation for group replacement.')
    const before = dependencies.find((previous) => sameBinding(previous, primary))
    const base = before && operations.binding(before.model_id, before.variant_id, before.owner)
    if (!base || base.fingerprint !== before?.fingerprint || dependents.length > 255)
      throw installConflict('Splash needs the exact original variant to plan a group replacement.')
    const oldFiles = new Map(
      base.descriptor.files.filter(isOwnedInput).map((file) => [inputSlot(file), file])
    )
    const newFiles = new Map(
      primary.descriptor.files.filter(isOwnedInput).map((file) => [inputSlot(file), file])
    )
    if (oldFiles.size !== newFiles.size || [...oldFiles.keys()].some((slot) => !newFiles.has(slot)))
      throw installConflict('The new target layout cannot be shared by the affected Splash variants.')

    return dependents.map((previous): SplashVariantDescriptor => {
      const current = operations.binding(previous.model_id, previous.variant_id, previous.owner)
      if (
        !current ||
        current.fingerprint !== previous.fingerprint ||
        current.owner.provider === 'external' ||
        current.descriptor.format !== base.descriptor.format ||
        current.descriptor.family !== base.descriptor.family ||
        current.descriptor.quant !== base.descriptor.quant
      )
        throw installConflict('A dependent Splash variant belongs to a different source or owner.')
      const files = current.descriptor.files.map((file) => {
        if (!isOwnedInput(file)) return file
        const slot = inputSlot(file)
        const old = oldFiles.get(slot)
        const next = newFiles.get(slot)
        if (
          !old ||
          !next ||
          old.local_path !== file.local_path ||
          old.sha256 !== file.sha256 ||
          old.size !== file.size
        )
          throw installConflict('A dependent Splash variant uses different target files.')
        return next
      })
      return { ...current.descriptor, family, format, quant, reservation_id, files }
    })
  }

  const markerVersion = (bytes: string | Buffer) => createHash('sha256').update(bytes).digest('hex')

  async function registryRecord(owner: SplashOwnerKey) {
    const { dir } = await firstOwnerDir(owner)
    const marker = join(dir, MODEL_YML)
    const info = await ifPresent(lstat(marker))
    if (!info?.isFile() || info.size > 64 * 1024)
      throw installConflict('A Splash replacement record is missing, redirected, or too large.')
    const bytes = await readFile(marker)
    if (bytes.length > 64 * 1024) throw installConflict('A Splash replacement record is too large.')
    return { dir, marker, bytes, text: bytes.toString('utf8'), registry: options.registry(owner.provider)! }
  }

  type RegistryPlan = SplashReplacementRegistry & Awaited<ReturnType<typeof registryRecord>>

  async function secondaryRegistries(owner: SplashOwnerKey, dependencies: SplashBinding[]) {
    const { dir } = await firstOwnerDir(owner)
    const seen = new Set([dir])
    const plans: RegistryPlan[] = []
    for (const binding of dependencies) {
      if (sharesSplashRegistry(owner, binding.owner)) continue
      if (binding.owner.provider === 'external')
        throw installConflict('An external Splash variant still uses these files.')
      const secondary = await firstOwnerDir(binding.owner)
      if (seen.has(secondary.dir)) continue
      const record = await registryRecord(binding.owner)
      seen.add(record.dir)
      plans.push({ ...record, owner: binding.owner, expected_version: markerVersion(record.bytes) })
    }
    return plans
  }

  function registrySources(registry: ModelRegistry, bytes: string) {
    try {
      return registry.resolvePaths(parseModelYml(bytes))
    } catch {
      throw installConflict('Invalid model.yml for the Splash generation.')
    }
  }

  function markerFiles(descriptor: SplashVariantDescriptor) {
    return {
      modelPath: descriptor.files.find(({ group, role }) => group === 'target' && role === 'weight')
        ?.local_path,
      mmprojPath: descriptor.files.find(({ group, role }) => group === 'vision' && role === 'projector')
        ?.local_path,
    }
  }

  function describesFiles(
    proposed: ReturnType<ModelRegistry['resolvePaths']>,
    expected: ReturnType<typeof markerFiles>
  ) {
    return proposed.modelPath === expected.modelPath && proposed.mmprojPath === expected.mmprojPath
  }

  function stableMarkerFields(bytes: string) {
    const {
      model_path: _modelPath,
      mmproj_path: _projectorPath,
      size_bytes: _size,
      model_size_bytes: _modelSize,
      ...fields
    } = parseModelYml(bytes)
    return fields
  }

  async function replacementPlan(primary: SplashLocalBinding, dependencies: SplashBinding[]) {
    const descriptors = replacementDescriptors(primary, dependencies)
    const plans = await secondaryRegistries(primary.owner, dependencies)
    if (!plans.length) return { descriptors, plans }
    const before = dependencies.find((previous) => sameBinding(previous, primary))!
    const previous = operations.binding(before.model_id, before.variant_id, before.owner)!
    const oldFiles = markerFiles(previous.descriptor)
    const newFiles = markerFiles(primary.descriptor)
    // An ordinary registry record can refer to an outside weight and projector only.
    if (
      primary.descriptor.files.some(
        (file) =>
          isOwnedInput(file) &&
          file.local_path !== newFiles.modelPath &&
          file.local_path !== newFiles.mmprojPath
      )
    )
      throw installConflict('These Splash source files cannot be represented in several registry records.')
    const otherBindings = operations
      .localBindings()
      .filter((binding) => !dependencies.some((previous) => sameBinding(previous, binding)))
    const otherDirectories = new Set(
      otherBindings.flatMap(({ owner }) =>
        ownerDirectory(owner.provider, owner.model_id).map((dir) => join(data, relative(layout.root, dir)))
      )
    )
    for (const plan of plans) {
      if (
        !describesFiles(registrySources(plan.registry, plan.text), oldFiles) ||
        otherDirectories.has(plan.dir)
      )
        throw installConflict('A secondary Splash record has different sources or an unrelated variant.')
    }
    return { descriptors, plans }
  }

  const maintenance: SplashMaintenanceService = await SplashMaintenanceService.open(
    join(privateRoot, 'maintenance.json'),
    {
      lock: fileAccess,
      async reserveGeneration(owner, id, abandoned, replacing) {
        const { dir, models } = await firstOwnerDir(owner)
        const generation = join(dir, '.atomic-splash-' + id)
        if (replacing) {
          if (!(await ifPresent(lstat(join(dir, MODEL_YML))))?.isFile())
            throw installConflict('The Splash owner record is missing or redirected.')
          if (await ifPresent(lstat(generation)))
            throw installConflict('The new Splash generation is occupied.')
          return generation
        }
        for (let ancestor = dirname(dir); within(models, ancestor); ancestor = dirname(ancestor)) {
          if (await ifPresent(lstat(join(ancestor, MODEL_YML))))
            throw installConflict('The Splash owner directory belongs to another model.')
        }
        const entries = (await ifPresent(readdir(dir, { withFileTypes: true }))) ?? []
        if (entries.some((entry) => !entry.isDirectory() || !abandoned.includes(join(dir, entry.name))))
          throw installConflict('The first Splash owner directory contains unrecognized files.')
        return generation
      },
      async discardInstall(id) {
        await processJournal.pruneExited()
        if (
          processJournal
            .holds()
            .some(
              ({ modelId, kind }) =>
                kind === 'preparation' &&
                operations.sourceDescriptors(modelId).some(({ reservation_id }) => reservation_id === id)
            )
        )
          throw new AtomicCoreError(
            'BACKEND_IN_USE',
            'The reserved Splash generation is still being prepared.'
          )
        for (const binding of await operations.discardReservation(id)) {
          if (!operations.references(binding.fingerprint)) await preparation.cleanup(binding)
        }
      },
      executorStart: processStartId,
      executorState: ({ pid, startId }) => verifyProcessIdentity(pid, startId),
      hasApplied: (id) => operations.hasAppliedMaintenance(id),
      async checkReplacementOwners(owner, dependencies) {
        await secondaryRegistries(owner, dependencies)
      },
      async verifyRegistries(updates, decision) {
        for (const update of updates) {
          const record = await registryRecord(update.owner)
          const expected = decision === 'commit' ? markerVersion(update.model_yml) : update.expected_version
          if (markerVersion(record.bytes) !== expected)
            throw installConflict('A secondary Splash record has not converged to the recorded decision.')
        }
      },
      async inspect(request) {
        if (request.action === 'install') {
          const { dir } = await firstOwnerDir(request.owner)
          const marker = join(dir, MODEL_YML)
          const info = await ifPresent(lstat(marker))
          if (info && !info.isFile()) throw installConflict('The Splash model.yml is redirected.')
          const version = info
            ? createHash('sha256')
                .update(await readFile(marker))
                .digest('hex')
            : null
          const scope = [{ path: dir }]
          await legacyWrites.assertAvailable(await resources([dir]))
          return { version, resources: scope, dependencies: [] }
        }
        await legacyWrites.assertAvailable(
          await resources(ownerDirectory(request.owner.provider, request.owner.model_id))
        )
        const { exact, version, scope } = await ownerState(request.owner, request)
        await legacyWrites.assertAvailable(scope)
        const local =
          request.action === 'detach'
            ? exact
            : (
                await Promise.all(
                  operations.localBindings().map(async (binding) => ({
                    binding,
                    hit:
                      usesOwner(request, binding.owner) ||
                      overlap(scope, await resources(pathsOf(binding.descriptor))),
                  }))
                )
              ).flatMap(({ binding, hit }) => (hit ? [binding] : []))
        const dependencies = local.map(
          ({ model_id, variant_id, owner, fingerprint, release_id, draft_key }) => ({
            model_id,
            variant_id,
            owner,
            fingerprint,
            release_id,
            ...(draft_key && { draft_key }),
          })
        )
        const registries =
          request.action === 'replace' && request.candidate_operation_id === undefined
            ? await secondaryRegistries(request.owner, dependencies)
            : []
        const fullScope = await resources([
          ...scope.map(({ path }) => path),
          ...registries.flatMap(({ dir, marker }) => [dir, marker]),
        ])
        await legacyWrites.assertAvailable(fullScope)
        return { version, resources: fullScope, dependencies }
      },
      async candidate(request, dependencies) {
        const binding = operations.candidate(request.candidate_operation_id)
        if (
          !binding ||
          !isDeepStrictEqual(binding.owner, request.owner) ||
          binding.descriptor.reservation_id !== request.reservation_id
        )
          return undefined
        const prepared = [binding]
        if (!request.reservation_id && dependencies.some((previous) => !sameBinding(previous, binding)))
          throw installConflict('Reserve a generation to replace all affected Splash variants.')
        if (request.reservation_id) {
          const { descriptors: planned, plans } = await replacementPlan(binding, dependencies)
          const ids = request.additional_candidate_operation_ids ?? []
          if (ids.length !== planned.length)
            throw installConflict('Every affected Splash variant needs a verified replacement.')
          for (const [index, id] of ids.entries()) {
            const dependent = operations.candidate(id)
            if (!dependent || !isDeepStrictEqual(dependent.descriptor, planned[index]))
              throw installConflict('A prepared Splash variant disagrees with the replacement plan.')
            prepared.push(dependent)
          }
          const expected = markerFiles(binding.descriptor)
          const registry = options.registry(request.owner.provider)!
          if (!describesFiles(registrySources(registry, request.model_yml!), expected))
            throw installConflict('The proposed model.yml does not point to the prepared Splash sources.')
          const updates = request.secondary_registry_updates ?? []
          if (updates.length !== plans.length)
            throw installConflict('Every affected Splash registry needs a staged model.yml.')
          for (const [index, plan] of plans.entries()) {
            const update = updates[index]!
            if (
              !isDeepStrictEqual(plan.owner, update.owner) ||
              plan.expected_version !== update.expected_version ||
              !describesFiles(registrySources(plan.registry, update.model_yml), expected) ||
              !isDeepStrictEqual(stableMarkerFields(plan.text), stableMarkerFields(update.model_yml))
            )
              throw installConflict(
                'A staged Splash registry record disagrees with the verified replacement.'
              )
          }
        }
        const build = await options.build()
        if (!build || prepared.some(({ release_id }) => release_id !== build.tag)) return undefined
        const signal = AbortSignal.timeout(20 * 60_000)
        for (const candidate of prepared) await preparation.validate(candidate, build, signal)
        const inputs = await resources(prepared.flatMap(({ descriptor }) => pathsOf(descriptor)))
        await legacyWrites.assertAvailable(inputs)
        return inputs
      },
      async stop(request, affected, scope) {
        const pending = operations.pending()
        for (const operation of pending) {
          if (
            usesOwner(request, operation.descriptor.owner) ||
            overlap(scope, await resources(pathsOf(operation.descriptor)))
          ) {
            const stopped = await operations.cancel(operation.id)
            if (stopped.error?.code === 'GPU_BUSY') return false
          }
        }
        await processJournal.pruneExited()
        for (const hold of processJournal.holds()) {
          if (hold.kind !== 'preparation') continue
          const possible = operations.sourceDescriptors(hold.modelId)
          if (possible.length === 0) return false
          for (const descriptor of possible) {
            if (usesOwner(request, descriptor.owner) || overlap(scope, await resources(pathsOf(descriptor))))
              return false
          }
        }
        const stops = new Map<string, Reader>()
        for (const binding of affected) {
          const modelId = runtime.sessionIdForBinding(binding)
          stops.set('splash\0' + modelId, { provider: 'splash', modelId })
        }
        if (request.action !== 'detach') {
          for (const reader of [...options.sessions(), ...readers.values()]) {
            const registry = await registryPaths(reader.provider, reader.modelId)
            if (
              overlap(
                scope,
                await resources([...(registry?.files ?? []), ...(reader.path ? [reader.path] : [])])
              )
            )
              stops.set(reader.provider + '\0' + reader.modelId, reader)
          }
        }
        for (const { provider, modelId } of stops.values())
          if (!(await options.stop(provider, modelId))) return false
        return true
      },
      async verifyFinish(request, decision, affected, candidateIds) {
        const signal = AbortSignal.timeout(20 * 60_000)
        if (decision === 'commit' && candidateIds.length) {
          const build = await options.build()
          for (const id of candidateIds) {
            const candidate = operations.candidate(id)
            if (!candidate || !build || build.tag !== candidate.release_id)
              throw installConflict('The prepared Splash replacement build is unavailable.')
            await preparation.validate(candidate, build, signal)
          }
        }
        if (decision === 'rollback') {
          for (const previous of affected) {
            const binding = operations.binding(previous.model_id, previous.variant_id, previous.owner)
            if (!binding || binding.fingerprint !== previous.fingerprint)
              throw new AtomicCoreError(
                'SPLASH_OPERATION_CONFLICT',
                'The previous Splash binding has not been restored.'
              )
            await preparation.checkSourceIdentities(binding, signal)
          }
        }
      },
      async apply(id, request, decision, affected, candidateIds) {
        if (decision !== 'commit') return
        const discarded = await operations.applyMaintenance(id, request, affected, candidateIds)
        for (const binding of discarded) {
          if (!operations.references(binding.fingerprint)) await preparation.cleanup(binding)
        }
      },
    }
  )

  return {
    runtime,
    operations,
    maintenance,
    beginLegacyWrite: (raw: unknown) => fileAccess.run(() => legacyWrites.begin(raw, inspectLegacyWrite)),
    beginDraftCleanup(raw: unknown) {
      return fileAccess.run(() => {
        if (
          !raw ||
          typeof raw !== 'object' ||
          Object.keys(raw).length !== 3 ||
          !('id' in raw) ||
          !('pid' in raw) ||
          !('draft_key' in raw) ||
          typeof raw.draft_key !== 'string' ||
          !/^[0-9a-f]{64}$/.test(raw.draft_key)
        )
          throw new AtomicCoreError('INVALID_ARGUMENT', 'Send a valid Splash draft key and executor.')
        const directory = join(data, 'splash', 'auxiliary', raw.draft_key)
        return legacyWrites.begin({ id: raw.id, pid: raw.pid, paths: [directory] }, async () => {
          if ((await canonicalizeExistingPrefix(directory)) !== directory)
            throw installConflict('The shared Splash draft directory is redirected.')
          const requested = await resources([directory])
          maintenance.assertAvailable(requested)
          return inspectSourceWrite(requested, true)
        })
      })
    },
    finishLegacyWrite: (raw: unknown) => fileAccess.run(() => legacyWrites.finish(raw)),
    planReplacement(id: string, raw: unknown) {
      return fileAccess.run(async () => {
        if (
          !raw ||
          typeof raw !== 'object' ||
          !('candidate_operation_id' in raw) ||
          typeof raw.candidate_operation_id !== 'string' ||
          Object.keys(raw).some((key) => !['candidate_operation_id', 'include_registries'].includes(key)) ||
          ('include_registries' in raw && raw.include_registries !== true)
        )
          throw new AtomicCoreError('INVALID_ARGUMENT', 'Send the primary prepared Splash candidate ID.')
        const operation = maintenance.get(id)
        const primary = operations.candidate(raw.candidate_operation_id)
        if (
          operation.action !== 'replace' ||
          operation.phase !== 'reserved' ||
          !primary ||
          primary.descriptor.reservation_id !== id ||
          !isDeepStrictEqual(primary.owner, operation.owner)
        )
          throw installConflict('The Splash replacement reservation or primary candidate is unavailable.')
        const { descriptors, plans } = await replacementPlan(primary, operation.dependencies)
        if ('include_registries' in raw) {
          return {
            descriptors,
            registries: plans.map(({ owner, expected_version }) => ({ owner, expected_version })),
          } satisfies SplashReplacementPlan
        }
        if (plans.length)
          throw installConflict('This Splash replacement requires support for several registry records.')
        return descriptors
      })
    },
    async planRebind(raw: unknown) {
      if (
        !raw ||
        typeof raw !== 'object' ||
        Object.keys(raw).length !== 3 ||
        !('launch_id' in raw) ||
        typeof raw.launch_id !== 'string' ||
        !('fingerprint' in raw) ||
        typeof raw.fingerprint !== 'string' ||
        !('folder' in raw) ||
        typeof raw.folder !== 'string' ||
        !isAbsolute(raw.folder)
      )
        throw new AtomicCoreError(
          'INVALID_ARGUMENT',
          'Select a Splash binding and an absolute source folder.'
        )
      const binding = operations.launchBinding(raw.launch_id)
      if (!binding || binding.owner.provider !== 'external' || binding.fingerprint !== raw.fingerprint)
        throw installConflict('The selected external Splash binding changed.')
      const folder = await realpath(raw.folder)
      const files = await Promise.all(
        binding.descriptor.files.map(async (file) => {
          if (!isOwnedInput(file)) return file
          const local_path = join(folder, file.relative_path)
          if (!within(folder, local_path) || (await canonicalizeExistingPrefix(local_path)) !== local_path)
            throw installConflict('A replacement Splash source is redirected outside the selected folder.')
          return { ...file, local_path }
        })
      )
      const descriptor = { ...binding.descriptor, files }
      const result = await preparation.check(descriptor)
      if (result.missing_roles.length || result.compatibility === 'incompatible')
        throw new AtomicCoreError(
          'MODEL_ENGINE_INCOMPATIBLE',
          result.reasons.join(' ') || 'The selected folder does not contain all pinned Splash files.'
        )
      return { descriptor, rebind_from: binding.fingerprint }
    },
    async check(raw: unknown) {
      if (!raw || typeof raw !== 'object' || Array.isArray(raw))
        throw new AtomicCoreError('INVALID_ARGUMENT', 'Send a Splash descriptor or model_id.')
      const body = raw as Record<string, unknown>
      if (Object.keys(body).length === 1 && Object.hasOwn(body, 'descriptor')) {
        const result = await preparation.check(body.descriptor)
        return { ...result, owner_version: (await ownerState(result.owner)).version }
      }
      if (
        typeof body.model_id === 'string' &&
        Object.keys(body).every((key) => key === 'model_id' || key === 'variant_id' || key === 'owner') &&
        (body.variant_id === undefined || typeof body.variant_id === 'string')
      ) {
        const binding = operations.binding(
          body.model_id,
          body.variant_id,
          body.owner === undefined ? undefined : parseSplashOwner(body.owner)
        )
        if (!binding) throw new AtomicCoreError('MODEL_NOT_FOUND', 'Splash binding was not found.')
        const result = await preparation.checkBinding(binding)
        const facts = runtime.capabilities(binding.model_id, binding.variant_id, binding.owner)
        if (facts) {
          result.memory = {
            source: 'splash-status',
            max_context_tokens: facts.contextLength,
            ...(facts.contextBound && { limiting_factor: facts.contextBound }),
            ...(facts.metalBytes && { metal_allocated_bytes: facts.metalBytes }),
            ...(facts.parallelRequests && { concurrent_requests: facts.parallelRequests }),
          }
        }
        return {
          ...result,
          owner_version:
            binding.owner.provider === 'external'
              ? binding.fingerprint
              : (await ownerState(result.owner)).version,
        }
      }
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Send a Splash descriptor or model_id.')
    },
    guardMutation(provider: LocalProviderId, modelId: string, dir: string, mutate: () => Promise<void>) {
      return fileAccess.run(async () => {
        await legacyWrites.assertAvailable(await resources([dir]))
        const previous = await registryPaths(provider, modelId)
        const requested = await inspectLegacyWrite([dir, ...(previous?.files ?? [])])
        await legacyWrites.assertAvailable(requested)
        await mutate()
      })
    },
    guardLoad(provider: LocalProviderId, modelId: string) {
      return fileAccess.run(async () => {
        const directory = await resources(ownerDirectory(provider, modelId))
        maintenance.assertReadable(directory, [])
        await legacyWrites.assertAvailable(directory)
        const model = await registryPaths(provider, modelId)
        if (model) {
          const inputs = await resources(model.files)
          maintenance.assertReadable(
            inputs,
            inputs.filter(({ path }) => path !== model.dir)
          )
          await legacyWrites.assertAvailable(inputs)
        }
        const id = Symbol(modelId)
        readers.set(id, { provider, modelId })
        return () => {
          readers.delete(id)
        }
      })
    },
  }
}
