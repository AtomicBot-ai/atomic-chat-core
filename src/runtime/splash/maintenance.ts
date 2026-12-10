import { createHash, randomUUID } from 'node:crypto'
import { lstat, open, readFile, rename, rm } from 'node:fs/promises'
import { isAbsolute, relative, sep } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { AtomicCoreError } from '../../contracts/index.js'
import type {
  SplashBinding,
  SplashInstallStage,
  SplashMaintenance,
  SplashMaintenanceAuthorization,
  SplashMaintenanceRequest,
  SplashOwnerKey,
  SplashRegistryUpdate,
} from '../../contracts/index.js'
import { FifoLock } from '../shared/index.js'
import { parseSplashOwner, sharesSplashRegistry } from './descriptor.js'

export interface SplashResource {
  path: string
  identity?: string
  stamp?: string
}

interface Inspection {
  version: string | null
  resources: SplashResource[]
  ownerResources?: SplashResource[]
  dependencies: SplashBinding[]
}

interface Executor {
  pid: number
  startId: string
}

interface Entry {
  request: SplashMaintenanceRequest
  state: SplashMaintenance
  original: Inspection
  confirmedRevision?: number
  permit?: string
  executor?: Executor
  staged?: SplashInstallStage
}

interface Candidate {
  owner: SplashOwnerKey
  candidate_operation_id: string
  additional_candidate_operation_ids?: string[]
  reservation_id?: string
  model_yml?: string
  secondary_registry_updates?: SplashRegistryUpdate[]
}

interface Options {
  inspect(request: SplashMaintenanceRequest): Promise<Inspection>
  stop(
    request: SplashMaintenanceRequest,
    affected: SplashBinding[],
    resources: SplashResource[]
  ): Promise<boolean>
  apply(
    id: string,
    request: SplashMaintenanceRequest,
    decision: 'commit' | 'rollback',
    affected: SplashBinding[],
    candidateIds: string[]
  ): Promise<void>
  hasApplied?(id: string): boolean
  checkReplacementOwners?(owner: SplashOwnerKey, dependencies: SplashBinding[]): Promise<void>
  verifyRegistries?(updates: SplashRegistryUpdate[], decision: 'commit' | 'rollback'): Promise<void>
  verifyFinish?(
    request: SplashMaintenanceRequest,
    decision: 'commit' | 'rollback',
    affected: SplashBinding[],
    candidateIds: string[]
  ): Promise<void>
  executorStart?(pid: number): Promise<string | undefined>
  executorState?(executor: Executor): Promise<'match' | 'dead' | 'mismatch' | 'unknown'>
  lock?: FifoLock
  candidate?(candidate: Candidate, dependencies: SplashBinding[]): Promise<SplashResource[] | undefined>
  reserveGeneration?(
    owner: SplashOwnerKey,
    id: string,
    abandoned: string[],
    replacing: boolean
  ): Promise<string>
  discardInstall?(reservationId: string): Promise<void>
}

const busy = () =>
  new AtomicCoreError('BACKEND_IN_USE', 'Splash source files are being prepared or maintained.')
const conflict = (message: string) => new AtomicCoreError('SPLASH_OPERATION_CONFLICT', message)
const reservesGeneration = (request: SplashMaintenanceRequest) =>
  request.action === 'install' ||
  (request.action === 'replace' && request.candidate_operation_id === undefined)
const active = (row: Entry) =>
  reservesGeneration(row.request)
    ? row.state.phase !== 'finished'
    : ['stopping', 'authorized', 'decided'].includes(row.state.phase)

const expectedVersion = (request: SplashMaintenanceRequest) => request.expected_version ?? null

function candidateOf(row: Entry): Candidate | undefined {
  const { request, staged, state } = row
  if (staged) return { ...staged, owner: request.owner, reservation_id: state.operation_id }
  if (request.action === 'replace' && request.candidate_operation_id !== undefined)
    return { owner: request.owner, candidate_operation_id: request.candidate_operation_id }
}

const candidateIds = (candidate?: Candidate): string[] =>
  candidate ? [candidate.candidate_operation_id, ...(candidate.additional_candidate_operation_ids ?? [])] : []

function installStageOf(raw: unknown): SplashInstallStage {
  const {
    candidate_operation_id,
    additional_candidate_operation_ids: additional,
    model_yml,
    secondary_registry_updates: secondary,
  } = body(
    raw,
    ['candidate_operation_id', 'model_yml'],
    ['additional_candidate_operation_ids', 'secondary_registry_updates']
  )
  if (
    !token(candidate_operation_id) ||
    (additional !== undefined &&
      (!Array.isArray(additional) ||
        additional.length > 255 ||
        !additional.every(token) ||
        new Set([candidate_operation_id, ...additional]).size !== additional.length + 1)) ||
    !markerBytes(model_yml) ||
    (secondary !== undefined && (!Array.isArray(secondary) || secondary.length > 255))
  )
    throw new AtomicCoreError('INVALID_ARGUMENT', 'Splash needs the prepared candidate and its model.yml.')
  const updates = Array.isArray(secondary)
    ? secondary.map((raw): SplashRegistryUpdate => {
        const { owner, expected_version, model_yml } = body(raw, ['owner', 'expected_version', 'model_yml'])
        if (
          typeof expected_version !== 'string' ||
          !/^[a-f0-9]{64}$/.test(expected_version) ||
          !markerBytes(model_yml)
        )
          throw new AtomicCoreError(
            'INVALID_ARGUMENT',
            'Splash needs the previous hash and replacement model.yml.'
          )
        return { owner: parseSplashOwner(owner), expected_version, model_yml }
      })
    : []
  return {
    candidate_operation_id,
    model_yml,
    ...(updates.length ? { secondary_registry_updates: updates } : {}),
    ...(Array.isArray(additional) && additional.length
      ? { additional_candidate_operation_ids: additional as string[] }
      : {}),
  }
}
const markerBytes = (value: unknown): value is string =>
  typeof value === 'string' && value.length > 0 && Buffer.byteLength(value) <= 64 * 1024

const token = (value: unknown): value is string =>
  typeof value === 'string' &&
  value.length > 0 &&
  value.length <= 256 &&
  ![...value].some((char) => char.charCodeAt(0) < 32)

const processId = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value > 1

function body(raw: unknown, keys: string[], optional: string[] = []) {
  if (
    raw === null ||
    typeof raw !== 'object' ||
    Array.isArray(raw) ||
    !keys.every((key) => Object.hasOwn(raw, key)) ||
    !Object.keys(raw).every((key) => keys.includes(key) || optional.includes(key))
  )
    throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid Splash maintenance request.')
  return raw as Record<string, unknown>
}

function requestOf(raw: unknown): SplashMaintenanceRequest {
  const action = (raw as { action?: unknown } | null)?.action
  const replacing =
    action === 'replace' && ('candidate_operation_id' in Object(raw) || 'candidate_version' in Object(raw))
  const detach = action === 'detach'
  const installing = action === 'install'
  const value = body(raw, [
    'request_id',
    'action',
    'owner',
    ...(installing ? [] : ['expected_version']),
    ...(replacing ? ['candidate_operation_id', 'candidate_version'] : []),
    ...(detach ? ['binding'] : []),
  ])
  if (
    !token(value.request_id) ||
    (!installing && !token(value.expected_version)) ||
    !['detach', 'remove', 'replace', 'install'].includes(value.action as string) ||
    (replacing && (!token(value.candidate_operation_id) || !token(value.candidate_version)))
  )
    throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid Splash maintenance identity.')
  if (detach) {
    const binding = body(value.binding, ['model_id', 'variant_id'])
    if (!token(binding.model_id) || !token(binding.variant_id))
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Detach needs the exact Splash variant.')
  }
  const owner = parseSplashOwner(value.owner)
  if (owner.provider === 'external' && value.action !== 'detach')
    throw new AtomicCoreError('INVALID_ARGUMENT', 'Only detach is permitted for an external Splash source.')
  return { ...value, owner } as SplashMaintenanceRequest
}

function contains(parent: string, child: string) {
  const part = relative(parent, child)
  return part === '' || (part !== '..' && !part.startsWith('..' + sep) && !isAbsolute(part))
}

export const splashResourcesOverlap = (a: SplashResource, b: SplashResource) =>
  (a.identity !== undefined && a.identity === b.identity) ||
  contains(a.path, b.path) ||
  contains(b.path, a.path)

export class SplashMaintenanceService {
  private journal: Entry[] = []
  private readonly serial: FifoLock

  private constructor(
    private readonly file: string,
    private readonly options: Options
  ) {
    this.serial = options.lock ?? new FifoLock()
  }

  static async open(file: string, options: Options) {
    const service = new SplashMaintenanceService(file, options)
    try {
      if (!(await lstat(file)).isFile()) throw new Error('Invalid maintenance journal path')
      const data: unknown = JSON.parse(await readFile(file, 'utf8'))
      if (!Array.isArray(data)) throw new Error('Invalid Splash maintenance journal')
      service.journal = data as Entry[]
      let changed = false
      for (const row of service.journal) {
        const { state, original, request } = row
        requestOf(request)
        if (
          !state ||
          !Array.isArray(original?.resources) ||
          !Array.isArray(state.dependencies) ||
          state.request_id !== request.request_id ||
          !Number.isSafeInteger(state.revision) ||
          !['reserved', 'awaiting-confirmation', 'stopping', 'authorized', 'decided', 'finished'].includes(
            state.phase
          ) ||
          (reservesGeneration(request) &&
            (typeof state.generation_path !== 'string' || !isAbsolute(state.generation_path)))
        )
          throw new Error('Invalid Splash maintenance state')
        if (row.staged !== undefined) installStageOf(row.staged)
        if (state.phase === 'stopping' && reservesGeneration(request)) {
          state.revision++
          state.phase = 'awaiting-confirmation'
          changed = true
        } else if (state.phase === 'stopping' || state.phase === 'authorized') {
          state.revision++
          state.decision = 'rollback'
          state.phase = row.permit ? 'decided' : 'finished'
          changed = true
        }
      }
      if (changed) await service.persist(service.journal)
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT')
        throw new AtomicCoreError('IO_ERROR', 'Cannot recover Splash maintenance decisions.')
    }
    return service
  }

  list(): SplashMaintenance[] {
    return structuredClone(this.journal.map(({ state }) => state))
  }

  heldCandidateOperations(): string[] {
    return this.journal.flatMap((row) => {
      const candidate = active(row) ? candidateOf(row) : undefined
      return candidateIds(candidate)
    })
  }

  get(id: string): SplashMaintenance {
    return structuredClone(this.find(this.journal, id).state)
  }

  reservation(id: string, owner: SplashOwnerKey): string {
    const row = this.journal.find(({ state }) => state.operation_id === id)
    if (
      !row ||
      !reservesGeneration(row.request) ||
      !active(row) ||
      (!isDeepStrictEqual(row.request.owner, owner) &&
        !(
          row.request.action === 'replace' &&
          (sharesSplashRegistry(row.request.owner, owner) || this.options.checkReplacementOwners) &&
          row.state.dependencies.some((binding) => isDeepStrictEqual(binding.owner, owner))
        ))
    )
      throw conflict('Splash generation reservation is unavailable for this owner.')
    return row.state.generation_path!
  }

  assertReadable(
    resources: SplashResource[],
    sources: SplashResource[],
    owner?: SplashOwnerKey,
    except?: string
  ) {
    this.assertAvailable(resources, owner, except, sources)
  }

  assertAvailable(
    resources: SplashResource[],
    owner?: SplashOwnerKey,
    except?: string,
    read?: SplashResource[]
  ) {
    const firstInstall = this.journal.some(
      ({ state, request }) => state.operation_id === except && request.action === 'install'
    )
    const overlaps = this.journal.some((row) => {
      if (!active(row) || row.state.operation_id === except) return false
      const { phase, generation_path } = row.state
      if (
        read &&
        row.request.action === 'replace' &&
        generation_path &&
        (phase === 'reserved' || phase === 'awaiting-confirmation')
      ) {
        const generation = generation_path.normalize('NFD').toLowerCase()
        return read.some(({ path }) => contains(generation, path.normalize('NFD').toLowerCase()))
      }
      if (owner && isDeepStrictEqual(owner, row.request.owner)) return true
      const affected =
        (firstInstall && row.request.action === 'install') ||
        (read && row.request.action === 'replace' && generation_path)
          ? (row.original.ownerResources ?? row.original.resources)
          : row.original.resources
      return resources.some((source) =>
        affected.some(
          (target) =>
            splashResourcesOverlap(source, target) ||
            (reservesGeneration(row.request) &&
              splashResourcesOverlap(
                { path: source.path.normalize('NFD').toLowerCase() },
                { path: target.path.normalize('NFD').toLowerCase() }
              ))
        )
      )
    })
    if (overlaps) throw busy()
  }

  begin(raw: unknown): Promise<SplashMaintenance> {
    const request = requestOf(raw)
    return this.serial.run(async () => {
      const previous = this.journal.find((row) => row.state.request_id === request.request_id)
      if (previous) {
        if (!isDeepStrictEqual(previous.request, request))
          throw conflict('Splash maintenance request ID was reused.')
        return structuredClone(previous.state)
      }
      const original = await this.inspect(
        request,
        request.action === 'replace' && request.candidate_operation_id
          ? { owner: request.owner, candidate_operation_id: request.candidate_operation_id }
          : undefined
      )
      this.assertAvailable(original.resources, request.owner)
      if (original.version !== expectedVersion(request)) throw conflict('Splash source version changed.')
      if (request.action === 'replace' && reservesGeneration(request)) {
        if (this.options.checkReplacementOwners) {
          await this.options.checkReplacementOwners(request.owner, original.dependencies)
        } else if (
          original.dependencies.some((binding) => !sharesSplashRegistry(request.owner, binding.owner))
        ) {
          throw conflict('A dependent Splash variant belongs to a different source owner.')
        }
      }

      const id = randomUUID()
      const abandoned =
        request.action === 'install'
          ? this.journal.flatMap(({ state, request: prior }) =>
              prior.action === 'install' &&
              isDeepStrictEqual(request.owner, prior.owner) &&
              state.phase === 'finished' &&
              state.decision === 'rollback' &&
              state.generation_path
                ? [state.generation_path]
                : []
            )
          : []
      const generation = reservesGeneration(request)
        ? await this.options.reserveGeneration?.(request.owner, id, abandoned, request.action === 'replace')
        : undefined
      if (reservesGeneration(request) && !generation)
        throw conflict('Splash generation reservations are unavailable.')
      const state: SplashMaintenance = {
        operation_id: id,
        request_id: request.request_id,
        revision: 1,
        owner: request.owner,
        action: request.action,
        dependencies: original.dependencies,
        phase: generation ? 'reserved' : 'awaiting-confirmation',
        decision: null,
        ...(generation && { generation_path: generation }),
      }
      await this.persist([...this.journal, { request, original, state }])
      return structuredClone(state)
    })
  }

  stageInstall(id: string, raw: unknown): Promise<SplashMaintenance> {
    const staged = installStageOf(raw)
    return this.serial.run(async () => {
      const row = this.find(this.journal, id)
      if (!reservesGeneration(row.request)) throw conflict('This operation has no generation reservation.')
      if (
        row.request.action !== 'replace' &&
        (staged.additional_candidate_operation_ids?.length || staged.secondary_registry_updates?.length)
      )
        throw conflict('Only a replacement can stage several Splash variants.')
      if (isDeepStrictEqual(row.staged, staged)) return structuredClone(row.state)
      if (row.state.phase !== 'reserved') throw conflict('Splash generation staging is stale.')
      const candidate = { ...staged, owner: row.request.owner, reservation_id: id }
      const current = await this.inspect(row.request, candidate)
      this.assertAvailable(current.resources, row.request.owner, id)
      if (current.version !== expectedVersion(row.request))
        throw conflict('The Splash owner record changed before staging.')
      return structuredClone(
        (
          await this.update(row, (next) => {
            next.staged = staged
            next.original = current
            next.state.dependencies = current.dependencies
            next.state.phase = 'awaiting-confirmation'
          })
        ).state
      )
    })
  }

  cancelInstall(id: string, raw: unknown): Promise<SplashMaintenance> {
    body(raw, [])
    return this.serial.run(async () => {
      const row = this.find(this.journal, id)
      const sourceRemoval = row.request.action === 'remove'
      if (!sourceRemoval && !reservesGeneration(row.request))
        throw conflict('This operation has no cancellable source removal or generation reservation.')
      if (row.state.phase === 'finished' && row.state.decision === 'rollback')
        return structuredClone(row.state)
      if (!['reserved', 'awaiting-confirmation'].includes(row.state.phase))
        throw conflict('Finish this Splash operation using its recorded decision.')
      if (row.request.action === 'install' && (await this.options.inspect(row.request)).version !== null)
        throw conflict('The first Splash generation already has a published model.yml.')
      if (!sourceRemoval) await this.options.discardInstall?.(id)
      return structuredClone(
        (
          await this.update(row, (next) => {
            next.state.decision = 'rollback'
            next.state.phase = 'finished'
          })
        ).state
      )
    })
  }

  async confirm(id: string, raw: unknown): Promise<SplashMaintenanceAuthorization> {
    const { revision, dependencies, executor_pid, permit } = body(
      raw,
      ['revision', 'dependencies'],
      ['executor_pid', 'permit']
    )
    if (!Number.isSafeInteger(revision) || !Array.isArray(dependencies))
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Confirm the displayed Splash revision and dependencies.')
    const selected = await this.serial.run(async () => {
      const row = this.find(this.journal, id)
      if (
        permit !== undefined &&
        ((!reservesGeneration(row.request) && row.request.action !== 'remove') ||
          typeof permit !== 'string' ||
          !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(permit))
      )
        throw new AtomicCoreError(
          'INVALID_ARGUMENT',
          'Only a reserved Splash generation or a source removal can supply a UUID permit.'
        )
      const executor = await this.executor(row, executor_pid)
      if (
        row.state.phase === 'authorized' &&
        (permit === undefined || permit === row.permit) &&
        isDeepStrictEqual(row.executor, executor) &&
        row.confirmedRevision === revision &&
        isDeepStrictEqual(dependencies, row.state.dependencies)
      )
        return { row, stop: false }
      if (
        row.state.phase !== 'awaiting-confirmation' ||
        row.state.revision !== revision ||
        !isDeepStrictEqual(dependencies, row.state.dependencies)
      )
        throw conflict('The Splash maintenance confirmation is stale.')
      const current = await this.inspect(row.request, candidateOf(row))
      this.assertAvailable(current.resources, row.request.owner, id)
      if (current.version !== expectedVersion(row.request)) throw conflict('Splash source version changed.')
      if (!isDeepStrictEqual(current, row.original)) {
        const refreshed = await this.update(row, (next) => {
          next.state.dependencies = current.dependencies
          next.original = current
        })
        return { row: refreshed, stop: false }
      }
      const stopping = await this.update(row, (next) => {
        next.state.phase = 'stopping'
        if (executor) next.executor = executor
      })
      return { row: stopping, stop: true }
    })
    if (!selected.stop) return this.authorization(selected.row)

    const row = selected.row
    const stopped = await this.options
      .stop(
        row.request,
        row.state.dependencies,
        row.request.action === 'replace'
          ? (row.original.ownerResources ?? row.original.resources)
          : row.original.resources
      )
      .catch(() => false)
    return this.serial.run(async () => {
      if (!stopped) {
        await this.update(row, (next) => {
          next.state.phase = 'awaiting-confirmation'
        })
        throw busy()
      }
      let current: Inspection
      try {
        current = await this.inspect(row.request, candidateOf(row))
      } catch (error) {
        await this.update(row, (next) => {
          next.state.phase = 'awaiting-confirmation'
        })
        throw error
      }
      if (current.version !== expectedVersion(row.request)) {
        await this.update(row, (next) => {
          next.state.phase = 'awaiting-confirmation'
        })
        throw conflict('Splash source version changed while stopping readers.')
      }
      if (!isDeepStrictEqual(current, row.original)) {
        return this.authorization(
          await this.update(row, (next) => {
            next.state.phase = 'awaiting-confirmation'
            next.state.dependencies = current.dependencies
            next.original = current
          })
        )
      }
      return this.authorization(
        await this.update(row, (next) => {
          next.state.phase = 'authorized'
          next.permit = (permit as string | undefined) ?? randomUUID()
          next.confirmedRevision = revision as number
        })
      )
    })
  }

  decide(id: string, raw: unknown): Promise<SplashMaintenance> {
    const { permit, ready } = body(raw, ['permit', 'ready'])
    if (!token(permit) || typeof ready !== 'boolean')
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Splash needs the permit and the owner’s decision.')
    return this.serial.run(async () => {
      const row = this.find(this.journal, id)
      const decision = ready ? 'commit' : 'rollback'
      if (permit !== row.permit) throw conflict('Invalid Splash maintenance permit.')
      if (row.state.decision === decision) return structuredClone(row.state)
      if (row.state.phase !== 'authorized') throw conflict('Splash maintenance already has a decision.')
      if (ready && !isDeepStrictEqual(await this.inspect(row.request, candidateOf(row)), row.original))
        throw conflict('Splash source or dependencies changed before the decision.')
      return structuredClone(
        (
          await this.update(row, (next) => {
            next.state.decision = decision
            next.state.phase = 'decided'
          })
        ).state
      )
    })
  }

  finish(id: string, raw: unknown): Promise<SplashMaintenance> {
    const { permit, executor_pid } = body(raw, ['permit'], ['executor_pid'])
    return this.serial.run(async () => {
      const row = this.find(this.journal, id)
      if (!token(permit) || row.permit !== permit || !row.state.decision)
        throw conflict('Invalid Splash maintenance permit or missing decision.')
      if (row.state.phase === 'finished') return structuredClone(row.state)
      if (row.executor) {
        const verdict = await this.options.executorState?.(row.executor)
        const sameExecutor = executor_pid === row.executor.pid && verdict === 'match'
        if (!sameExecutor && verdict !== 'dead' && verdict !== 'mismatch') throw busy()
      }
      const expected =
        row.state.decision === 'rollback' || row.request.action === 'detach'
          ? expectedVersion(row.request)
          : row.staged
            ? createHash('sha256').update(row.staged.model_yml).digest('hex')
            : row.request.action === 'replace'
              ? row.request.candidate_version
              : null
      const current = await this.options.inspect(row.request)
      const candidates = candidateIds(candidateOf(row))
      const applied = this.options.hasApplied?.(id)
      const detached = applied && row.request.action === 'detach' && row.state.decision === 'commit'
      if (current.version !== expected && !detached)
        throw conflict('Splash source has not converged to the recorded decision.')
      if (row.state.decision === 'rollback') {
        const ownerResources = row.original.ownerResources ?? row.original.resources
        const original = ownerResources.every(({ path, identity }) =>
          current.resources.some((resource) => resource.path === path && resource.identity === identity)
        )
        if (!original) throw conflict('Splash rollback has not restored the original source paths.')
      }
      if (row.staged?.secondary_registry_updates?.length) {
        if (!this.options.verifyRegistries) throw conflict('Splash cannot verify secondary registries.')
        await this.options.verifyRegistries(row.staged.secondary_registry_updates, row.state.decision)
      }
      if (!applied)
        await this.options.verifyFinish?.(row.request, row.state.decision, row.state.dependencies, candidates)
      if (reservesGeneration(row.request) && row.state.decision === 'rollback')
        await this.options.discardInstall?.(id)
      await this.options.apply(id, row.request, row.state.decision, row.state.dependencies, candidates)
      return structuredClone(
        (
          await this.update(row, (next) => {
            next.state.phase = 'finished'
          })
        ).state
      )
    })
  }

  private async executor(row: Entry, pid: unknown): Promise<Executor | undefined> {
    if (row.request.action === 'detach' || !this.options.executorStart) return undefined
    if (!processId(pid))
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Splash maintenance requires the owner executor PID.')
    const startId = await this.options.executorStart(pid)
    if (!startId) throw busy()
    return { pid, startId }
  }

  private async inspect(request: SplashMaintenanceRequest, candidate?: Candidate) {
    const info = await this.options.inspect(request)
    if (!candidate) return info
    const sources = await this.options.candidate?.(candidate, info.dependencies)
    if (!sources) throw conflict('Splash maintenance requires a prepared candidate.')
    return { ...info, ownerResources: info.resources, resources: [...info.resources, ...sources] }
  }

  private find(journal: Entry[], id: string) {
    const row = journal.find(({ state }) => state.operation_id === id)
    if (!row) throw new AtomicCoreError('MODEL_NOT_FOUND', 'Splash maintenance operation was not found.')
    return row
  }

  private authorization(row: Entry): SplashMaintenanceAuthorization {
    return { ...structuredClone(row.state), ...(row.permit ? { permit: row.permit } : {}) }
  }

  private async update(row: Entry, change: (next: Entry) => void) {
    const next = structuredClone(row)
    next.state.revision++
    change(next)
    await this.persist(this.journal.map((entry) => (entry === row ? next : entry)))
    return next
  }

  private async persist(next: Entry[]) {
    const temporary = this.file + '.' + randomUUID() + '.tmp'
    try {
      const file = await open(temporary, 'wx', 0o600)
      try {
        await file.writeFile(JSON.stringify(next))
        await file.sync()
      } finally {
        await file.close()
      }
      await rename(temporary, this.file)
      this.journal = next
    } finally {
      await rm(temporary, { force: true }).catch(() => {})
    }
  }
}
