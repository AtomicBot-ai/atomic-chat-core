import { randomUUID } from 'node:crypto'
import { constants } from 'node:fs'
import { lstat, mkdir, open, rename, rm } from 'node:fs/promises'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { AtomicCoreError } from '../../contracts/index.js'
import type {
  SplashBinding,
  SplashOperation,
  SplashOwnerKey,
  SplashMaintenanceRequest,
  SplashPrepareRequest,
  SplashVariantDescriptor,
} from '../../contracts/index.js'
import { FifoLock, type EmitFn } from '../shared/index.js'
import { isSplashLaunchId, splashLaunchId } from './launch.js'
import { parseSplashDescriptor, parseSplashPrepare } from './descriptor.js'

export interface SplashLocalBinding extends SplashBinding {
  preparedPath: string
  descriptor: SplashVariantDescriptor
}

interface Entry {
  request: SplashPrepareRequest
  operation: SplashOperation
  candidate?: SplashLocalBinding
}

interface Journal {
  version: 1
  operations: Entry[]
  bindings: SplashLocalBinding[]
  appliedMaintenance?: Array<{ id: string; discarded: SplashLocalBinding[] }>
}

interface Options {
  run: (
    request: SplashPrepareRequest,
    preparing: () => Promise<void>,
    signal: AbortSignal
  ) => Promise<SplashLocalBinding>
  emit: EmitFn
  groupsCandidates?: (reservation: string) => boolean
  publicationLock?: FifoLock
  beforePublish?(binding: SplashLocalBinding, request: SplashPrepareRequest): Promise<void>
}

const preparing = (phase: SplashOperation['phase']) => phase === 'verifying' || phase === 'preparing'
const cancelled = () => new AtomicCoreError('CANCELLED', 'Splash preparation was cancelled.')
const conflict = (message: string) => new AtomicCoreError('SPLASH_OPERATION_CONFLICT', message)
const notFound = () => new AtomicCoreError('MODEL_NOT_FOUND', 'Splash preparation operation was not found.')
const phases = ['verifying', 'preparing', 'prepared-candidate', 'installed', 'failed', 'cancelled']

function readJournal(raw: unknown) {
  const journal = raw as Journal | null
  if (journal?.version !== 1 || !Array.isArray(journal.operations) || !Array.isArray(journal.bindings))
    throw new Error('Invalid Splash journal')
  const operations = new Set<string>()
  const requests = new Set<string>()
  for (const { request, operation } of journal.operations) {
    parseSplashPrepare(request)
    if (
      typeof operation.operation_id !== 'string' ||
      operations.has(operation.operation_id) ||
      operation.request_id !== request.request_id ||
      requests.has(request.request_id) ||
      operation.model_id !== request.descriptor.model_id ||
      operation.variant_id !== request.descriptor.variant_id ||
      !phases.includes(operation.phase) ||
      !Number.isSafeInteger(operation.revision) ||
      operation.revision < 1
    )
      throw new Error('Invalid Splash journal operation')
    operations.add(operation.operation_id)
    requests.add(request.request_id)
  }
  for (const binding of journal.bindings) {
    parseSplashDescriptor(binding.descriptor)
    if (
      binding.model_id !== binding.descriptor.model_id ||
      binding.variant_id !== binding.descriptor.variant_id ||
      !isDeepStrictEqual(binding.owner, binding.descriptor.owner) ||
      typeof binding.preparedPath !== 'string' ||
      typeof binding.release_id !== 'string' ||
      !/^[a-f0-9]{64}$/.test(binding.fingerprint)
    )
      throw new Error('Invalid Splash journal binding')
  }
  return journal
}

function publicBinding(binding: SplashLocalBinding): SplashBinding {
  const { model_id, variant_id, owner, fingerprint, release_id, draft_key } = binding
  return { model_id, variant_id, owner, fingerprint, release_id, ...(draft_key && { draft_key }) }
}

function sameVariant(a: SplashVariantDescriptor, b: SplashVariantDescriptor) {
  return a.model_id === b.model_id && a.variant_id === b.variant_id && isDeepStrictEqual(a.owner, b.owner)
}

function sameSources(a: SplashVariantDescriptor, b: SplashVariantDescriptor) {
  const identity = ({ family, format, quant, language_only, files }: SplashVariantDescriptor) => [
    family,
    format,
    quant,
    language_only,
    files
      .map(({ group, role, relative_path, size, sha256 }) =>
        JSON.stringify([group, role, relative_path, size, sha256])
      )
      .sort(),
  ]
  return isDeepStrictEqual(identity(a), identity(b))
}

function assertRebind(request: SplashPrepareRequest, installed: SplashLocalBinding | undefined) {
  if (
    request.rebind_from !== undefined &&
    (installed?.fingerprint !== request.rebind_from || !sameSources(installed.descriptor, request.descriptor))
  )
    throw conflict('Splash can rebind only the expected variant with the same pinned source files.')
}

/** The state, binding publication and request replay are one atomic write under the same lock. */
export class SplashOperations {
  private journal: Journal = { version: 1, operations: [], bindings: [] }
  private readonly lock = new FifoLock()
  private readonly running = new Map<string, { abort: AbortController; done: Promise<void> }>()

  private constructor(
    private readonly root: string,
    private readonly options: Options
  ) {}

  static async open(root: string, options: Options): Promise<SplashOperations> {
    const service = new SplashOperations(root, options)
    await mkdir(root, { mode: 0o700, recursive: true })
    if (!(await lstat(root)).isDirectory())
      throw new AtomicCoreError('IO_ERROR', 'Splash journal directory is redirected.')
    try {
      const file = await open(join(root, 'operations.json'), constants.O_RDONLY | constants.O_NOFOLLOW)
      try {
        const info = await file.stat()
        if (!info.isFile() || info.size > 16 * 1024 * 1024) throw new Error('Invalid Splash journal file')
        service.journal = readJournal(JSON.parse(await file.readFile('utf8')))
      } finally {
        await file.close()
      }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT')
        throw new AtomicCoreError('IO_ERROR', 'Cannot recover Splash preparation state.')
    }
    const interrupted = service.journal.operations.filter(({ operation }) => preparing(operation.phase))
    for (const { operation } of interrupted) {
      operation.phase = 'failed'
      operation.revision++
      operation.error = { code: 'MODEL_LOAD_FAILED', message: 'Core stopped during Splash preparation.' }
    }
    if (interrupted.length) await service.persist(service.journal)
    return service
  }

  list(): SplashOperation[] {
    return structuredClone(this.journal.operations.map(({ operation }) => operation))
  }

  bindings(): SplashBinding[] {
    return structuredClone(this.journal.bindings.map(publicBinding))
  }

  launchBindings(): SplashBinding[] {
    return this.bindings().map((binding) => ({ ...binding, launch_id: splashLaunchId(binding) }))
  }

  launchBinding(id: string, variant?: string, owner?: SplashOwnerKey): SplashLocalBinding | undefined {
    if (!isSplashLaunchId(id)) return this.binding(id, variant, owner)
    const binding = this.journal.bindings.find((binding) => splashLaunchId(binding) === id)
    if (
      !binding ||
      (variant !== undefined && variant !== binding.variant_id) ||
      (owner && !isDeepStrictEqual(owner, binding.owner))
    )
      return undefined
    return structuredClone(binding)
  }

  localBindings(): SplashLocalBinding[] {
    return structuredClone(this.journal.bindings)
  }

  candidate(id: string): SplashLocalBinding | undefined {
    return structuredClone(
      this.journal.operations.find(({ operation }) => operation.operation_id === id)?.candidate
    )
  }

  pending(): { id: string; descriptor: SplashVariantDescriptor }[] {
    return structuredClone(
      this.journal.operations.flatMap(({ operation, request }) =>
        preparing(operation.phase) ? [{ id: operation.operation_id, descriptor: request.descriptor }] : []
      )
    )
  }

  retainedDescriptors(): SplashVariantDescriptor[] {
    return structuredClone([
      ...this.journal.bindings.map(({ descriptor }) => descriptor),
      ...this.journal.operations.flatMap(({ operation, request, candidate }) =>
        candidate || preparing(operation.phase) ? [request.descriptor] : []
      ),
    ])
  }

  sourceDescriptors(modelId: string): SplashVariantDescriptor[] {
    return structuredClone(
      this.journal.operations
        .filter(({ operation }) => operation.model_id === modelId)
        .map(({ request }) => request.descriptor)
    )
  }

  hasAppliedMaintenance(id: string): boolean {
    return this.journal.appliedMaintenance?.some((row) => row.id === id) ?? false
  }

  async applyMaintenance(
    id: string,
    request: SplashMaintenanceRequest,
    affected: SplashBinding[],
    candidateIds = request.action === 'replace' && request.candidate_operation_id
      ? [request.candidate_operation_id]
      : []
  ): Promise<SplashLocalBinding[]> {
    return this.lock.run(async () => {
      const completed = this.journal.appliedMaintenance?.find((row) => row.id === id)
      if (completed) return structuredClone(completed.discarded)
      const next = structuredClone(this.journal)
      const removed = (row: SplashLocalBinding) =>
        affected.some((previous) => isDeepStrictEqual(previous, publicBinding(row)))
      const discarded = next.bindings.filter(removed)
      next.bindings = next.bindings.filter((row) => !removed(row))
      const published: SplashOperation[] = []
      for (const candidateId of candidateIds) {
        const row = next.operations.find(({ operation }) => operation.operation_id === candidateId)
        if (!row?.candidate) throw conflict('The prepared Splash candidate was lost.')
        const { reservation_id: _reservation, ...descriptor } = row.candidate.descriptor
        next.bindings.push({ ...row.candidate, descriptor })
        delete row.candidate
        if (row.operation.phase === 'prepared-candidate') {
          row.operation.phase = 'installed'
          row.operation.revision++
          published.push(row.operation)
        }
      }
      next.appliedMaintenance = [...(next.appliedMaintenance ?? []), { id, discarded }]
      await this.persist(next)
      for (const operation of published) this.options.emit('splash:operation', structuredClone(operation))
      return structuredClone(discarded)
    })
  }

  async discardReservation(id: string): Promise<SplashLocalBinding[]> {
    return this.lock.run(async () => {
      const next = structuredClone(this.journal)
      const rows = next.operations.filter(({ request }) => request.descriptor.reservation_id === id)
      if (rows.some(({ operation }) => preparing(operation.phase)))
        throw new AtomicCoreError(
          'BACKEND_IN_USE',
          'Cancel the Splash preparation before releasing its reservation.'
        )
      const discarded = rows.flatMap(({ candidate }) => (candidate ? [candidate] : []))
      if (!discarded.length) return []
      for (const row of rows) {
        if (!row.candidate) continue
        delete row.candidate
        row.operation.phase = 'cancelled'
        row.operation.revision++
        row.operation.result = null
      }
      await this.persist(next)
      return discarded
    })
  }

  references(fingerprint: string): boolean {
    return (
      this.journal.bindings.some((binding) => binding.fingerprint === fingerprint) ||
      this.journal.operations.some(
        ({ operation, request, candidate }) =>
          candidate?.fingerprint === fingerprint ||
          (preparing(operation.phase) && request.expected_fingerprint === fingerprint)
      )
    )
  }

  get(id: string): SplashOperation {
    const operation = this.journal.operations.find(
      ({ operation }) => operation.operation_id === id
    )?.operation
    if (!operation) throw notFound()
    return structuredClone(operation)
  }

  binding(modelId: string, variantId?: string, owner?: SplashOwnerKey): SplashLocalBinding | undefined {
    const matches = this.journal.bindings.filter(
      ({ model_id, variant_id, owner: current }) =>
        model_id === modelId &&
        (variantId === undefined || variant_id === variantId) &&
        (owner === undefined || isDeepStrictEqual(owner, current))
    )
    if (matches.length > 1) throw conflict('Select the exact Splash variant and owner.')
    return structuredClone(matches[0])
  }

  begin(raw: unknown): Promise<SplashOperation> {
    const request = parseSplashPrepare(raw)
    return this.lock.run(async () => {
      const previous = this.journal.operations.find(
        ({ operation }) => operation.request_id === request.request_id
      )
      if (previous) {
        if (!isDeepStrictEqual(previous.request, request))
          throw conflict('Splash request ID was reused with different arguments.')
        return structuredClone(previous.operation)
      }
      if (
        this.journal.operations.some(
          ({ operation, request: other, candidate }) =>
            (preparing(operation.phase) && sameVariant(other.descriptor, request.descriptor)) ||
            (request.descriptor.reservation_id !== undefined &&
              request.descriptor.reservation_id === other.descriptor.reservation_id &&
              (preparing(operation.phase) || candidate !== undefined) &&
              (sameVariant(other.descriptor, request.descriptor) ||
                !this.options.groupsCandidates?.(request.descriptor.reservation_id)))
        )
      )
        throw conflict('This Splash variant is already being prepared.')
      const { model_id, variant_id } = request.descriptor
      const operation: SplashOperation = {
        operation_id: randomUUID(),
        request_id: request.request_id,
        model_id,
        variant_id,
        revision: 1,
        phase: 'verifying',
        error: null,
        result: null,
      }
      const next = structuredClone(this.journal)
      next.operations.push({ request, operation })
      await this.persist(next)
      const abort = new AbortController()
      const done = this.execute(request, operation.operation_id, abort.signal)
      this.running.set(operation.operation_id, { abort, done })
      void done.catch(() => {})
      this.options.emit('splash:operation', structuredClone(operation))
      return structuredClone(operation)
    })
  }

  async cancel(id: string): Promise<SplashOperation> {
    const work = await this.lock.run(async () => {
      if (!preparing(this.get(id).phase)) return undefined
      const running = this.running.get(id)
      running?.abort.abort(cancelled())
      return running
    })
    await work?.done
    return this.get(id)
  }

  async shutdown(): Promise<void> {
    const work = [...this.running.values()]
    for (const { abort } of work) abort.abort(cancelled())
    await Promise.allSettled(work.map(({ done }) => done))
  }

  private async execute(request: SplashPrepareRequest, id: string, signal: AbortSignal) {
    try {
      assertRebind(
        request,
        this.journal.bindings.find((row) => sameVariant(row.descriptor, request.descriptor))
      )
      const binding = await this.options.run(
        request,
        () =>
          this.update(id, (operation) => {
            signal.throwIfAborted()
            operation.phase = 'preparing'
          }),
        signal
      )
      const publish = async () => {
        signal.throwIfAborted()
        await this.options.beforePublish?.(binding, request)
        await this.update(id, (operation, next) => {
          signal.throwIfAborted()
          operation.result = publicBinding(binding)
          if (request.disposition === 'candidate') {
            next.operations.find((row) => row.operation.operation_id === id)!.candidate = binding
            operation.phase = 'prepared-candidate'
          } else {
            const installed = next.bindings.find((row) => sameVariant(row.descriptor, binding.descriptor))
            assertRebind(request, installed)
            if (
              request.rebind_from === undefined &&
              installed &&
              installed.fingerprint !== binding.fingerprint
            )
              throw conflict('Prepare a candidate and confirm maintenance before replacing a Splash variant.')
            next.bindings = next.bindings.filter((row) => !sameVariant(row.descriptor, binding.descriptor))
            next.bindings.push(binding)
            operation.phase = 'installed'
          }
        })
      }
      await (this.options.publicationLock ? this.options.publicationLock.run(publish) : publish())
    } catch (error) {
      await this.update(id, (operation) => {
        const didCancel = signal.aborted && !(error instanceof AtomicCoreError && error.code === 'GPU_BUSY')
        const failure = didCancel ? cancelled() : error
        operation.phase = didCancel ? 'cancelled' : 'failed'
        operation.error =
          failure instanceof AtomicCoreError
            ? { code: failure.code, message: failure.message }
            : { code: 'MODEL_LOAD_FAILED', message: 'Splash preparation failed.' }
      })
    } finally {
      this.running.delete(id)
    }
  }

  private update(id: string, mutate: (operation: SplashOperation, next: Journal) => void): Promise<void> {
    return this.lock.run(async () => {
      const next = structuredClone(this.journal)
      const operation = next.operations.find(({ operation }) => operation.operation_id === id)?.operation
      if (!operation) throw notFound()
      mutate(operation, next)
      operation.revision++
      await this.persist(next)
      this.options.emit('splash:operation', structuredClone(operation))
    })
  }

  private async persist(next: Journal) {
    const payload = JSON.stringify(next) + '\n'
    if (Buffer.byteLength(payload) > 16 * 1024 * 1024)
      throw new AtomicCoreError('IO_ERROR', 'Splash operation journal is full.')
    const path = join(this.root, `.operations-${randomUUID()}.tmp`)
    try {
      const file = await open(path, 'wx', 0o600)
      try {
        await file.writeFile(payload)
        await file.sync()
      } finally {
        await file.close()
      }
      await rename(path, join(this.root, 'operations.json'))
      this.journal = next
    } finally {
      await rm(path, { force: true }).catch(() => {})
    }
  }
}
