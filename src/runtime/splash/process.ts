import { randomUUID } from 'node:crypto'
import { lstat, mkdir, open, readdir, readFile, rename, rm } from 'node:fs/promises'
import { isAbsolute, join } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { AtomicCoreError } from '../../contracts/index.js'
import { spawnManaged, type SpawnSpec } from '../shared/index.js'
import { processStartId, verifyProcessIdentity, type IdentityVerdict } from '../../lock/index.js'

interface Record {
  id: string
  modelId: string
  build: string
  port: number
  kind?: 'session' | 'preparation'
  pid: number | null
  startId: string | null
}

type Signal = 'SIGTERM' | 'SIGKILL'
interface Deps {
  groupAlive(pid: number): boolean
  signal(pid: number, sig: Signal): void
  startId(pid: number): Promise<string | undefined>
  identity(pid: number, startId: string): Promise<IdentityVerdict>
  delay(ms: number): Promise<void>
}

const defaults: Deps = {
  groupAlive(pid) {
    try {
      process.kill(-pid, 0)
      return true
    } catch (error) {
      return (error as NodeJS.ErrnoException).code !== 'ESRCH'
    }
  },
  signal: (pid, sig) => {
    try {
      process.kill(-pid, sig)
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ESRCH') throw error
    }
  },
  startId: processStartId,
  identity: (pid, startId) => verifyProcessIdentity(pid, startId),
  delay: (ms) => sleep(ms),
}

const recordFilename = /^([a-f0-9-]{36})\.json$/
const groupId = (pid: unknown): pid is number =>
  typeof pid === 'number' && Number.isSafeInteger(pid) && pid > 1

function validRecord(raw: unknown, id: string): raw is Record {
  const value = raw as Record | null
  return (
    value?.id === id &&
    typeof value.modelId === 'string' &&
    typeof value.build === 'string' &&
    isAbsolute(value.build) &&
    Number.isSafeInteger(value.port) &&
    (value.kind === undefined || value.kind === 'session' || value.kind === 'preparation') &&
    (value.kind === 'preparation' ? value.port === 0 : value.port >= 1) &&
    value.port <= 65535 &&
    (value.pid === null || groupId(value.pid)) &&
    (value.startId === null || typeof value.startId === 'string')
  )
}

/** Each detached Python leader and its children share one POSIX process group. */
export class SplashProcessJournal {
  private readonly rows = new Map<string, Record>()
  private readonly stopping = new Map<string, Promise<boolean>>()

  private constructor(
    private readonly root: string,
    private readonly deps: Deps
  ) {}

  static async open(root: string, options: Partial<Deps> = {}): Promise<SplashProcessJournal> {
    await mkdir(root, { mode: 0o700, recursive: true })
    if (!(await lstat(root)).isDirectory())
      throw new AtomicCoreError('IO_ERROR', 'The Splash process journal is redirected.')
    const journal = new SplashProcessJournal(root, { ...defaults, ...options })
    for (const entry of await readdir(root, { withFileTypes: true })) {
      const match = recordFilename.exec(entry.name)
      if (!match) continue
      if (!entry.isFile()) throw new AtomicCoreError('IO_ERROR', 'Cannot recover Splash process ownership.')
      const raw: unknown = JSON.parse(await readFile(join(root, entry.name), 'utf8'))
      if (!validRecord(raw, match[1]!))
        throw new AtomicCoreError('IO_ERROR', 'Cannot recover Splash process ownership.')
      if (raw.pid && !journal.deps.groupAlive(raw.pid)) {
        await journal.remove(raw.id)
        continue
      }
      journal.rows.set(raw.id, raw)
    }
    return journal
  }

  holds(): Record[] {
    return structuredClone([...this.rows.values()])
  }

  async pruneExited(): Promise<void> {
    for (const { id, pid } of this.rows.values()) {
      if (pid !== null && !this.deps.groupAlive(pid)) await this.remove(id)
    }
  }

  async begin(modelId: string, build: string, port: number, kind?: Record['kind']): Promise<Record> {
    const row: Record = {
      id: randomUUID(),
      modelId,
      build,
      port,
      pid: null,
      startId: null,
      ...(kind && { kind }),
    }
    await this.persist(row)
    this.rows.set(row.id, row)
    return { ...row }
  }

  /** Local preparation can run model-check and vision-check children in the same scope as Python. */
  async runPreparation(
    modelId: string,
    build: string,
    spec: SpawnSpec,
    signal: AbortSignal
  ): Promise<string> {
    signal.throwIfAborted()
    const abort = AbortSignal.any([signal, AbortSignal.timeout(20 * 60_000)])
    const row = await this.begin(modelId, build, 0, 'preparation')
    const child = (() => {
      try {
        return spawnManaged({ ...spec, detached: true }, undefined, { outputTailChars: 128 * 1024 })
      } catch {
        return undefined
      }
    })()
    if (!child?.pid) {
      await this.failedToSpawn(row.id)
      throw new AtomicCoreError('MODEL_LOAD_FAILED', 'Could not start the Splash preparation interpreter.')
    }
    const pid = child.pid
    const closed = new Promise<void>((resolve) => child.child.once('close', () => resolve()))
    let aborted: (() => void) | undefined
    const completed = async () => {
      try {
        await this.started(row.id, pid)
        abort.throwIfAborted()
        const cancelled = new Promise<never>((_resolve, reject) => {
          aborted = () => reject(abort.reason)
          abort.addEventListener('abort', aborted, { once: true })
        })
        const exit = await Promise.race([child.exited, cancelled])
        if (exit.code !== 0)
          throw new AtomicCoreError('MODEL_ENGINE_INCOMPATIBLE', 'Splash refused the local files.')
        await Promise.race([closed, cancelled])
        return child.output().stdout.trim()
      } finally {
        if (aborted) abort.removeEventListener('abort', aborted)
      }
    }
    const result = await completed().then(
      (output) => ({ output, ok: true as const }),
      (error: unknown) => ({ error, ok: false as const })
    )
    if (!(await this.stop(row.id).catch(() => false)))
      throw new AtomicCoreError('GPU_BUSY', 'Splash preparation process exit is unconfirmed.')
    if (!result.ok) throw result.error
    return result.output
  }

  async started(id: string, pid: number, knownStartId?: string): Promise<void> {
    const row = this.rows.get(id)
    if (!row || !groupId(pid)) throw new AtomicCoreError('IO_ERROR', 'Cannot record the Splash process.')
    row.pid = pid
    row.startId = knownStartId ?? (await this.deps.startId(pid)) ?? null
    await this.persist(row)
  }

  /** Clear an intent only when the caller can prove spawn returned no live child. */
  async failedToSpawn(id: string): Promise<void> {
    if (this.rows.get(id)?.pid !== null) return
    await this.remove(id)
  }

  stop(id: string): Promise<boolean> {
    const previous = this.stopping.get(id)
    if (previous) return previous
    const result = this.stopGroup(id).finally(() => {
      this.stopping.delete(id)
    })
    this.stopping.set(id, result)
    return result
  }

  private async stopGroup(id: string) {
    const row = this.rows.get(id)
    if (!row) return true
    if (row.pid === null) return false
    const { pid, startId } = row
    if (this.deps.groupAlive(pid)) {
      if (startId && (await this.deps.identity(pid, startId)) === 'match') {
        this.deps.signal(pid, 'SIGTERM')
        for (let attempt = 0; attempt < 20 && this.deps.groupAlive(pid); attempt++) await this.deps.delay(100)
        // The orphaned group might have died and its pid been reused. Recheck before escalation.
        if (this.deps.groupAlive(pid) && (await this.deps.identity(pid, startId)) === 'match')
          this.deps.signal(pid, 'SIGKILL')
      }
      for (let attempt = 0; attempt < 10 && this.deps.groupAlive(pid); attempt++) await this.deps.delay(100)
    }
    if (this.deps.groupAlive(pid)) return false
    await this.remove(row.id)
    return true
  }

  private async remove(id: string) {
    await rm(join(this.root, id + '.json'), { force: true })
    this.rows.delete(id)
  }

  private async persist(row: Record) {
    const temporary = join(this.root, row.id + '.tmp')
    try {
      const file = await open(temporary, 'wx', 0o600)
      try {
        await file.writeFile(JSON.stringify(row))
        await file.sync()
      } finally {
        await file.close()
      }
      await rename(temporary, join(this.root, row.id + '.json'))
    } finally {
      await rm(temporary, { force: true }).catch(() => {})
    }
  }
}
