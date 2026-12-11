import { randomUUID } from 'node:crypto'
import { constants } from 'node:fs'
import { mkdir, open, readdir, realpath, rename, rm } from 'node:fs/promises'
import { isAbsolute, join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { AtomicCoreError } from '../../contracts/index.js'
import { processStartId, verifyProcessIdentity } from '../../lock/index.js'
import { splashResourcesOverlap, type SplashResource } from './maintenance.js'

interface Identity {
  id: string
  pid: number
}

interface Lease extends Identity {
  startId: string
  paths: string[]
  resources: SplashResource[]
}

function identity(raw: unknown): Identity {
  const { id, pid } = (raw ?? {}) as Partial<Identity>
  if (
    typeof id !== 'string' ||
    !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(id) ||
    !Number.isSafeInteger(pid) ||
    pid! < 2
  )
    throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid Splash filesystem writer identity.')
  return { id, pid: pid! }
}

export function legacyWriteOverlaps(path: SplashResource, held: SplashResource): boolean {
  return (
    splashResourcesOverlap(path, held) ||
    (process.platform === 'darwin' &&
      splashResourcesOverlap(
        { path: path.path.normalize('NFD').toLowerCase() },
        { path: held.path.normalize('NFD').toLowerCase() }
      ))
  )
}

/** Access from the Splash file lock. The executor remains protected across a core restart. */
export class SplashLegacyWrites {
  private readonly leases = new Map<string, Lease>()

  private constructor(private readonly root: string) {}

  static async open(root: string) {
    await mkdir(root, { recursive: true, mode: 0o700 })
    if ((await realpath(root)) !== root)
      throw new AtomicCoreError('IO_ERROR', 'The Splash filesystem writer journal is redirected.')
    const journal = new SplashLegacyWrites(root)
    for (const name of await readdir(root)) {
      if (!name.endsWith('.json')) continue
      const file = await open(join(root, name), constants.O_RDONLY | constants.O_NOFOLLOW)
      try {
        const saved = JSON.parse(await file.readFile('utf8')) as Lease
        const { id } = identity(saved)
        if (
          name !== id + '.json' ||
          typeof saved.startId !== 'string' ||
          !Array.isArray(saved.paths) ||
          !Array.isArray(saved.resources) ||
          !saved.resources.every(({ path }) => typeof path === 'string' && isAbsolute(path))
        )
          throw new AtomicCoreError('IO_ERROR', 'Invalid Splash filesystem writer journal.')
        journal.leases.set(id, saved)
      } finally {
        await file.close()
      }
    }
    return journal
  }

  async assertAvailable(resources: SplashResource[], except?: string) {
    for (const lease of this.leases.values()) {
      if (
        lease.id === except ||
        !lease.resources.some((held) => resources.some((r) => legacyWriteOverlaps(r, held)))
      )
        continue
      const status = await verifyProcessIdentity(lease.pid, lease.startId)
      if (status === 'dead' || status === 'mismatch') {
        await this.remove(lease.id)
      } else {
        throw new AtomicCoreError('BACKEND_IN_USE', 'A desktop write to these Splash sources is in progress.')
      }
    }
  }

  async begin(raw: unknown, inspect: (paths: string[]) => Promise<SplashResource[]>) {
    const { id, pid } = identity(raw)
    const { paths } = raw as { paths?: unknown }
    if (
      !Array.isArray(paths) ||
      !paths.length ||
      paths.length > 4096 ||
      !paths.every(
        (path) => typeof path === 'string' && path.length <= 4096 && isAbsolute(path) && !path.includes('\0')
      )
    )
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid Splash filesystem writer paths.')
    const startId = await processStartId(pid)
    if (!startId)
      throw new AtomicCoreError('BACKEND_IN_USE', 'Cannot identify the desktop filesystem writer.')
    const previous = this.leases.get(id)
    if (previous) {
      if (previous.pid !== pid || previous.startId !== startId || !isDeepStrictEqual(previous.paths, paths))
        throw new AtomicCoreError('SPLASH_OPERATION_CONFLICT', 'Splash filesystem writer identity changed.')
      return { id }
    }
    const resources = await inspect(paths)
    await this.assertAvailable(resources)
    const lease = { id, pid, startId, paths, resources }
    const file = join(this.root, randomUUID() + '.new')
    try {
      const handle = await open(file, 'wx', 0o600)
      try {
        await handle.writeFile(JSON.stringify(lease))
        await handle.sync()
      } finally {
        await handle.close()
      }
      await rename(file, join(this.root, id + '.json'))
      this.leases.set(id, lease)
      return { id }
    } finally {
      await rm(file, { force: true }).catch(() => {})
    }
  }

  async finish(raw: unknown) {
    const { id, pid } = identity(raw)
    const lease = this.leases.get(id)
    if (lease) {
      if (lease.pid !== pid || (await processStartId(pid)) !== lease.startId)
        throw new AtomicCoreError('SPLASH_OPERATION_CONFLICT', 'Splash filesystem writer identity changed.')
      await this.remove(id)
    }
    return { id }
  }

  private async remove(id: string) {
    await rm(join(this.root, id + '.json'), { force: true })
    this.leases.delete(id)
  }
}
