import type { ChildProcess } from 'node:child_process'
import { once } from 'node:events'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { expect, it } from 'vitest'
import upstream from '../fixtures/strata/upstream-manifest.json' with { type: 'json' }
import { APP_BIN, control, CORE_VERSION, startDaemon } from '../helpers/compiled-core.js'

const legacyUrl =
  'https://raw.githubusercontent.com/AtomicBot-ai/atomic-chat-conf/97df4d5d2a49bc31b92a0e7ff1bd91b03fb86219/backends/strata-manifest.json'
const enabled =
  process.env.ATOMIC_LIVE_STRATA_UPSTREAM === '1' && process.platform === 'darwin' && process.arch === 'arm64'
const binary = process.env.ATOMIC_STRATA_UPSTREAM_TEST_APP_CORE ?? APP_BIN

async function stop(daemon: ChildProcess) {
  if (daemon.exitCode !== null || daemon.signalCode !== null) return
  const exit = once(daemon, 'exit')
  daemon.kill('SIGTERM')
  await exit
}

it.skipIf(!enabled)(
  'installs official Strata on top of a hosted build and preserves the previous DeepSeek installation',
  async () => {
    const data = await mkdtemp(join(tmpdir(), 'atomic-direct-strata-'))
    const manifest = join(data, 'strata.json')
    const daemons: ChildProcess[] = []
    const hosted = 'strata-0.1.59-r7'
    const direct = upstream.releases[0]!.release_id
    const legacyReceipt = join(data, 'strata', 'backends', hosted, 'macos-arm64-metal', 'install.json')
    const install = async (releases: unknown[], tag: string) => {
      await writeFile(manifest, JSON.stringify({ schema_version: 1, releases }))
      const { ready, child } = await startDaemon(
        data,
        daemons,
        [],
        { ATOMIC_STRATA_MANIFEST_URL: pathToFileURL(manifest).href },
        binary
      )
      try {
        const response = await control(data, ready, '/engine-builds/strata/install', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ task_id: tag }),
          signal: AbortSignal.timeout(240_000),
        })
        expect(await response.json()).toMatchObject({ installed: true, build: { tag } })
        const catalog = await control(data, ready, '/engine-builds/strata/catalog', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: '{}',
        })
        expect(await catalog.json()).toMatchObject({ active: { tag } })
      } finally {
        await stop(child)
      }
    }
    try {
      const response = await fetch(legacyUrl, { signal: AbortSignal.timeout(30_000) })
      expect(response.ok).toBe(true)
      const legacy = (await response.json()) as { releases: unknown[] }
      await install(legacy.releases, hosted)
      const originalReceipt = await readFile(legacyReceipt, 'utf8')
      await install(
        [
          ...legacy.releases,
          ...upstream.releases.map((release) => ({ ...release, minimum_core_version: CORE_VERSION })),
        ],
        direct
      )
      expect(await readFile(legacyReceipt, 'utf8')).toBe(originalReceipt)
      const newReceipt = join(data, 'strata', 'backends', direct, 'macos-arm64-metal', 'install.json')
      expect(JSON.parse(await readFile(newReceipt, 'utf8'))).toMatchObject({
        inventory_sha256: expect.stringMatching(/^[a-f0-9]{64}$/),
        release: {
          components: expect.arrayContaining([
            expect.objectContaining({ kind: 'control-deepseek', version: '0.1.59' }),
          ]),
        },
      })
    } finally {
      for (const daemon of daemons) await stop(daemon)
      await rm(data, { force: true, recursive: true })
    }
  },
  540_000
)
