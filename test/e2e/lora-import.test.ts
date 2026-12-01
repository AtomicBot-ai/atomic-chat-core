import { once } from 'node:events'
import { it, expect } from 'vitest'
import type { ChildProcess } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { BIN, control, startDaemon, writeModel } from '../helpers/compiled-core.js'
import { buildGguf } from '../helpers/gguf-builder.js'

it.skipIf(!existsSync(BIN))(
  'imports an adapter for an installed GGUF through the desktop control contract',
  async () => {
    const root = await mkdtemp(join(tmpdir(), 'atomic-lora-contract-'))
    const daemons: ChildProcess[] = []
    try {
      await writeModel(root, 'personal')
      await writeFile(
        join(root, 'llamacpp/models/personal/model.gguf'),
        buildGguf({ metadata: { 'general.type': 'model' }, tensors: [] })
      )
      const bytes = buildGguf({
        metadata: { 'general.type': 'adapter', 'adapter.type': 'lora' },
        tensors: [{ name: 'q.weight.lora_a', dims: [4, 4], type: 1, bitsPerWeight: 16 }],
      })
      const path = join(root, 'My adapter.gguf')
      await writeFile(path, bytes)
      const { ready } = await startDaemon(root, daemons)
      const models = await control(root, ready, '/loras/import-models?format=gguf')
      expect(await models.json()).toContainEqual({ mode: 'chat', model: 'personal' })
      const response = await control(root, ready, '/loras/import', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ path, mode: 'chat', model: 'personal' }),
      })
      expect(response.status, await response.clone().text()).toBe(200)
      const row = (await response.json()) as { sha256: string }
      const choices = await control(root, ready, '/loras/choices/chat/personal')
      expect(await choices.json()).toMatchObject({
        adapterId: null,
        files: [{ file: 'My adapter.gguf', source: 'local', sha256: row.sha256 }],
      })
      expect((await control(root, ready, '/loras/' + row.sha256, { method: 'DELETE' })).status).toBe(200)
      expect(await readFile(path)).toEqual(bytes)
    } finally {
      for (const daemon of daemons) {
        if (daemon.exitCode !== null || daemon.signalCode) continue
        const stopped = once(daemon, 'exit')
        daemon.kill()
        await stopped
      }
      await rm(root, { recursive: true, force: true })
    }
  }
)
