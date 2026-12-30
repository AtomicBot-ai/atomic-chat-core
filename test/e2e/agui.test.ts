/** `POST /v1/agui` through the compiled binary, with a fake llama-server behind it. */
import type { ChildProcess } from 'node:child_process'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import * as core from '../helpers/compiled-core.js'

let dataFolder: string
const daemons: ChildProcess[] = []

beforeEach(async () => {
  dataFolder = await mkdtemp(join(tmpdir(), 'atomic-core-agui-e2e-'))
})
afterEach(async () => {
  for (const daemon of daemons.splice(0)) daemon.kill('SIGKILL')
  core.reapJournalledChildren(dataFolder)
  await rm(dataFolder, { recursive: true, force: true })
})

describe.skipIf(process.platform === 'win32')('AG-UI through the compiled core', () => {
  it('runs the loaded model from start to finish', async () => {
    await core.writeModel(dataFolder, 'demo')
    await core.writeFakeBackend(dataFolder)
    const { ready } = await core.startDaemon(dataFolder, daemons)
    const post = (path: string, body: object) =>
      core.control(dataFolder, ready, path, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      })
    expect((await post('/models/llamacpp-upstream/demo/load', {})).status).toBe(200)
    const { port } = (await (await post('/server/start', { port: 0 })).json()) as { port: number }

    const res = await fetch(`http://127.0.0.1:${port}/v1/agui`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ threadId: 't', runId: 'r', messages: [{ role: 'user', content: 'hi' }] }),
    })
    const events = (await res.text())
      .split('\n\n')
      .filter(Boolean)
      .map((line) => (JSON.parse(line.slice(6)) as { type: string }).type)
    expect(events[0]).toBe('RUN_STARTED')
    expect(events.at(-1)).toBe('RUN_FINISHED')
  })
})
