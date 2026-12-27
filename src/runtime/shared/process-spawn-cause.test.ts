import { expect, it } from 'vitest'
import { AtomicCoreError } from '../../contracts/index.js'
import { classifyFailure, diagnosticTags } from '../../telemetry/diagnostics.js'
import { spawnAndAwaitReady } from './process.js'

const spec = { exe: '/nonexistent/atomic-chat-fixture/llama-server', args: [], env: {} }

const refuse = () => new AtomicCoreError('LLAMA_CPP_PROCESS_ERROR', 'The llama.cpp engine exited.')

async function spawnRefusal(): Promise<AtomicCoreError> {
  return spawnAndAwaitReady(spec, { timeoutMs: 5_000, classifyExit: refuse }).then(
    () => {
      throw new Error('the spawn unexpectedly resolved')
    },
    (reason: unknown) => {
      expect(reason).toBeInstanceOf(AtomicCoreError)
      return reason as AtomicCoreError
    }
  )
}

it('keeps the operating-system code of a spawn failure', async () => {
  const error = await spawnRefusal()
  expect(error.code).toBe('IO_ERROR')
  const tags = diagnosticTags(error, classifyFailure(error, { component: 'runtime', operation: 'load' }))
  expect(tags).toMatchObject({ diagnostic_cause_code: 'ENOENT' })
})
