import { expect, it } from 'vitest'
import { AtomicCoreError } from '../../contracts/index.js'
import { classifyFailure, diagnosticTags } from '../../telemetry/diagnostics.js'
import { runLiteRtHostProbe } from './host-process.js'

it('keeps the operating-system code of a host spawn failure', async () => {
  const error = await runLiteRtHostProbe(
    { exe: '/nonexistent/atomic-chat-fixture/litert-host', args: [] },
    '/builds/fixture',
    { timeoutMs: 5_000 }
  ).then(
    () => {
      throw new Error('the probe unexpectedly resolved')
    },
    (reason: unknown) => reason
  )
  expect(error).toBeInstanceOf(AtomicCoreError)
  expect((error as AtomicCoreError).code).toBe('ENGINE_INSTALL_FAILED')
  expect((error as AtomicCoreError).message).toBe(
    'The LiteRT-LM build does not load: the LiteRT-LM host could not be started.'
  )
  const tags = diagnosticTags(error, classifyFailure(error, { component: 'http', operation: 'request' }))
  expect(tags).toMatchObject({ diagnostic_cause_code: 'ENOENT', cause_code: 'ENOENT' })
})
