import { describe, expect, it, vi } from 'vitest'
import { AtomicCoreError } from '../contracts/index.js'
import { classifyFailure, diagnosticTags, failureObserver } from './diagnostics.js'

const context = { component: 'http', operation: 'request' } as const

describe('bounded diagnostic tags for sd.cpp install probe failures', () => {
  it('tags sd.cpp install probe failures with finite diagnostic codes', () => {
    const cases = [
      ['The image engine could not load a library it needs.', 'SDCPP_PROBE_LIBRARY_LOAD_FAILED'],
      ['The image engine exited without printing anything.', 'SDCPP_PROBE_SILENT_EXIT'],
      ['The downloaded binary is not stable-diffusion.cpp.', 'SDCPP_PROBE_UNEXPECTED_OUTPUT'],
      ['The image engine did not respond to --help.', 'SDCPP_PROBE_HELP_TIMEOUT'],
      ['The image engine could not be started.', 'SDCPP_PROBE_START_FAILED'],
      ['The archive did not contain sd-server.', 'SDCPP_ARCHIVE_MISSING_SERVER'],
    ] as const

    for (const [message, expectedCode] of cases) {
      const error = new AtomicCoreError(
        'ENGINE_INSTALL_FAILED',
        message,
        '/private/user/sd-cli: dyld: Library not loaded'
      )
      const diagnostic = classifyFailure(error, context)
      const tags = diagnosticTags(error, diagnostic)

      expect(tags).toMatchObject({
        diagnostic_code: expectedCode,
        cause_code: 'ENGINE_INSTALL_FAILED',
        failure_category: 'unknown',
        failure_reason: 'unknown',
      })
      expect(JSON.stringify(tags)).not.toContain('/private')
      expect(JSON.stringify(tags)).not.toContain(message)
    }

    const spawnCause = Object.assign(new Error('spawn /private/user/sd-cli EACCES'), { code: 'EACCES' })
    const startError = new AtomicCoreError(
      'ENGINE_INSTALL_FAILED',
      'The image engine could not be started.',
      '/private/user/sd-cli: spawn EACCES',
      { cause: spawnCause }
    )
    const startTags = diagnosticTags(startError, classifyFailure(startError, context))
    expect(startTags).toMatchObject({
      diagnostic_code: 'SDCPP_PROBE_START_FAILED',
      diagnostic_cause_code: 'EACCES',
    })
    expect(JSON.stringify(startTags)).not.toContain('/private')

    const cycleA = new Error('unmapped wrapper /private/path')
    const cycleB = Object.assign(new Error('The image engine exited without printing anything.'), {
      code: 'PRIVATE_CUSTOM_CODE',
      cause: cycleA,
    })
    cycleA.cause = cycleB
    const cycleTags = diagnosticTags(cycleA, classifyFailure(cycleA, context))
    expect(cycleTags).toMatchObject({
      diagnostic_code: 'SDCPP_PROBE_SILENT_EXIT',
    })
    expect(cycleTags['diagnostic_cause_code']).toBeUndefined()
    expect(JSON.stringify(cycleTags)).not.toContain('PRIVATE_CUSTOM_CODE')
    expect(JSON.stringify(cycleTags)).not.toContain('/private')
  })
})

describe('GenieX host load bounded diagnostics', () => {
  const context = { component: 'runtime', operation: 'load' } as const
  it('tags GenieX host load failures with finite diagnostic codes', () => {
    const libraryLoadError = new AtomicCoreError(
      'GENIEX_HOST_ERROR',
      'The GenieX library does not load on this computer.',
      '/private/fixture/geniex-host: exit code 3'
    )
    const libraryDiag = classifyFailure(libraryLoadError, context)
    const libraryTags = diagnosticTags(libraryLoadError, libraryDiag)
    expect(libraryTags).toMatchObject({
      diagnostic_version: 'core-v1',
      component: 'runtime',
      operation: 'load',
      failure_category: 'unknown',
      failure_reason: 'unknown',
      cause_code: 'GENIEX_HOST_ERROR',
      diagnostic_code: 'GENIEX_HOST_LIBRARY_LOAD_FAILED',
    })
    expect(libraryTags['diagnostic_cause_code']).toBeUndefined()
    expect(JSON.stringify(libraryTags)).not.toContain('/private')
    expect(libraryLoadError.toJSON()).toEqual({
      code: 'GENIEX_HOST_ERROR',
      message: 'The GenieX library does not load on this computer.',
      details: '/private/fixture/geniex-host: exit code 3',
    })

    const cause = Object.assign(new Error('/private/fixture/QnnHtp.dll missing'), { code: 'ENOENT' })
    const stoppedBeforeReadyError = new AtomicCoreError(
      'GENIEX_HOST_ERROR',
      'The GenieX host stopped before the model was ready.',
      '/private/fixture/model: exit code 4',
      { cause }
    )
    const stoppedDiag = classifyFailure(stoppedBeforeReadyError, context)
    const stoppedTags = diagnosticTags(stoppedBeforeReadyError, stoppedDiag)
    expect(stoppedTags).toMatchObject({
      diagnostic_version: 'core-v1',
      component: 'runtime',
      operation: 'load',
      failure_category: 'unknown',
      failure_reason: 'unknown',
      cause_code: 'ENOENT',
      diagnostic_code: 'GENIEX_HOST_STOPPED_BEFORE_READY',
      diagnostic_cause_code: 'ENOENT',
    })
    expect(JSON.stringify(stoppedTags)).not.toContain('/private')
    expect(JSON.stringify(stoppedTags)).not.toContain('QnnHtp')
  })

  it('preserves privacy, cyclic-cause safety, and original reporting behavior', () => {
    const cycleA = Object.assign(new Error('/private/fixture/cycle-a'), { code: 'PRIVATE_CODE' })
    const cycleB = new Error('/private/fixture/cycle-b', { cause: cycleA })
    cycleA.cause = cycleB

    const diag = classifyFailure(cycleA, context)
    const tags = diagnosticTags(cycleA, diag)
    expect(tags['diagnostic_code']).toBeUndefined()
    expect(tags['diagnostic_cause_code']).toBeUndefined()
    expect(JSON.stringify(tags)).not.toContain('/private')
    expect(JSON.stringify(tags)).not.toContain('PRIVATE_CODE')

    const capture = vi.fn()
    const observe = failureObserver({ capture })
    const hostError = new AtomicCoreError(
      'GENIEX_HOST_ERROR',
      'The GenieX host stopped before the model was ready.'
    )
    observe(hostError, context)
    expect(capture).toHaveBeenCalledTimes(1)
    expect(capture).toHaveBeenCalledWith(
      expect.objectContaining({
        source: 'operation',
        error: hostError,
        level: 'error',
      })
    )
  })
})

describe('MLX install probe bounded diagnostics', () => {
  const install = { component: 'http', operation: 'request' } as const

  it('tags mlx-server install probe failures with finite diagnostic codes', () => {
    const cases = [
      ['The downloaded mlx-server does not run on this Mac.', 'MLX_PROBE_DOES_NOT_RUN'],
      ['The archive did not contain mlx-server.', 'MLX_ARCHIVE_MISSING_SERVER'],
      ['mlx-server did not respond to --help.', 'MLX_PROBE_HELP_TIMEOUT'],
      ['mlx-server could not be started.', 'MLX_PROBE_START_FAILED'],
    ] as const

    for (const [message, expectedCode] of cases) {
      const error = new AtomicCoreError(
        'ENGINE_INSTALL_FAILED',
        message,
        '/private/var/folders/mlx-server: exit code 1'
      )
      const tags = diagnosticTags(error, classifyFailure(error, install))

      expect(tags).toMatchObject({
        diagnostic_version: 'core-v1',
        component: 'http',
        operation: 'request',
        failure_category: 'unknown',
        failure_reason: 'unknown',
        cause_code: 'ENGINE_INSTALL_FAILED',
        diagnostic_code: expectedCode,
      })
      expect(JSON.stringify(tags)).not.toContain('/private')
      expect(JSON.stringify(tags)).not.toContain(message)
    }
  })

  it('keeps the launch refusal, its cause code finite and cyclic causes safe', () => {
    const cause = Object.assign(new Error('spawn /private/fixture/mlx-server EACCES'), { code: 'EACCES' })
    const startError = new AtomicCoreError(
      'ENGINE_INSTALL_FAILED',
      'mlx-server could not be started.',
      '/private/fixture/mlx-server: spawn EACCES',
      { cause }
    )
    const startTags = diagnosticTags(startError, classifyFailure(startError, install))
    expect(startTags).toMatchObject({
      diagnostic_code: 'MLX_PROBE_START_FAILED',
      diagnostic_cause_code: 'EACCES',
    })
    expect(JSON.stringify(startTags)).not.toContain('/private')
    expect(startError.toJSON()).toEqual({
      code: 'ENGINE_INSTALL_FAILED',
      message: 'mlx-server could not be started.',
      details: '/private/fixture/mlx-server: spawn EACCES',
    })

    const cycleA = new Error('unmapped wrapper /private/fixture/cycle-a')
    const cycleB = Object.assign(new Error('The downloaded mlx-server does not run on this Mac.'), {
      code: 'PRIVATE_CUSTOM_CODE',
      cause: cycleA,
    })
    cycleA.cause = cycleB
    const cycleTags = diagnosticTags(cycleA, classifyFailure(cycleA, install))
    expect(cycleTags).toMatchObject({ diagnostic_code: 'MLX_PROBE_DOES_NOT_RUN' })
    expect(cycleTags['diagnostic_cause_code']).toBeUndefined()
    expect(JSON.stringify(cycleTags)).not.toContain('PRIVATE_CUSTOM_CODE')
    expect(JSON.stringify(cycleTags)).not.toContain('/private')
  })

  it('reports the refusal as before with only finite tags added', () => {
    const capture = vi.fn()
    const observe = failureObserver({ capture })
    const error = new AtomicCoreError(
      'ENGINE_INSTALL_FAILED',
      'The downloaded mlx-server does not run on this Mac.',
      '/private/fixture: exit code 1'
    )
    observe(error, install)
    expect(capture).toHaveBeenCalledTimes(1)
    expect(capture).toHaveBeenCalledWith(
      expect.objectContaining({
        source: 'operation',
        error,
        level: 'error',
      })
    )
    expect(error.code).toBe('ENGINE_INSTALL_FAILED')
    expect(error.message).toBe('The downloaded mlx-server does not run on this Mac.')
  })
})

describe('embedding start bounded diagnostics', () => {
  const restart = { component: 'embedding', operation: 'restart' } as const
  const spawnFailureMessage = 'The embedding engine could not be started.'
  const unreadableGgufMessage = 'The embedding model file is not a readable GGUF.'

  it('tags the embedding engine spawn failure branch for classification', () => {
    const cause = Object.assign(new Error('spawn /private/fixture/llama-server EACCES'), {
      code: 'EACCES',
    })
    const error = new AtomicCoreError(
      'MODEL_LOAD_FAILED',
      spawnFailureMessage,
      '/private/fixture/llama-server: spawn EACCES',
      { cause }
    )
    const diagnostic = classifyFailure(error, restart)
    const tags = diagnosticTags(error, diagnostic)

    // The wrapper code is not a cause candidate: only the innermost `code` is, so an EACCES cause is
    // what makes this branch operational/disk_permission instead of the synthesized `unknown`.
    expect(tags).toMatchObject({
      diagnostic_version: 'core-v1',
      component: 'embedding',
      operation: 'restart',
      failure_category: 'operational',
      failure_reason: 'disk_permission',
      cause_code: 'EACCES',
      diagnostic_code: 'EMBEDDING_SPAWN_FAILED',
      diagnostic_cause_code: 'EACCES',
    })
    expect(JSON.stringify(tags)).not.toContain('/private')
    expect(JSON.stringify(tags)).not.toContain(spawnFailureMessage)
    expect(error.code).toBe('MODEL_LOAD_FAILED')
    expect(error.message).toBe(spawnFailureMessage)
    expect(error.toJSON()).toEqual({
      code: 'MODEL_LOAD_FAILED',
      message: spawnFailureMessage,
      details: '/private/fixture/llama-server: spawn EACCES',
    })
  })

  it('tags an unreadable embedding GGUF for classification', () => {
    const modelPath = '/private/models/embedding.gguf'
    const error = new AtomicCoreError('MODEL_LOAD_FAILED', unreadableGgufMessage, modelPath)
    const tags = diagnosticTags(error, classifyFailure(error, restart))

    expect(tags).toMatchObject({
      diagnostic_version: 'core-v1',
      component: 'embedding',
      operation: 'restart',
      failure_category: 'unknown',
      failure_reason: 'unknown',
      cause_code: 'MODEL_LOAD_FAILED',
      diagnostic_code: 'EMBEDDING_GGUF_UNREADABLE',
    })
    expect(tags['diagnostic_cause_code']).toBeUndefined()
    expect(JSON.stringify(tags)).not.toContain('/private')
    expect(JSON.stringify(tags)).not.toContain(unreadableGgufMessage)
  })

  it('names every non-exit embedding start branch with its own finite code', () => {
    const cases = [
      ['No free port for the embedding model.', 'MODEL_LOAD_FAILED', 'EMBEDDING_NO_FREE_PORT'],
      [
        'The embedding model started but refuses to produce vectors.',
        'MODEL_LOAD_FAILED',
        'EMBEDDING_REFUSED_VECTORS',
      ],
      [
        'The engine started but does not serve embeddings.',
        'EMBEDDING_ENGINE_UNSUPPORTED',
        'EMBEDDING_NOT_SERVED',
      ],
      ['The embedding model does not exist.', 'MODEL_FILE_NOT_FOUND', 'EMBEDDING_MODEL_MISSING'],
      [
        'The embedding model projector does not exist.',
        'MODEL_FILE_NOT_FOUND',
        'EMBEDDING_PROJECTOR_MISSING',
      ],
      ['The embedding model is turned off.', 'EMBEDDING_NOT_CONFIGURED', 'EMBEDDING_DISABLED'],
    ] as const

    for (const [message, code, expectedCode] of cases) {
      const error = new AtomicCoreError(code, message, '/private/fixture/embedding')
      const tags = diagnosticTags(error, classifyFailure(error, restart))
      expect(tags).toMatchObject({ diagnostic_code: expectedCode })
      expect(JSON.stringify(tags)).not.toContain('/private')
      expect(JSON.stringify(tags)).not.toContain(message)
    }
  })

  it('leaves the reported failure unchanged and keeps cyclic causes finite', () => {
    const cycleA = Object.assign(new Error('/private/fixture/cycle-a'), { code: 'PRIVATE_CODE' })
    const cycleB = new Error('/private/fixture/cycle-b', { cause: cycleA })
    cycleA.cause = cycleB
    const cycleTags = diagnosticTags(cycleA, classifyFailure(cycleA, restart))
    expect(cycleTags['diagnostic_code']).toBeUndefined()
    expect(cycleTags['diagnostic_cause_code']).toBeUndefined()
    expect(JSON.stringify(cycleTags)).not.toContain('PRIVATE_CODE')
    expect(JSON.stringify(cycleTags)).not.toContain('/private')

    const capture = vi.fn()
    const observe = failureObserver({ capture })
    const error = new AtomicCoreError(
      'MODEL_LOAD_FAILED',
      spawnFailureMessage,
      '/private/fixture/llama-server: spawn EACCES'
    )
    observe(error, restart)
    expect(capture).toHaveBeenCalledTimes(1)
    expect(capture).toHaveBeenCalledWith(
      expect.objectContaining({
        source: 'operation',
        error,
        level: 'error',
      })
    )
    expect(error.code).toBe('MODEL_LOAD_FAILED')
    expect(error.message).toBe(spawnFailureMessage)
  })
})
