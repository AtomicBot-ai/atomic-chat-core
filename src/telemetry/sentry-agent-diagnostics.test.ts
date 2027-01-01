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

/**
 * A native Docker Engine pull (`src/runtime/container/pull.ts`) reports every branch as the same
 * `IO_ERROR`, which `classifyFailure` leaves at `failure_category`/`failure_reason` `unknown`. The
 * reporting context is exactly what `src/runtime/environment/service.ts` passes for a failed
 * `pull-image` effect.
 */
describe('native Docker image pull bounded diagnostics', () => {
  const download = { component: 'environment', operation: 'download', stage: 'execute' } as const

  it('names the daemon error line of a native Docker image pull', () => {
    // The daemon's own `error` line: registry auth, an unknown manifest, or a full disk on a layer.
    const error = new AtomicCoreError(
      'IO_ERROR',
      'Docker image pull failed.',
      '/private/fixture/registry.example: denied: requested access to the resource is denied'
    )
    const diagnostic = classifyFailure(error, download)
    const tags = diagnosticTags(error, diagnostic)

    expect(tags).toMatchObject({
      diagnostic_version: 'core-v1',
      component: 'environment',
      operation: 'download',
      failure_stage: 'execute',
      failure_category: 'unknown',
      failure_reason: 'unknown',
      cause_code: 'IO_ERROR',
      diagnostic_code: 'DOCKER_PULL_DAEMON_REJECTED',
    })
    expect(tags['diagnostic_cause_code']).toBeUndefined()
    expect(tags['operation_detail']).toBeUndefined()
    expect(JSON.stringify(tags)).not.toContain('/private')
    expect(JSON.stringify(tags)).not.toContain('access to the resource')
    expect(error.code).toBe('IO_ERROR')
    expect(error.message).toBe('Docker image pull failed.')
  })

  it('names a native Docker image pull stream failure', () => {
    // `streamPull` wraps the response stream's `error` without attaching a cause, so the leaf code
    // is still `IO_ERROR` and no OS code exists for the cause tag.
    const error = new AtomicCoreError(
      'IO_ERROR',
      'Docker image pull stream failed.',
      '/private/fixture/docker.sock: read ECONNRESET'
    )
    const diagnostic = classifyFailure(error, download)
    const tags = diagnosticTags(error, diagnostic)

    expect(tags).toMatchObject({
      component: 'environment',
      operation: 'download',
      failure_stage: 'execute',
      failure_category: 'unknown',
      failure_reason: 'unknown',
      cause_code: 'IO_ERROR',
      diagnostic_code: 'DOCKER_PULL_STREAM_FAILED',
    })
    expect(tags['diagnostic_cause_code']).toBeUndefined()
    expect(JSON.stringify(tags)).not.toContain('/private')
    expect(JSON.stringify(tags)).not.toContain('ECONNRESET')

    // A daemon-side `error` line still wins over an unrelated wrapped message.
    const daemon = new AtomicCoreError('IO_ERROR', 'Docker image pull failed.', 'no space left on device', {
      cause: Object.assign(new Error('read EIO'), { code: 'EIO' }),
    })
    expect(diagnosticTags(daemon, classifyFailure(daemon, download))).toMatchObject({
      diagnostic_code: 'DOCKER_PULL_DAEMON_REJECTED',
      diagnostic_cause_code: 'EIO',
    })
  })

  it('names a Docker daemon socket the native pull could not reach', () => {
    const missing = Object.assign(new Error('connect /private/fixture/docker.sock ENOENT'), {
      code: 'ENOENT',
    })
    const error = new AtomicCoreError(
      'IO_ERROR',
      'Could not reach the Docker daemon.',
      'connect ENOENT /private/fixture/docker.sock',
      { cause: missing }
    )
    const tags = diagnosticTags(error, classifyFailure(error, download))

    expect(tags).toMatchObject({
      component: 'environment',
      operation: 'download',
      failure_stage: 'execute',
      cause_code: 'ENOENT',
      diagnostic_code: 'DOCKER_PULL_DAEMON_UNREACHABLE',
      diagnostic_cause_code: 'ENOENT',
    })

    // A cyclic cause chain with an unlisted private code never loops, leaks or invents a cause code.
    const cycleA = Object.assign(new Error('wrapper /private/fixture/cycle-a'), { code: 'PRIVATE_CODE' })
    const cycleB = new AtomicCoreError('IO_ERROR', 'Could not reach the Docker daemon.', undefined, {
      cause: cycleA,
    })
    cycleA.cause = cycleB
    const cycleTags = diagnosticTags(cycleA, classifyFailure(cycleA, download))
    expect(cycleTags).toMatchObject({ diagnostic_code: 'DOCKER_PULL_DAEMON_UNREACHABLE' })
    expect(cycleTags['diagnostic_cause_code']).toBeUndefined()
    expect(JSON.stringify(cycleTags)).not.toContain('PRIVATE_CODE')
    expect(JSON.stringify(cycleTags)).not.toContain('/private')
  })

  it('names a native pull that finished without the image', () => {
    const error = new AtomicCoreError(
      'IO_ERROR',
      'Docker image pull completed but the image is not present locally.',
      'atomic/fixture-engine@sha256:' + 'a'.repeat(64)
    )
    const tags = diagnosticTags(error, classifyFailure(error, download))

    expect(tags).toMatchObject({
      component: 'environment',
      operation: 'download',
      failure_stage: 'execute',
      cause_code: 'IO_ERROR',
      diagnostic_code: 'DOCKER_PULL_IMAGE_NOT_PRESENT',
    })
    expect(JSON.stringify(tags)).not.toContain('sha256')
  })

  it('keeps the native pull refusal and its single report unchanged', () => {
    const capture = vi.fn()
    const observe = failureObserver({ capture })
    const error = new AtomicCoreError('IO_ERROR', 'Docker image pull failed.', 'manifest unknown')
    observe(error, download)

    expect(capture).toHaveBeenCalledTimes(1)
    expect(capture).toHaveBeenCalledWith(
      expect.objectContaining({
        source: 'operation',
        error,
        level: 'error',
        diagnostic: {
          component: 'environment',
          operation: 'download',
          stage: 'execute',
          category: 'unknown',
          reason: 'unknown',
        },
      })
    )
    expect(error.toJSON()).toEqual({
      code: 'IO_ERROR',
      message: 'Docker image pull failed.',
      details: 'manifest unknown',
    })
  })
})
