/** Internal diagnostic vocabulary. Never part of ErrorBody or persisted operation state. */
export const DIAGNOSTIC_VERSION = 'core-v1'
export const FAILURE_CATEGORIES = ['expected', 'operational', 'defect', 'unknown'] as const
export const FAILURE_COMPONENTS = [
  'core',
  'http',
  'runtime',
  'diffusion',
  'audio',
  'decision',
  'embedding',
  'downloads',
  'backend',
  'environment',
  'remote_access',
] as const
export const FAILURE_OPERATIONS = [
  'startup',
  'request',
  'event',
  'load',
  'inference',
  'exit',
  'restart',
  'job',
  'download',
  'install',
  'setup',
  'update',
  'remove',
  'tunnel',
] as const
export const FAILURE_STAGES = [
  'validate',
  'prepare',
  'spawn',
  'load',
  'ready',
  'runtime',
  'execute',
  'stop',
  'persist',
] as const
export const FAILURE_OPERATION_DETAILS = [
  'device_probe_timeout',
  'device_probe_spawn_failed',
  'device_probe_nonzero_exit',
  'device_probe_missing_header',
  'mlx_binary_unresolved',
  'mlx_explicit_binary_missing',
  'mlx_resolved_binary_missing',
  'mlx_resources_binary_missing',
  'foundry_local_library_not_loaded',
  'foundry_local_host_stopped_before_ready',
  'llamacpp_argument_rejected',
  'llamacpp_unclassified_exit',
  'litert_lm_library_not_loaded',
  'litert_lm_host_stopped_before_ready',
  'docker_pull_daemon_rejected',
  'docker_pull_curl_failed',
  'docker_pull_no_exit_code',
  'docker_pull_image_not_present',
] as const
export const FAILURE_REASONS = [
  'cancelled',
  'invalid_request',
  'not_configured',
  'not_found',
  'busy',
  'unsupported',
  'authentication',
  'out_of_memory',
  'disk_full',
  'disk_permission',
  'disk_file_locked',
  'disk_path_too_long',
  'disk_fs_limit',
  'disk_device_lost',
  'disk_io',
  'network',
  'timeout',
  'upstream',
  'integrity',
  'compute',
  'internal',
  'native_crash',
  'process_exit',
  'unknown',
] as const
export const NATIVE_FAILURES = [
  'native_crash',
  'sigsegv',
  'sigabrt',
  'sigkill',
  'access_violation',
  'stack_overflow',
  'assertion',
  'oom',
  'exit',
] as const

export interface FailureDiagnostic {
  category?: (typeof FAILURE_CATEGORIES)[number]
  component: (typeof FAILURE_COMPONENTS)[number]
  operation: (typeof FAILURE_OPERATIONS)[number]
  stage?: (typeof FAILURE_STAGES)[number]
  operationDetail?: (typeof FAILURE_OPERATION_DETAILS)[number]
  reason?: (typeof FAILURE_REASONS)[number]
  nativeFailure?: (typeof NATIVE_FAILURES)[number]
  engineVersion?: string
  exitCode?: number | null
  signal?: number | string | null
}

/** Observers must not throw or change the operation's result. The owner injects a safe observer. */
export type FailureObserver = (error: unknown, diagnostic: FailureDiagnostic) => void
