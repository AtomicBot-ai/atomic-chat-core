export const SPLASH_FAMILIES = [
  'Qwen4-35B-A3B',
  'Qwen3.8-27B',
  'Qwen3.6-35B-A3B',
  'Qwen3.5-122B-A10B',
  'Qwen3.8-Flash-Next',
  'Flint',
  'Inkling-2-Mini',
] as const

export const SPLASH_FORMATS = ['gguf', 'mlx', 'modelopt', 'compressed-tensors', 'original'] as const
export const SPLASH_FILE_ROLES = [
  'weight',
  'config',
  'index',
  'tokenizer',
  'template',
  'processor',
  'ple',
  'projector',
  'vision_weight',
  'mask_embedding',
] as const

export type SplashFamily = (typeof SPLASH_FAMILIES)[number]
export type SplashFormat = (typeof SPLASH_FORMATS)[number]
export type SplashFileRole = (typeof SPLASH_FILE_ROLES)[number]

export interface SplashCatalogFile {
  path: string
  role: SplashFileRole
  install_path?: string
}

export interface SplashCatalogSource {
  repo: string
  revision: string
  access: 'public' | 'gated-auto' | 'gated-manual'
  license?: string
  files: Record<string, { size: number; sha256: string }>
}

export interface SplashCatalogFileSet {
  source: string
  files: SplashCatalogFile[]
}

export interface SplashCatalogProfile {
  id: string
  family: SplashFamily
  format: SplashFormat
  quant: string
  card: { model: string; variant?: string } | { id: string; title: string }
  recommended: boolean
  target: SplashCatalogFileSet
  draft: SplashCatalogFileSet
  vision?: { files: SplashCatalogFile[] }
  adapters?: SplashCatalogFileSet[]
}

export interface SplashCatalogCollection {
  header: { schema_version: 1; splash_version: string | null }
  sources: Record<string, SplashCatalogSource>
  profiles: SplashCatalogProfile[]
}

export interface SplashOwnerKey {
  provider: 'llamacpp' | 'llamacpp-upstream' | 'atomic-prism' | 'mlx' | 'strata' | 'splash' | 'external'
  model_id: string
  variant_id: string
}

export type SplashFileGroup = 'target' | 'draft' | 'vision' | 'adapter'

export interface SplashFileInput {
  group: SplashFileGroup
  role: SplashFileRole
  relative_path: string
  size: number
  sha256: string
  /** Absolute path of an already downloaded or explicitly imported file. */
  local_path?: string
  /** Bytes the downloader can resume for this pin. Used only in the transfer estimate. */
  staged_bytes?: number
}

export interface SplashVariantDescriptor {
  owner: SplashOwnerKey
  model_id: string
  variant_id: string
  family: SplashFamily
  format: SplashFormat
  quant: string
  profile_id?: string
  reservation_id?: string
  language_only: boolean
  files: SplashFileInput[]
}

export type SplashCheckRequest =
  { descriptor: SplashVariantDescriptor } | { model_id: string; variant_id?: string; owner?: SplashOwnerKey }

export interface SplashVariantChoice {
  profile_id: string
  format: SplashFormat
  quant: string
  roles: SplashFileRole[]
  vision: boolean
  vision_unavailable_reason?: string
  adapter_sources: string[]
}

export interface SplashCheckResult {
  compatibility: 'metadata-compatible' | 'local-compatible' | 'needs-local-check' | 'incompatible'
  reasons: string[]
  missing_roles: SplashFileRole[]
  choices?: SplashVariantChoice[]
  owner: SplashOwnerKey
  disk: {
    transfer_bytes: number
    verification_required_bytes: number
    source: 'declared-files'
    volumes?: Array<{
      device: string
      transfer_bytes: number
      staging_bytes: number
      retained_bytes: number
      peak_bytes: number
      required_free_bytes: number
      available_bytes: number | null
      shortfall_bytes: number | null
    }>
  }
  memory:
    | {
        source: 'unknown'
        host_unified_bytes?: number
        requested_context_tokens?: number
        requested_concurrent_requests?: number
        warning: string
      }
    | {
        source: 'splash-status'
        max_context_tokens: number
        limiting_factor?: 'model' | 'memory' | 'disk'
        metal_allocated_bytes?: number
        concurrent_requests?: number
      }
  draft_key?: string
  fingerprint: string | null
  owner_version?: string | null
}

export interface SplashPrepareRequest {
  request_id: string
  expected_fingerprint: string
  rebind_from?: string
  disposition?: 'binding' | 'candidate'
  descriptor: SplashVariantDescriptor
}

export interface SplashBinding {
  /** Stable routing ID for this exact owner and variant in the desktop snapshot. */
  launch_id?: string
  model_id: string
  variant_id: string
  owner: SplashOwnerKey
  fingerprint: string
  release_id: string
  draft_key?: string
}

export interface SplashOperation {
  operation_id: string
  request_id: string
  model_id: string
  variant_id: string
  revision: number
  phase: 'verifying' | 'preparing' | 'prepared-candidate' | 'installed' | 'failed' | 'cancelled'
  error: { code: string; message: string } | null
  result: SplashBinding | null
}

export interface SplashSessionProgress {
  model_id: string
  variant_id: string
  generation: string
  phase: 'starting' | 'loading' | 'warming' | 'ready' | 'recovering' | 'failed'
  completed?: number
  total?: number
  failure?: string
}

export type SplashMaintenanceRequest = {
  request_id: string
  owner: SplashOwnerKey
} & (
  | { action: 'install'; expected_version?: never }
  | { action: 'detach'; expected_version: string; binding: { model_id: string; variant_id: string } }
  | { action: 'remove'; expected_version: string }
  | { action: 'replace'; expected_version: string; candidate_operation_id?: never; candidate_version?: never }
  | { action: 'replace'; expected_version: string; candidate_operation_id: string; candidate_version: string }
)

export interface SplashReplacementRegistry {
  owner: SplashOwnerKey
  expected_version: string
}

export interface SplashRegistryUpdate extends SplashReplacementRegistry {
  model_yml: string
}

export interface SplashReplacementPlan {
  descriptors: SplashVariantDescriptor[]
  registries: SplashReplacementRegistry[]
}

export interface SplashInstallStage {
  candidate_operation_id: string
  additional_candidate_operation_ids?: string[]
  secondary_registry_updates?: SplashRegistryUpdate[]
  /** Exact UTF-8 bytes the owner will atomically publish after the commit decision. */
  model_yml: string
}

export interface SplashMaintenance {
  operation_id: string
  request_id: string
  revision: number
  owner: SplashOwnerKey
  action: SplashMaintenanceRequest['action']
  dependencies: SplashBinding[]
  phase: 'reserved' | 'awaiting-confirmation' | 'stopping' | 'authorized' | 'decided' | 'finished'
  generation_path?: string
  decision: 'commit' | 'rollback' | null
}

export interface SplashMaintenanceConfirmation {
  revision: number
  dependencies: SplashBinding[]
  executor_pid?: number
  /** A UUID saved before confirmation for a reserved generation or source removal. */
  permit?: string
}

export interface SplashMaintenanceAuthorization extends SplashMaintenance {
  permit?: string
}

export interface SplashMaintenanceDecisionRequest {
  permit: string
  ready: boolean
}

export interface SplashMaintenanceFinishRequest {
  permit: string
  executor_pid?: number
}
