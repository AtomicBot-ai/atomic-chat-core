import type { FailureDiagnostic } from './diagnostics.js'
/**
 * Error codes shared with the Atomic Chat app. The app matches on `code` verbatim
 * (`extractModelErrorMessage`, `classifyDownloadFailure`), so these strings are a wire contract.
 *
 * Source of truth in the app: src-tauri/plugins/tauri-plugin-llamacpp-upstream/src/error.rs,
 * src-tauri/src/core/downloads/disk.rs, src-tauri/src/core/server/proxy.rs.
 */

/** Runtime / model-load codes (Rust `ErrorCode`, `#[serde(rename_all = "SCREAMING_SNAKE_CASE")]`). */
const RUNTIME_CODES = [
  'BINARY_NOT_FOUND',
  'MODEL_LOAD_FAILED',
  'MODEL_FILE_NOT_FOUND',
  'MODEL_LOAD_TIMED_OUT',
  /** The user stopped a load before the engine reported ready (the plugins' `ModelLoadCancelled`). */
  'MODEL_LOAD_CANCELLED',
  'INVALID_ARGUMENT',
  'IO_ERROR',
  'INTERNAL_ERROR',
  'DEVICE_LIST_PARSE_FAILED',
  'OS_VERSION_UNSUPPORTED',
  'OUT_OF_MEMORY',
  'MODEL_ARCH_NOT_SUPPORTED',
  'MULTIMODAL_PROJECTOR_LOAD_FAILED',
  'MODEL_FILE_CORRUPT',
  'LLAMA_CPP_PROCESS_ERROR',
  /**
   * The GPU build cannot run on this card or driver: CUDA "the provided PTX was compiled with an
   * unsupported toolchain" or "no kernel image is available". Core retries the load once on another
   * installed build and remembers the bad one for this machine.
   */
  'GPU_BACKEND_INCOMPATIBLE',
  /**
   * Windows could not start the engine at all: a missing DLL (0xC0000135), a bad image (0xC000007B)
   * or a DLL that failed to initialise (0xC0000142). Usually an incomplete or quarantined build.
   */
  'ENGINE_BINARY_BROKEN',
  /** The engine hit a CPU instruction this machine does not have (0xC000001D, illegal instruction). */
  'CPU_INSTRUCTION_UNSUPPORTED',
  /** MLX plugin (`tauri-plugin-mlx/src/error.rs`): an mlx-server failure no pattern explained. */
  'MLX_PROCESS_ERROR',
  /** Foundation Models plugin (`tauri-plugin-foundation-models/src/error.rs`). */
  'FOUNDATION_MODELS_UNAVAILABLE',
  /** Foundry Local (change `add-foundry-local`): the variant's accelerator is not prepared yet. */
  'FOUNDRY_LOCAL_ACCELERATOR_NOT_PREPARED',
  /** Foundry Local: the variant's accelerator or device does not exist on this platform. */
  'FOUNDRY_LOCAL_VARIANT_UNSUPPORTED',
  /** Foundry Local: the host process failed, or the library inside it did. */
  'FOUNDRY_LOCAL_HOST_ERROR',
  /** LiteRT-LM (change `add-litert-lm-runtime`): the host process failed, or the library inside it did. */
  'LITERT_LM_HOST_ERROR',
  /** LiteRT-LM: the variant's backend or target NPU does not run on this platform or in this file. */
  'LITERT_LM_VARIANT_UNSUPPORTED',
  /** LiteRT-LM: an NPU variant needs the OpenVINO accelerator prepared first. */
  'LITERT_LM_ACCELERATOR_NOT_PREPARED',
  /** LiteRT-LM: the file needs a newer LiteRT-LM than the active build; `details` names the version. */
  'LITERT_LM_MODEL_REQUIRES_NEWER_ENGINE',
  /** GenieX (change `add-geniex-runtime`): the host process failed, or the library inside it did; the message is the library's. */
  'GENIEX_HOST_ERROR',
  'FASTFLOWLM_ENGINE_NOT_INSTALLED',
  'FASTFLOWLM_LOCAL_ONLY_MISMATCH',
  'FASTFLOWLM_INVALID_INSTALLATION',
  'FASTFLOWLM_ENVIRONMENT_NOT_READY',
  'FASTFLOWLM_DEVICE_BUSY',
  'FASTFLOWLM_TIMEOUT',
  'FASTFLOWLM_PROCESS_CRASH',
  /** GenieX: the bundle is for another chip, the device is not for this plugin, or the library found no such device. */
  'GENIEX_VARIANT_UNSUPPORTED',
  /** GenieX: the bundle needs a newer GenieX than the active build; `details` names the version. */
  'GENIEX_MODEL_REQUIRES_NEWER_ENGINE',
  'SERVER_START_FAILED',
  'SERVER_START_TIMED_OUT',
  'PROCESS_ERROR',
] as const
export type RuntimeErrorCode = (typeof RUNTIME_CODES)[number]

/**
 * Codes raised by the TypeScript extension layer of the app (coded `Error.code` own-properties);
 * the web-app maps them to actionable toasts. Source: extensions/llamacpp-upstream-extension/src/index.ts:173-204, util.ts:49.
 */
const EXTENSION_CODES = [
  'MODEL_SHARDS_INCOMPLETE',
  'CPU_NO_AVX',
  'BACKEND_TAG_UNRESOLVED',
  'BACKEND_INSUFFICIENT_DISK_SPACE',
  'TRANSCRIPTION_MODEL_MISSING',
  'TRANSCRIPTION_UNSUPPORTED',
] as const
export type ExtensionErrorCode = (typeof EXTENSION_CODES)[number]

/** Codes raised by the core itself (new; not present in the Rust app). */
const CORE_CODES = [
  'CORE_ALREADY_RUNNING',
  'CORE_NOT_RUNNING',
  'CORE_START_FAILED',
  'CORE_PROTOCOL_MISMATCH',
  'ALREADY_MIGRATED',
  'NO_MODEL_LOADED',
  'MODEL_NOT_LOADED',
  'MODEL_NOT_FOUND',
  'PROVIDER_NOT_FOUND',
  'UNAUTHORIZED',
  'FORBIDDEN_HOST',
  /** No ChatGPT subscription is connected, or its sign-in expired and needs doing again. */
  'AUTH_REQUIRED',
  /** A sign-in did not complete: the browser reported an error, `state` did not match, or the code exchange failed. */
  'AUTH_FAILED',
  'AUTH_CANCELLED',
  /** An external service (a token endpoint, the subscription API) could not be reached or refused. */
  'UPSTREAM_ERROR',
  /** A tunnel needs a running public server to point at. */
  'REMOTE_ACCESS_SERVER_STOPPED',
  /** The tunnel is being stopped; ask again once it is down. */
  'REMOTE_ACCESS_OPERATION_IN_PROGRESS',
  /** A previous tunnel could not be confirmed dead; only Stop is offered until it is. */
  'REMOTE_ACCESS_STOP_FAILED',
  /** The decision model is turned off, or no model file is configured for it. */
  'DECISION_NOT_CONFIGURED',
  /** No installed engine build serves `llama-server --decision` (API version 1). */
  'DECISION_ENGINE_UNSUPPORTED',
  /** The decision model is not running right now (starting, failed or stopped). */
  'DECISION_UNAVAILABLE',
  /** `decision.model_path` is a folder that lacks files of a laya checkpoint; `details` lists them. */
  'DECISION_CHECKPOINT_INCOMPLETE',
  /** A decision model was asked to load as a chat or embedding session; it runs only in the decision module. */
  'DECISION_MODEL_NOT_CHAT',
  /** The embedding model is turned off, or no model file is configured for it. */
  'EMBEDDING_NOT_CONFIGURED',
  /** No installed llama.cpp build is new enough for the embedding model; the message names the build. */
  'EMBEDDING_ENGINE_UNSUPPORTED',
  /** The embedding model is not running right now (starting, failed or stopped). */
  'EMBEDDING_UNAVAILABLE',
  /** `embedding.model_path` is not an embedding GGUF (a chat, decision or reranker model). */
  'EMBEDDING_MODEL_NOT_EMBEDDING',
  /**
   * The file cannot run on the requested engine (a PrismML-only Bonsai file on stock llama.cpp, or a
   * build too old for it); `details` is the JSON compatibility verdict. Never retried elsewhere.
   */
  'MODEL_ENGINE_INCOMPATIBLE',
  /** A legacy layout no current engine runs (Bonsai Q2_0 group-128); `details` names the replacement. */
  'MODEL_FORMAT_LEGACY',
  /** Another install of the same engine build (sd.cpp, MLX) is running; wait for it. */
  'ENGINE_INSTALL_IN_PROGRESS',
  /**
   * `POST /backends/atomic-prism/catalog` with `requires`/`min_build`: no build this machine can run
   * meets them; `details` is `{requires, min_build}` as asked (change close-cli-core-gaps, D2).
   */
  'BACKEND_BUILD_UNAVAILABLE',
] as const
export type CoreErrorCode = (typeof CORE_CODES)[number]

/**
 * Image generation (`tauri-plugin-atomic-diffusion/src/error.rs`, `NativeDiffusionErrorCode` in the
 * web app). `lib/diffusion/errors.ts` matches on them. Three are spelled like codes above and are
 * shared with them: `MODEL_LOAD_FAILED`, `MODEL_NOT_LOADED`, `OUT_OF_MEMORY`.
 */
export const DIFFUSION_ERROR_CODES = [
  'ENGINE_MISSING',
  /** The installed engine build is too old for the family being loaded (Qwen Image 2.1, Krea 2 Turbo). */
  'ENGINE_UPDATE_REQUIRED',
  'ENGINE_INSTALL_FAILED',
  'ENGINE_CRASHED',
  'MODEL_MISSING',
  'SIDE_FILE_MISSING',
  'MODEL_LOAD_FAILED',
  'MODEL_INCOMPATIBLE',
  'MODEL_NOT_LOADED',
  'OUT_OF_MEMORY',
  'UNSUPPORTED_BACKEND',
  'UNSUPPORTED_WORKFLOW',
  'INVALID_DIMENSIONS',
  'INVALID_REQUEST',
  /** sd.cpp returned an image that is not one: unreadable, or a blank all-black/all-white frame. */
  'INVALID_OUTPUT',
  'JOB_BUSY',
  'JOB_NOT_FOUND',
  'QUEUE_FULL',
  'CANCELLED',
  'DISK_FULL',
  'BACKEND_IN_USE',
  'NOT_CONFIGURED',
  'INTERNAL',
  /** Remote media (cloud and self-hosted providers): the provider or the model is not set up here. */
  'REMOTE_NOT_CONFIGURED',
  /** The provider refused the key, or the account may not use the model. */
  'REMOTE_AUTH_FAILED',
  /** The provider refused the request as malformed or unsupported; `details` carries its words. */
  'REMOTE_REJECTED',
  /** The provider's safety filter refused the prompt, an input image or the result. */
  'REMOTE_CONTENT_BLOCKED',
  'REMOTE_RATE_LIMITED',
  /** Out of credit, or over a spending limit. */
  'REMOTE_QUOTA',
  /** The provider could not be reached, or answered with a server error. */
  'REMOTE_UNAVAILABLE',
  'REMOTE_TIMEOUT',
  /** The model cannot do what was asked (a workflow, an input it does not take). */
  'REMOTE_UNSUPPORTED',
] as const
export type DiffusionErrorCode = (typeof DIFFUSION_ERROR_CODES)[number]

/**
 * Audio generation (`src/contracts/audio.ts`), camelCase bodies like diffusion's. Codes shared with
 * the image list keep its spelling and meaning; `UNSUPPORTED_MODE` and `REQUEST_REJECTED` are audio's.
 */
export const AUDIO_ERROR_CODES = [
  'ENGINE_MISSING',
  'ENGINE_INSTALL_FAILED',
  'ENGINE_CRASHED',
  /** The core is shutting down; the audio subsystem refuses new work (`EMBEDDING_UNAVAILABLE`, `DECISION_UNAVAILABLE`). */
  'AUDIO_UNAVAILABLE',
  'MODEL_MISSING',
  'MODEL_LOAD_FAILED',
  /** The engine served something other than the family and task the load asked for. */
  'MODEL_INCOMPATIBLE',
  'MODEL_NOT_LOADED',
  'OUT_OF_MEMORY',
  'UNSUPPORTED_BACKEND',
  /** The loaded model serves another mode than the job asks for. */
  'UNSUPPORTED_MODE',
  'INVALID_REQUEST',
  /** audio.cpp refused the request (a missing reference voice, an option the family does not take); `details` carries its words. */
  'REQUEST_REJECTED',
  /** The engine answered with something that is not a WAV. */
  'INVALID_OUTPUT',
  'JOB_BUSY',
  'JOB_NOT_FOUND',
  'CANCELLED',
  'DISK_FULL',
  'BACKEND_IN_USE',
  'INTERNAL',
] as const
export type AudioErrorCode = (typeof AUDIO_ERROR_CODES)[number]

/**
 * Managed text runtimes: the container environment, its durable setup operations and the GPU
 * residency rule (`src/contracts/environment.ts`). Proposed; nothing raises these yet. Ported
 * selectively from `origin/feat/tenzor-rt` @ `632b934` (design D1; see `docs/decisions/`).
 *
 * `MODEL_INCOMPATIBLE` is spelled like the image-generation code above and shared with it — the
 * meaning is the same, a checkpoint this engine cannot load. `OUT_OF_MEMORY`, `INVALID_ARGUMENT`,
 * `IO_ERROR`, `UNAUTHORIZED`, `UPSTREAM_ERROR` and `MODEL_LOAD_CANCELLED` are reused from the lists
 * above rather than restated here.
 */
export const MANAGED_ERROR_CODES = [
  /** Another mutation owns this environment, or the request conflicts with the running operation. */
  'MANAGED_OPERATION_CONFLICT',
  'MANAGED_OPERATION_NOT_FOUND',
  /** The caller's `expected_revision` is not the operation's current one. */
  'MANAGED_REVISION_CONFLICT',
  'MANAGED_CONSENT_REQUIRED',
  /** The host changed under an operation awaiting consent; the old approval no longer applies. */
  'MANAGED_PLAN_CHANGED',
  'MANAGED_HOST_STEP_INVALID',
  'MANAGED_PREREQUISITE_BLOCKED',
  'MANAGED_ADAPTER_UNAVAILABLE',
  /** A recorded container, distribution or process is not the one this core owns. */
  'MANAGED_IDENTITY_MISMATCH',
  /** A stop could not be confirmed, so the GPU reservation is deliberately still held. */
  'MANAGED_STOP_UNCONFIRMED',
  'MANAGED_RESOURCE_IN_USE',
  'MANAGED_METADATA_INVALID',
  /** A different receipt arrived for a nonce that was already consumed. */
  'MANAGED_RECEIPT_CONFLICT',
  'MANAGED_ELEVATION_DECLINED',
  /** Linux: the `docker` group membership takes effect at the user's next sign-in. */
  'MANAGED_RELOGIN_REQUIRED',
  'MANAGED_REBOOT_REQUIRED',
  /** Shared with image generation: this engine cannot load that checkpoint. */
  'MODEL_INCOMPATIBLE',
  /** Another local model holds the GPU and could not be evicted. Never an eviction by force. */
  'GPU_BUSY',
  /** The caller addressed a session generation that has since been replaced. */
  'SESSION_GENERATION_STALE',
] as const
export type ManagedErrorCode = (typeof MANAGED_ERROR_CODES)[number]

/** The wire code type and the telemetry allow-list share the same browser-safe catalog. */
export const ERROR_CODES = [
  ...RUNTIME_CODES,
  ...EXTENSION_CODES,
  ...CORE_CODES,
  ...DIFFUSION_ERROR_CODES,
  ...AUDIO_ERROR_CODES,
  ...MANAGED_ERROR_CODES,
  'SPLASH_OPERATION_CONFLICT',
] as const
export type ErrorCode = (typeof ERROR_CODES)[number]

/**
 * Disk-failure tags. Rendered into the error message as `Error: [<tag>] <detail>`; the app's
 * telemetry parses the tag out of the string. Byte-identical with `disk.rs`.
 */
export const DISK_ERROR_TAGS = [
  'disk_full',
  'disk_permission',
  'disk_file_locked',
  'disk_path_too_long',
  'disk_device_lost',
  'disk_io',
  /** The volume cannot hold a file this large: FAT/FAT32 stops at 4 GiB − 1 bytes. */
  'disk_fs_limit',
] as const
export type DiskErrorTag = (typeof DISK_ERROR_TAGS)[number]

/** Wire shape of every error the core returns over HTTP / stdout. */
export interface ErrorBody {
  code: ErrorCode
  message: string
  details?: string
}

export interface AtomicCoreErrorOptions {
  cause?: unknown
  diagnostic?: FailureDiagnostic
}

export class AtomicCoreError extends Error {
  readonly code: ErrorCode
  readonly details: string | undefined
  declare readonly diagnostic?: FailureDiagnostic

  constructor(code: ErrorCode, message: string, details?: string, options?: AtomicCoreErrorOptions) {
    super(message, options && 'cause' in options ? { cause: options.cause } : undefined)
    this.name = 'AtomicCoreError'
    this.code = code
    this.details = details
    if (options?.diagnostic)
      Object.defineProperty(this, 'diagnostic', { value: Object.freeze({ ...options.diagnostic }) })
  }

  toJSON(): ErrorBody {
    return this.details === undefined
      ? { code: this.code, message: this.message }
      : { code: this.code, message: this.message, details: this.details }
  }

  static fromBody(body: ErrorBody): AtomicCoreError {
    return new AtomicCoreError(body.code, body.message, body.details)
  }
}
