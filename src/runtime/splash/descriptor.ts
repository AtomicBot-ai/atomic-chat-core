import { isAbsolute, posix } from 'node:path'
import { AtomicCoreError, SPLASH_FAMILIES, SPLASH_FILE_ROLES, SPLASH_FORMATS } from '../../contracts/index.js'
import type {
  SplashFileInput,
  SplashOwnerKey,
  SplashPrepareRequest,
  SplashVariantDescriptor,
} from '../../contracts/index.js'

const providers = ['llamacpp', 'llamacpp-upstream', 'atomic-prism', 'mlx', 'strata', 'splash', 'external']
const fileGroups = ['target', 'draft', 'vision', 'adapter']
const id = (value: unknown) =>
  typeof value === 'string' &&
  value.length > 0 &&
  value.length <= 256 &&
  ![...value].some((char) => char.charCodeAt(0) < 32)
const digest = (value: unknown) => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value)
const relativePath = (value: unknown) =>
  typeof value === 'string' &&
  value.length <= 1024 &&
  !/[\\:]/.test(value) &&
  ![...value].some((char) => char.charCodeAt(0) < 32) &&
  value.split('/').every((part) => part !== '' && part !== '.' && part !== '..')

function expect(value: unknown, detail: string): asserts value {
  if (!value) throw new AtomicCoreError('INVALID_ARGUMENT', `Invalid Splash ${detail}.`)
}

function object(value: unknown, keys: string[], label: string, optional: string[] = []) {
  expect(value !== null && typeof value === 'object' && !Array.isArray(value), label)
  const result = value as Record<string, unknown>
  expect(
    keys.every((key) => Object.hasOwn(result, key)) &&
      Object.keys(result).every((key) => keys.includes(key) || optional.includes(key)),
    label
  )
  return result
}

// The two llama.cpp providers share the same registry. Prism has its own runtime identity.
export function sharesSplashRegistry(left: SplashOwnerKey, right: SplashOwnerKey): boolean {
  const registry = (provider: SplashOwnerKey['provider']) =>
    provider === 'llamacpp' ? 'llamacpp-upstream' : provider
  return (
    left.model_id === right.model_id &&
    left.provider !== 'external' &&
    registry(left.provider) === registry(right.provider)
  )
}

/** Splash accepts the directory containing the pinned local adapter pair. */
export function splashLoopAdapterDirectory(descriptor: SplashVariantDescriptor): string | undefined {
  const files = descriptor.files.filter(({ group }) => group === 'adapter')
  if (descriptor.family !== 'Qwen4-35B-A3B' || files.length !== 2) return
  const config = files.find(
    ({ role, relative_path }) =>
      role === 'config' && posix.basename(relative_path) === 'loop_adapter_mlx.json'
  )
  const weight = files.find(
    ({ role, relative_path }) =>
      role === 'weight' && posix.basename(relative_path) === 'loop_adapter_mlx.safetensors'
  )
  if (!config || !weight) return
  const directory = posix.dirname(config.relative_path)
  if (directory === posix.dirname(weight.relative_path)) return directory
}

export function parseSplashOwner(raw: unknown): SplashOwnerKey {
  const owner = object(raw, ['provider', 'model_id', 'variant_id'], 'owner')
  expect(
    id(owner.model_id) && id(owner.variant_id) && providers.includes(owner.provider as string),
    'owner identity'
  )
  return { ...owner } as unknown as SplashOwnerKey
}

export function parseSplashDescriptor(value: unknown): SplashVariantDescriptor {
  const descriptor = object(
    value,
    ['owner', 'model_id', 'variant_id', 'family', 'format', 'quant', 'language_only', 'files'],
    'descriptor',
    ['profile_id', 'reservation_id']
  )
  parseSplashOwner(descriptor.owner)
  expect(
    id(descriptor.model_id) &&
      id(descriptor.variant_id) &&
      id(descriptor.quant) &&
      (descriptor.profile_id === undefined || id(descriptor.profile_id)) &&
      (descriptor.reservation_id === undefined || id(descriptor.reservation_id)) &&
      (SPLASH_FAMILIES as readonly unknown[]).includes(descriptor.family) &&
      (SPLASH_FORMATS as readonly unknown[]).includes(descriptor.format) &&
      typeof descriptor.language_only === 'boolean' &&
      Array.isArray(descriptor.files) &&
      descriptor.files.length <= 4096,
    'variant identity or file list'
  )
  const seen = new Set<string>()
  for (const raw of descriptor.files as unknown[]) {
    const file = object(raw, ['group', 'role', 'relative_path', 'size', 'sha256'], 'file input', [
      'local_path',
      'staged_bytes',
    ])
    expect(
      fileGroups.includes(file.group as string) &&
        (SPLASH_FILE_ROLES as readonly unknown[]).includes(file.role) &&
        relativePath(file.relative_path) &&
        positiveBytes(file.size) &&
        (file.staged_bytes === undefined ||
          (typeof file.staged_bytes === 'number' &&
            Number.isSafeInteger(file.staged_bytes) &&
            file.staged_bytes >= 0 &&
            file.staged_bytes < file.size)) &&
        digest(file.sha256) &&
        (file.local_path === undefined ||
          (typeof file.local_path === 'string' &&
            file.local_path.length <= 4096 &&
            ![...file.local_path].some((char) => char.charCodeAt(0) < 32) &&
            isAbsolute(file.local_path))),
      'file input path, size, hash or role'
    )
    const key = `${String(file.group)}/${String(file.relative_path).normalize('NFD').toLowerCase()}`
    expect(!seen.has(key), 'duplicate file input')
    seen.add(key)
  }
  expect(
    Number.isSafeInteger((descriptor.files as SplashFileInput[]).reduce((sum, file) => sum + file.size, 0)),
    'declared size'
  )
  return structuredClone(descriptor) as unknown as SplashVariantDescriptor
}

const positiveBytes = (value: unknown): value is number =>
  typeof value === 'number' && value > 0 && Number.isSafeInteger(value)

export function parseSplashPrepare(value: unknown): SplashPrepareRequest {
  const body = object(value, ['request_id', 'expected_fingerprint', 'descriptor'], 'preparation request', [
    'disposition',
    'rebind_from',
  ])
  expect(
    id(body.request_id) &&
      digest(body.expected_fingerprint) &&
      (body.rebind_from === undefined || (digest(body.rebind_from) && body.disposition !== 'candidate')) &&
      (body.disposition === undefined || body.disposition === 'binding' || body.disposition === 'candidate'),
    'preparation identity'
  )
  const descriptor = parseSplashDescriptor(body.descriptor)
  expect(
    descriptor.reservation_id === undefined || body.disposition === 'candidate',
    'reserved preparation disposition'
  )
  return { ...body, descriptor } as SplashPrepareRequest
}
