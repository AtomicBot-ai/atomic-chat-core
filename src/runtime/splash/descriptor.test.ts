import { expect, it } from 'vitest'
import type { SplashVariantDescriptor } from '../../contracts/index.js'
import { parseSplashDescriptor, parseSplashPrepare } from './descriptor.js'

const descriptor: SplashVariantDescriptor = {
  owner: { provider: 'external', model_id: 'external', variant_id: 'q4' },
  model_id: 'splash',
  variant_id: 'q4',
  family: 'Qwen4-35B-A3B',
  format: 'gguf',
  quant: 'Q4_K_M',
  language_only: true,
  files: [],
}

it('accepts a pinned local description and the explicit candidate preparation disposition', () => {
  const request = {
    request_id: 'prepare',
    expected_fingerprint: 'a'.repeat(64),
    descriptor,
    disposition: 'candidate',
  }
  expect(parseSplashPrepare(request)).toEqual(request)
})

it.each(['../model.gguf', '/model.gguf', 'weights\\model.gguf'])(
  'refuses a staging path that escapes the variant: %s',
  (relative_path) => {
    expect(() =>
      parseSplashDescriptor({
        ...descriptor,
        files: [
          {
            group: 'target',
            role: 'weight',
            relative_path,
            size: 12,
            sha256: 'a'.repeat(64),
          },
        ],
      })
    ).toThrow(/path/)
  }
)

it('refuses arbitrary commands and case-insensitive staging aliases', () => {
  expect(() => parseSplashDescriptor({ ...descriptor, command: ['shell'] })).toThrow(/descriptor/)
  const file = {
    group: 'target',
    role: 'weight',
    relative_path: 'model.gguf',
    size: 12,
    sha256: 'a'.repeat(64),
  }
  expect(() =>
    parseSplashDescriptor({ ...descriptor, files: [file, { ...file, relative_path: 'MODEL.GGUF' }] })
  ).toThrow(/duplicate/)
})
