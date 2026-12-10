import { expect, it } from 'vitest'
import type { SplashCatalogCollection, SplashVariantDescriptor } from '../../contracts/index.js'
import collection from '../../../test/fixtures/splash/catalog-collection.json' with { type: 'json' }
import { matchesSplashProfile, splashProfileChoices } from './profile.js'

it('accepts a pinned PLE plan and does not qualify substituted bytes or the wrong draft', () => {
  const shelf = collection as SplashCatalogCollection
  const profile = shelf.profiles.find(({ id }) => id === 'qwen4-shared-ple-q8')!
  const descriptor: SplashVariantDescriptor = {
    owner: { provider: 'splash', model_id: 'qwen', variant_id: 'q8' },
    model_id: 'qwen',
    variant_id: 'q8',
    family: profile.family,
    format: profile.format,
    quant: profile.quant,
    profile_id: profile.id,
    language_only: true,
    files: ['target', 'draft'].flatMap((set) => {
      const group = set as 'target' | 'draft'
      return profile[group].files.map((file) => ({
        group,
        role: file.role,
        relative_path: file.install_path ?? file.path,
        ...shelf.sources[profile[group].source]!.files[file.path]!,
      }))
    }),
  }
  expect(matchesSplashProfile(descriptor, shelf)).toBe(true)
  descriptor.files[1]!.sha256 = 'f'.repeat(64)
  expect(matchesSplashProfile(descriptor, shelf)).toBe(false)
})

it('exposes both PLE plans of the same card and the reason vision is unavailable', () => {
  const shelf = collection as SplashCatalogCollection
  expect(splashProfileChoices('qwen4-shared-ple-q8', shelf)).toEqual([
    expect.objectContaining({
      profile_id: 'qwen4-shared-ple-bf16',
      roles: expect.arrayContaining(['ple']),
      vision: false,
    }),
    expect.objectContaining({
      profile_id: 'qwen4-shared-ple-q8',
      roles: expect.arrayContaining(['ple']),
      vision_unavailable_reason: expect.any(String),
    }),
  ])
  const second = shelf.profiles.find(({ id }) => id === 'qwen4-shared-ple-q8')!
  const withVision = {
    ...shelf,
    profiles: shelf.profiles.map((profile) =>
      profile === second
        ? { ...profile, vision: { files: [{ path: 'mmproj.gguf', role: 'projector' as const }] } }
        : profile
    ),
  }
  expect(splashProfileChoices(second.id, withVision)[1]).toMatchObject({
    vision: true,
    roles: expect.arrayContaining(['projector']),
  })
})
