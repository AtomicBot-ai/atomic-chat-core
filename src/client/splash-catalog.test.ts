import { expect, it } from 'vitest'
import baseline from './model-catalog-baseline.json' with { type: 'json' }
import fixture from '../../test/fixtures/splash/catalog-collection.json' with { type: 'json' }
import { parseAtomicModelCatalog, projectAtomicModelCollection, projectSplashCollection } from './index.js'

function catalog() {
  const raw = structuredClone(baseline)
  return {
    ...raw,
    collections: { ...raw.collections, 'splash-models': structuredClone(fixture) },
  }
}

it('keeps old projections intact and treats the absent collection as empty', () => {
  const old = parseAtomicModelCatalog(baseline)
  const next = parseAtomicModelCatalog(catalog())
  expect(projectSplashCollection(old).profiles).toEqual([])
  expect(projectAtomicModelCollection(next, 'recommended')).toEqual(
    projectAtomicModelCollection(old, 'recommended')
  )
  const { profiles, sources } = projectSplashCollection(next)
  expect(profiles).toHaveLength(3)
  expect(
    profiles.filter((profile) => profile.target.files.some((file) => file.role === 'ple')).map(({ id }) => id)
  ).toEqual(['qwen4-shared-ple-bf16', 'qwen4-shared-ple-q8'])
  const flash = profiles.find(({ id }) => id === 'flash-mlx')!
  expect(flash.card).toMatchObject({ id: 'hf:mlx-community/qwen3.8-flash-next-4bit' })
  expect(sources[flash.target.source]?.files[flash.target.files[0]!.path]?.sha256).toMatch(/^[a-f0-9]{64}$/)
})

it.each([
  ['wrong-draft', /incorrect DFlash2 family/],
  ['missing-shard', /incorrect split GGUF/],
  ['unsupported-quant', /unsupported profile/],
  ['missing-tokenizer', /missing checkpoint config or tokenizer/],
] as const)('rejects a recommendation with %s', (mode, message) => {
  const raw = catalog()
  const { profiles } = raw.collections['splash-models']
  const flash = profiles.find(({ id }) => id === 'flash-mlx')!
  const gguf = profiles.find(({ id }) => id === 'qwen4-shared-ple-q8')!
  if (mode === 'wrong-draft') flash.draft = gguf.draft
  if (mode === 'missing-shard') gguf.target.files.pop()
  if (mode === 'unsupported-quant') gguf.quant = 'PTQ1_0'
  if (mode === 'missing-tokenizer')
    flash.target.files = flash.target.files.filter(({ role }) => role !== 'tokenizer')
  expect(() => parseAtomicModelCatalog(raw)).toThrow(message)
})
