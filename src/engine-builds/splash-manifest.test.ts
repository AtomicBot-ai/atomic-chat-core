import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { expect, it, vi } from 'vitest'
import fixture from '../../test/fixtures/splash/manifest.json' with { type: 'json' }
import { dataLayout } from '../config/index.js'
import { loadHostModelCatalog } from '../models/index.js'
import { EngineManifestSource, manifestKinds } from './manifest.js'
import { parseSplashManifest, selectSplashRelease } from './splash-manifest.js'

const release = fixture.releases[0]!

it.each([
  ['macos', 'arm64', 'Apple M2 Ultra', 'macOS 26.4', false],
  ['macos', 'arm64', 'Apple M3', 'macOS 26.4', true],
  ['macos', 'arm64', 'Apple M4 Max', 'macOS 26.3.9', false],
  ['macos', 'arm64', 'Unknown CPU', 'macOS 26.4', false],
  ['macos', 'x86_64', 'Apple M4 Max', 'macOS 26.4', false],
  ['macos', 'x86_64', 'Intel Core i9', 'macOS 26.4', false],
  ['macos', 'arm64', 'Apple M4 Max', 'macOS', false],
  ['linux', 'arm64', 'Apple M4 Max', 'macOS 26.4', false],
] as const)(
  'selects a release for %s / %s / %s / %s only when eligible',
  (os_type, arch, name, os_name, eligible) => {
    const result = selectSplashRelease(parseSplashManifest(fixture, '0.25.0'), {
      os_type,
      os_name,
      cpu: { arch, name },
    })
    expect(result.release?.release_id ?? null).toBe(eligible ? release.release_id : null)
    expect(result.reason === null).toBe(eligible)
  }
)

it('rejects duplicate IDs, unsafe paths and missing integrity while filtering future contracts', () => {
  const parse = (releases: unknown[]) => parseSplashManifest({ schema_version: 1, releases }, '0.25.0')
  expect(() => parse([release, release])).toThrow(/duplicate/i)
  expect(() =>
    parse([{ ...release, entrypoints: { ...release.entrypoints, python: 'python/../python3' } }])
  ).toThrow()
  expect(() => parse([{ ...release, bundle: { ...release.bundle, sha256: undefined } }])).toThrow()
  expect(() => parse([{ ...release, host: { ...release.host, minimum_os_version: '26.3.0' } }])).toThrow()
  expect(parseSplashManifest(fixture, '0.24.16').releases).toEqual([])
  expect(parse([{ ...release, adapter_contract_version: 2 }]).releases).toEqual([])
})

it('selects the newest compatible host release by numeric release ID', () => {
  const newer = { ...release, release_id: 'splash-1.8.0-r10' }
  const ineligible = {
    ...release,
    release_id: 'splash-1.8.0-r11',
    host: { ...release.host, minimum_apple_chip_generation: 5 },
  }
  const manifest = parseSplashManifest(
    { schema_version: 1, releases: [release, newer, ineligible] },
    '0.25.0'
  )
  expect(
    selectSplashRelease(manifest, {
      os_type: 'macos',
      os_name: 'macOS 26.4',
      cpu: { arch: 'arm64', name: 'Apple M3' },
    }).release?.release_id
  ).toBe(newer.release_id)
})

it('loads both file overrides offline and retains the last valid source-specific manifest', async () => {
  const root = await mkdtemp(join(tmpdir(), 'atomic-splash-manifest-'))
  try {
    const path = join(root, 'manifest.json')
    const catalog = join(root, 'catalog.json')
    const base = (await import('../client/model-catalog-baseline.json', { with: { type: 'json' } })).default
    await writeFile(path, JSON.stringify(fixture))
    await writeFile(catalog, JSON.stringify(base))
    const network = vi.fn<typeof fetch>().mockRejectedValue(new Error('network forbidden'))
    const kind = manifestKinds(dataLayout(root)).splash
    const deps = { env: { ATOMIC_SPLASH_MANIFEST_URL: pathToFileURL(path).href }, fetchFor: () => network }
    const source = new EngineManifestSource(kind, deps)

    expect(
      (await loadHostModelCatalog({ ATOMIC_MODEL_CATALOG_URL: pathToFileURL(catalog).href }, network))
        .updated_at
    ).toBe(base.updated_at)
    expect((await source.read()).manifest?.releases).toEqual([release])

    // Removing a release from the current catalog does not release its immutable ID.
    await writeFile(path, JSON.stringify({ ...fixture, releases: [] }))
    expect((await source.read({ force: true })).manifest?.releases).toEqual([])
    await writeFile(
      path,
      JSON.stringify({
        ...fixture,
        releases: [{ ...release, bundle: { ...release.bundle, sha256: '0'.repeat(64) } }],
      })
    )
    const rejected = await new EngineManifestSource(kind, deps).read()
    expect(rejected.source).toBe('cache')
    expect(rejected.error).toMatch(/Immutable Splash release/)
    expect(rejected.manifest?.releases).toEqual([])
    expect(await new EngineManifestSource(kind, { ...deps, env: {} }).cached()).toBeNull()
    expect(network).not.toHaveBeenCalled()
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})
