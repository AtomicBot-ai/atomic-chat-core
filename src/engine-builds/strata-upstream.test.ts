import { expect, it } from 'vitest'
import upstreamFixture from '../../test/fixtures/strata/upstream-manifest.json' with { type: 'json' }
import { parseStrataManifest } from './strata-manifest.js'
import { assembleStrataUpstream, strataUpstreamArchives } from './strata-upstream.js'

const release = parseStrataManifest(upstreamFixture, '0.25.3').releases[0]!
const variant = release.variants[0]!

it('downloads the pinned official components, including legacy Control for DeepSeek', () => {
  const sources = strataUpstreamArchives(release, variant)
  expect(sources.slice(0, 5).map(({ url, sha256 }) => ({ url, sha256 }))).toEqual(
    release.components.map(({ url, sha256 }) => ({ url, sha256 }))
  )
  expect(sources.map(({ name }) => name)).toContain('strata-control-0.1.59-macos-arm64.tar.gz')
  expect(sources.every(({ sha256, size }) => /^[a-f0-9]{64}$/.test(sha256) && size > 0)).toBe(true)
  expect(new Set(sources.map(({ name }) => name)).size).toBe(sources.length)
})

it('rejects unsupported hosts and missing recipe inputs before running upstream executables', async () => {
  await expect(
    assembleStrataUpstream('/staging', ['/download/other'], release, variant, 'linux')
  ).rejects.toThrow('a native macOS build is required')
  await expect(
    assembleStrataUpstream('/staging', ['/download/other'], release, variant, 'darwin')
  ).rejects.toThrow('missing input llama-source.zip')
})
