import { expect, it } from 'vitest'
import upstreamFixture from '../../test/fixtures/strata/upstream-manifest.json' with { type: 'json' }
import windowsFixture from '../../test/fixtures/strata/windows-upstream-manifest.json' with { type: 'json' }
import linuxFixture from '../../test/fixtures/strata/linux-upstream-manifest.json' with { type: 'json' }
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
    assembleStrataUpstream('/staging', ['/download/other'], release, variant, { platform: 'linux' })
  ).rejects.toThrow('the matching native platform is required')
  await expect(
    assembleStrataUpstream('/staging', ['/download/other'], release, variant, { platform: 'darwin' })
  ).rejects.toThrow('missing input llama-source.zip')
})

it('pins the Windows CUDA components and Windows validator wheel while retaining DeepSeek Control', () => {
  const release = parseStrataManifest(windowsFixture, '0.25.5').releases[0]!
  const variant = release.variants[0]!
  const archives = strataUpstreamArchives(release, variant)
  expect(archives.slice(0, 5).map(({ name }) => name)).toEqual([
    'strata-control-0.1.77-windows-x86_64.zip',
    'strata-engine-0.1.73-windows-x86_64-cuda-cuda13.tar.gz',
    'strata-dsv41-0.1.59-windows-x86_64-cuda-cuda13.tar.gz',
    'strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz',
    'strata-control-0.1.59-windows-x86_64.zip',
  ])
  expect(archives.some(({ name }) => name.endsWith('win_amd64.whl'))).toBe(true)
  expect(archives.some(({ name }) => name.endsWith('arm64.whl'))).toBe(false)
})

it('pins the Linux validator wheel and the same Linux Control used by the hosted build', () => {
  const linux = parseStrataManifest(linuxFixture, '0.25.5').releases[0]!
  const archives = strataUpstreamArchives(linux, linux.variants[0]!)
  expect(archives.map(({ name }) => name)).toEqual(
    expect.arrayContaining([
      'strata-control-0.1.59.1-linux-x86_64.tar.gz',
      'strata-dsv41-0.1.59-linux-x86_64-cuda-cuda13.tar.gz',
      'rpds_py-0.20.1-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
    ])
  )
})
