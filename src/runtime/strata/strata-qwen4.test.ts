import { resolve } from 'node:path'
import { expect, it } from 'vitest'
import raw from '../../../test/fixtures/strata/qwen4-descriptor.json' with { type: 'json' }
import {
  parseAtomicModelCatalog,
  parseStrataDescriptor,
  projectStrataCollection,
} from '../../client/index.js'
import { estimateStrata } from './strata-check.js'
import { strataLaunchConfig } from './strata-launch-settings.js'
import { strataPreparationPlan } from './strata-prepare-plan.js'

const source = resolve('qwen4-source')
const prepared = resolve('qwen4-prepared')
const bundle = resolve('qwen4-bundle')
const trunk = resolve(prepared, 'trunk40.gguf')

it('projects the optional Qwen4 collection and rejects unsupported host and vision claims', () => {
  const id = 'strata:qwen4-ud-q4-k-xl'
  const catalog = parseAtomicModelCatalog({
    schema_version: 1,
    updated_at: '2026-12-11',
    models: {
      [id]: {
        kind: 'strata-qwen4',
        format: 'strata',
        definition: raw,
        variants: { [raw.variant_id]: { family: raw.family } },
      },
    },
    collections: {
      ...Object.fromEntries(
        [
          'audio',
          'atomic-prism-models',
          'staff-picks',
          'diffusion',
          'embedding',
          'decision',
          'litert-lm-models',
          'geniex-models',
          'foundry-local-models',
        ].map((name) => [name, { header: { schema_version: 1 }, entries: [] }])
      ),
      'recommended': { header: { schema_version: 1 }, recommendations: [] },
      'strata-qwen4-models': {
        header: { schema_version: 1 },
        entries: [{ model: id, variant: raw.variant_id }],
      },
    },
  })
  expect(projectStrataCollection(catalog).models).toEqual([raw])
  expect(() => parseStrataDescriptor({ ...raw, compatible_variants: ['windows-x64-cuda12'] })).toThrow(
    /Metal/
  )
  expect(() =>
    parseStrataDescriptor({ ...raw, capabilities: { ...raw.capabilities, vision: true } })
  ).toThrow(/text-only/)
})

it('prepares Qwen4 from the first shard and launches with its original PLE shard and dedicated compute', () => {
  const d = parseStrataDescriptor(raw)
  const plan = strataPreparationPlan(d, 'metal', source, prepared)
  expect(plan.steps.map(({ tool }) => tool)).toEqual([
    'tools/qwen4_split_gguf.py',
    'tools/strata_tokenizer.py',
    'tools/iq_pack.py',
  ])
  expect(plan.steps[0]!.args).toEqual(['--gguf', resolve(source, d.inputs.weights[0]!), '--out', trunk])
  expect(plan.steps.slice(1).every(({ args }) => args[1] === trunk)).toBe(true)
  expect(() => strataPreparationPlan(d, 'cuda', source, prepared)).toThrow(/Metal/)

  const config = strataLaunchConfig(d, {
    bundle,
    prepared,
    source,
    state: resolve('qwen4-state'),
    modelId: 'qwen4',
    key: 'test-secret',
    port: 10200,
    backend: 'metal',
    platform: 'darwin',
    settings: {},
    ramBytes: 64 * 2 ** 30,
  })
  expect(config).toMatchObject({
    exe: resolve(bundle, 'components/qwen4/strata'),
    arch: 'qwen4exp_q4_lite',
    drafting: 'off',
    offline: true,
    args: expect.arrayContaining([
      '--native',
      trunk,
      '--native-dense-gguf',
      trunk,
      '--ple-gguf',
      resolve(source, d.inputs.weights[1]!),
      '--expert-profile',
      resolve(bundle, 'control/data/atomic-qwen4-expert-profile.bin'),
      '--spec',
      '2',
    ]),
  })
  const estimate = estimateStrata(d, {
    backend: 'metal',
    unified: true,
    installed: false,
    prepared: false,
    previousBytes: 0,
  })
  expect(estimate.derivative_bytes).toBeGreaterThan(d.files[0]!.size)
  expect(estimate.required_disk_bytes).toBeGreaterThan(d.requirements.download_bytes + d.files[0]!.size)
})

it.each([
  ['win32', 'windows-x64-cuda13', 'strata.exe'],
  ['linux', 'linux-x64-cuda13', 'strata'],
] as const)('prepares and starts the Qwen4 recipe on %s CUDA 13', (platform, variant, executable) => {
  const descriptor = parseStrataDescriptor({ ...raw, compatible_variants: [variant] })
  const plan = strataPreparationPlan(descriptor, 'cuda', source, prepared)
  expect(plan.gpuRequired).toBe(false)
  expect(plan.steps[0]?.args).toContain(trunk)
  const config = strataLaunchConfig(descriptor, {
    bundle,
    prepared,
    source,
    state: resolve('qwen4-state'),
    modelId: 'qwen4',
    key: 'test-secret',
    port: 10200,
    backend: 'cuda13',
    platform,
    gpuOrdinal: 0,
    settings: {},
    ramBytes: 64 * 2 ** 30,
  })
  expect(config).toMatchObject({
    exe: resolve(bundle, 'components/qwen4', executable),
    backend: 'cuda',
    gpu: 0,
    drafting: 'off',
    args: expect.arrayContaining([
      '--native-dense-gguf',
      trunk,
      '--ple-gguf',
      resolve(source, raw.inputs.weights[1]!),
    ]),
  })
})
