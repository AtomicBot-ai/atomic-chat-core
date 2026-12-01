import { describe, expect, it } from 'vitest'
import type { LiveCell } from '../../scripts/lib/engine-results.mjs'
import {
  availableMacBytes,
  liveJobs,
  onlyRamFailure,
  pairedResult,
} from '../../scripts/lib/sdcpp-memory-check.mjs'

const test =
  'a real stable-diffusion.cpp engine installs the tree, loads the model, generates, cancels and unloads'
const base = { platform: 'macos-arm64', os: 'macos-26', repo: 'conf' }
const candidate = { ...base, role: 'candidate' as const, tag: '1163' }
const pin = { ...base, role: 'pin' as const, tag: '1106' }
const memory = { before_load: 6 * 1024 ** 3, before_generation: 3 * 1024 ** 3 }
const pass: LiveCell = {
  ...candidate,
  kind: 'live',
  status: 'pass',
  memory,
  failed_tests: [],
  missing_required: [],
}
const fail: LiveCell = {
  ...pass,
  status: 'fail',
  failed_tests: [test],
  memory: { ...memory, refusal: 'RAM weight capacity exceeded' },
}

describe('sd.cpp paired memory check', () => {
  it('only pairs distinct macOS sd.cpp cells, preserving other runners and engines', () => {
    const linux = { ...pin, platform: 'linux-arm64' }
    const matrix = [candidate, linux, pin]
    expect(liveJobs('sd-cpp', matrix)).toEqual([
      { ...candidate, pin_tag: pin.tag, pin_repo: pin.repo },
      linux,
    ])
    expect(liveJobs('mlx', matrix)).toEqual(matrix)
    expect(liveJobs('sd-cpp', [candidate])).toEqual([candidate])
  })

  it('counts free and inactive pages using the reported page size', () => {
    expect(
      availableMacBytes(
        'Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:  1.\nPages inactive: 2.\n'
      )
    ).toBe(49152)
    expect(availableMacBytes('Pages free:  1.')).toBeNull()
  })

  it('retries only an isolated RAM refusal in the required generation test', () => {
    expect(onlyRamFailure(fail)).toBe(true)
    for (const change of [
      { status: 'incomplete' as const },
      { memory },
      { missing_required: ['install'] },
      { failed_tests: [test, 'checksum'] },
    ]) {
      expect(onlyRamFailure({ ...fail, ...change })).toBe(false)
    }
  })

  it('retains the first refusal, confirms a repeated regression, and preserves unrelated failures', () => {
    expect(pairedResult(fail, pass, pass)).toMatchObject({
      status: 'pass',
      memory_comparison: { initial: fail.memory, comparable: true },
    })
    expect(pairedResult(fail, pass, fail)).toMatchObject({ status: 'fail', failed_tests: [test] })
    expect(pairedResult(fail, pass, { ...fail, failed_tests: ['checksum'] })).toMatchObject({
      status: 'fail',
      failed_tests: ['checksum'],
    })
  })

  it('blocks approval on shared failures, missing measurements or different RAM conditions', () => {
    expect(pairedResult(fail, fail, fail).status).toBe('incomplete')
    for (const retry of [pass, fail]) {
      for (const mem of [
        {},
        { ...memory, before_load: null },
        { ...memory, before_generation: 5 * 1024 ** 3 },
      ]) {
        expect(
          pairedResult(fail, pass, {
            ...retry,
            memory: { ...(retry.memory?.refusal ? { refusal: retry.memory.refusal } : {}), ...mem },
          }).status
        ).toBe('incomplete')
      }
    }
  })
})
