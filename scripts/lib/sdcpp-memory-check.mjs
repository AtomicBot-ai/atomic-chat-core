// Both builds use the same verified model files and run sequentially on one macOS VM.
// Keep both roles in resolve.json: the verdict still requires a complete cell for each.
export function liveJobs(engine, matrix) {
  if (engine !== 'sd-cpp') return matrix
  const pin = matrix.find((m) => m.platform === 'macos-arm64' && m.role === 'pin')
  if (!pin) return matrix
  return matrix
    .filter((m) => m !== pin)
    .map((m) =>
      m.platform === pin.platform && m.role === 'candidate'
        ? { ...m, pin_tag: pin.tag, pin_repo: pin.repo }
        : m
    )
}

// sd.cpp uses free + inactive Mach pages when estimating available RAM on macOS.
export function availableMacBytes(vmStat) {
  const pageSize = /page size of (\d+) bytes/.exec(vmStat)?.[1]
  const free = /^Pages free:\s+(\d+)\./m.exec(vmStat)?.[1]
  const inactive = /^Pages inactive:\s+(\d+)\./m.exec(vmStat)?.[1]
  return pageSize && free && inactive ? (Number(free) + Number(inactive)) * Number(pageSize) : null
}

const generation =
  'a real stable-diffusion.cpp engine installs the tree, loads the model, generates, cancels and unloads'

export function onlyRamFailure(cell) {
  return (
    cell.status === 'fail' &&
    cell.failed_tests?.length === 1 &&
    cell.failed_tests[0] === generation &&
    cell.missing_required?.length === 0 &&
    Boolean(cell.memory?.refusal)
  )
}

export function pairedResult(initial, pin, retry) {
  // Comparing pre-load as well as pre-generation samples accounts for model loading and OS cache
  // differences. 256 MiB is the allowed spread at each checkpoint on these hosted runners.
  const comparable = ['before_load', 'before_generation'].every((key) => {
    const values = [initial, pin, retry].map((cell) => cell.memory?.[key])
    return (
      values.every((v) => Number.isSafeInteger(v) && v >= 0) &&
      Math.max(...values) - Math.min(...values) <= 256 * 1024 ** 2
    )
  })
  const evidence = {
    initial: initial.memory,
    pin: pin.memory,
    retry: retry.memory,
    retry_status: retry.status,
    comparable,
  }
  // An unrelated failure on either candidate attempt keeps its ordinary verdict.
  if ((retry.status === 'pass' || onlyRamFailure(retry)) && (pin.status !== 'pass' || !comparable)) {
    return {
      ...retry,
      status: 'incomplete',
      error: 'RAM comparison inconclusive: the pin must pass and all three runs need comparable memory',
      memory_comparison: evidence,
    }
  }
  return { ...retry, memory_comparison: evidence }
}
