import { StringDecoder } from 'node:string_decoder'

const ESC = '\x1b'
const boundary = new RegExp('\r\n?|\n|' + ESC + '\\[K', 'g')
const csi = new RegExp(ESC + '\\[[0-?]*[ -/]*(?:[@-~]|$)', 'g')

/** An erase ends a redraw immediately, even when the next carriage return is still seconds away. */
export function splitRecords(buf: string): { records: string[]; rest: string } {
  const records: string[] = []
  let start = 0
  for (const match of buf.matchAll(boundary)) {
    const next = match.index! + match[0].length
    records.push(buf.slice(start, match[0].startsWith(ESC) ? next : match.index))
    start = next
  }
  return { records, rest: buf.slice(start) }
}

export function stripAnsi(text: string): string {
  return text.replace(csi, '')
}

/** Each pipe needs its own decoder and unfinished record. */
export class OutputRecords {
  private readonly decoder = new StringDecoder('utf8')
  private pending = ''

  push(chunk: Buffer): string[] {
    return this.consume(this.decoder.write(chunk))
  }

  finish(): string[] {
    return this.consume(this.decoder.end() + '\n')
  }

  private consume(decoded: string): string[] {
    const { records, rest } = splitRecords(this.pending + decoded)
    this.pending = rest
    return records.map((line) => stripAnsi(line).trimEnd()).filter(Boolean)
  }
}

const MAX_U32 = 0xffff_ffff

export function parseStepLine(line: string): [number, number] | undefined {
  // Start only at the beginning of a number so overflow cannot leave a valid-looking suffix.
  for (const pair of line.matchAll(/(?<!\d)(\d+)\s*\/\s*(\d+)/g)) {
    const current = Number(pair[1])
    const total = Number(pair[2])
    if (current <= MAX_U32 && total <= MAX_U32) return [current, total]
  }
  return undefined
}

export function isProgressRedraw(line: string): boolean {
  return /(?:s\/it|it\/s|B\/s)\b/.test(line)
}

export function parseTileAnnouncement(line: string): number | undefined {
  const count = Number(/\bprocessing\s+\+?(\d+)\s+tiles\b/.exec(line)?.[1])
  return count <= MAX_U32 ? count : undefined
}

export const DIAGNOSTIC_KEEP = 20
export const DIAGNOSTIC_LIMIT = 1500

// Shared with diagnostic selection so the lines that drive recovery survive a subsequent backtrace.
const memoryFailure =
  /out of memory|failed to allocate|cannot make enough memory available|insufficient memory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|ErrorOutOfDeviceMemory/i
const engineFailure =
  /error|fail(?:ed|ure)|fatal|exception|assert|abort|unsupported|not implemented|segmentation fault|panic/i
const gpuFailure = /gpu address fault|backend is in error state/i
const gpuRuntime = /pagefault|command buffer|device lost|VK_ERROR|CUDA runtime|hipError|Metal runtime/i

export function classifyExit(tail: string, code: number | undefined): 'OUT_OF_MEMORY' | 'ENGINE_CRASHED' {
  return code === 137 || memoryFailure.test(tail) ? 'OUT_OF_MEMORY' : 'ENGINE_CRASHED'
}

function important(line: string): boolean {
  // Symbol names in a crash dump (e.g. abort, error_handler) belong to the context.
  if (/^\s*(?:frame\s+)?#\d+\b/i.test(line)) return false
  return (
    memoryFailure.test(line) || engineFailure.test(line) || gpuFailure.test(line) || gpuRuntime.test(line)
  )
}

/** Keep the most recent occurrence of each diagnostic, followed by nearby log context. */
export function diagnosticTail(
  lines: readonly string[],
  keep = DIAGNOSTIC_KEEP,
  limit = DIAGNOSTIC_LIMIT
): string {
  if (limit <= 0) return ''
  const context = Math.max(4, Math.floor(keep / 2))
  const marked = new Set<string>()
  const recent = new Set<string>()
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i]!
    if (marked.size < keep && important(line)) marked.add(line)
    else if (i >= lines.length - context && !marked.has(line)) recent.add(line)
  }

  // Spend the budget newest first within each group, then restore the engine's line order.
  let remaining = limit
  const take = (group: Set<string>) => {
    const result: string[] = []
    for (const line of group) {
      if (remaining <= 0) break
      const part = line.slice(0, remaining).replace(/[\uD800-\uDBFF]$/, '')
      if (!part) continue
      result.push(part)
      remaining -= part.length + 1
    }
    return result.reverse()
  }
  return [...take(marked), ...take(recent)].join('\n')
}

/** A page fault and command-buffer failure can arrive on different pipes in either order. */
export class GpuFaultWatch {
  private fatal = false
  private buffer = false
  private pageFault = false

  onLine(line: string): void {
    this.fatal ||= gpuFailure.test(line)
    this.buffer ||= /command buffer/i.test(line)
    this.pageFault ||= /pagefault/i.test(line)
  }

  get tripped(): boolean {
    return this.fatal || (this.buffer && this.pageFault)
  }
}
