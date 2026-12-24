/**
 * Hand-ported from the `#[test]` table of `progress.rs` in `tauri-plugin-atomic-diffusion` (app
 * commit `767ff6350`).
 */
import { describe, expect, it } from 'vitest'
import {
  classifyExit,
  diagnosticTail,
  isProgressRedraw,
  OutputRecords,
  parseStepLine,
  parseTileAnnouncement,
  splitRecords,
  stripAnsi,
  GpuFaultWatch,
} from './progress.js'

describe('splitRecords', () => {
  it('splits on CR, LF, CRLF and the erase sequence', () => {
    expect(splitRecords('a\rb\nc\r\nd\x1b[Ke')).toEqual({ records: ['a', 'b', 'c', 'd\x1b[K'], rest: 'e' })
  })

  it('delivers an in-place redraw when it is flushed', () => {
    // The CR leads the *next* redraw; the erase closes the current one.
    expect(splitRecords('\r|==>  | 1/4 - 2.0s/it\x1b[K\r|====>| 2/4')).toEqual({
      records: ['', '|==>  | 1/4 - 2.0s/it\x1b[K', ''],
      rest: '|====>| 2/4',
    })
  })

  it('never splits inside a character', () => {
    expect(splitRecords('é\x1b[Kü')).toEqual({ records: ['é\x1b[K'], rest: 'ü' })
    expect(splitRecords('')).toEqual({ records: [], rest: '' })
  })
})

describe('stripAnsi', () => {
  it('removes CSI sequences and nothing else', () => {
    expect(stripAnsi('\x1b[32mok\x1b[0m done\x1b[K')).toBe('ok done')
    expect(stripAnsi('plain')).toBe('plain')
    // A lone escape is not a CSI sequence; an unterminated one swallows the rest, as in Rust.
    expect(stripAnsi('a\x1bb')).toBe('a\x1bb')
    expect(stripAnsi('a\x1b[12;3')).toBe('a')
  })
})

describe('OutputRecords', () => {
  it('handles every byte boundary in a colored redraw and an unterminated UTF-8 tail', () => {
    const bytes = Buffer.concat([
      Buffer.from('ready\r\n\x1b[34m渲染 1/2\x1b[0m\x1b[K\rnext '),
      Buffer.from([0xe2, 0x82]),
    ])
    const out = new OutputRecords()
    const records = Array.from(bytes).flatMap((byte) => out.push(Buffer.from([byte])))
    expect(records).toEqual(['ready', '渲染 1/2'])
    expect(out.finish()).toEqual(['next \ufffd'])
  })

  it('holds a multibyte character back until its continuation arrives', () => {
    const bytes = Buffer.from('прогресс 1/4\n', 'utf8')
    const out = new OutputRecords()
    // Split in the middle of the first Cyrillic letter (two bytes each).
    expect(out.push(bytes.subarray(0, 1))).toEqual([])
    expect(out.push(bytes.subarray(1))).toEqual(['прогресс 1/4'])
    expect(out.finish()).toEqual([])
  })

  it('turns invalid bytes into replacement characters', () => {
    const out = new OutputRecords()
    expect(out.push(Buffer.from([0x61, 0xff, 0x62, 0x0a]))).toEqual(['a\ufffdb'])
  })

  it('reports each redraw as soon as its erase sequence arrives, cleaned', () => {
    const out = new OutputRecords()
    expect(out.push(Buffer.from('\r|==>  | 1/4 - 2.0s/it\x1b[K'))).toEqual(['|==>  | 1/4 - 2.0s/it'])
    // The next redraw is still open: nothing yet, and the leading CR yields only an empty record.
    expect(out.push(Buffer.from('\r|====>| 2/4 - 2.0s'))).toEqual([])
    expect(out.push(Buffer.from('/it\x1b[K\n'))).toEqual(['|====>| 2/4 - 2.0s/it'])
  })

  it('strips colour, trims the right edge, drops blank lines, and flushes the tail at the end', () => {
    const out = new OutputRecords()
    expect(
      out.push(Buffer.from('\x1b[32m[INFO ]\x1b[0m loading   \n\n   \nlast line without an end'))
    ).toEqual(['[INFO ] loading'])
    expect(out.finish()).toEqual(['last line without an end'])
    expect(out.finish()).toEqual([])
  })
})

describe('parseStepLine', () => {
  it('parses every observed shape', () => {
    expect(parseStepLine('|====>    | 12/28 - 3.52s/it')).toEqual([12, 28])
    expect(parseStepLine('[ 12/ 28]')).toEqual([12, 28])
    expect(parseStepLine('sampling: 50%|.....| 14/28')).toEqual([14, 28])
    expect(parseStepLine('4/4')).toEqual([4, 4])
    expect(parseStepLine('loading model from file')).toBeUndefined()
    expect(parseStepLine('size 1024x1024')).toBeUndefined()
    expect(parseStepLine('3.5s/it')).toBeUndefined()
  })

  it('takes the first pair, skips numbers without one, and ignores what does not fit a u32', () => {
    expect(parseStepLine('image 2 of 3: 5/20 then 6/20')).toEqual([5, 20])
    expect(parseStepLine('7 /\t9')).toEqual([7, 9])
    expect(parseStepLine('99999999999/4 then 1/4')).toEqual([1, 4])
    expect(parseStepLine('1/99999999999')).toBeUndefined()
    expect(parseStepLine('12/')).toBeUndefined()
  })
})

describe('progress redraws and tile passes', () => {
  it('recognizes signed tile counts and rates with trailing status text', () => {
    expect(parseTileAnnouncement('processing +9 tiles on device 0')).toBe(9)
    expect(parseTileAnnouncement('processing 4294967296 tiles')).toBeUndefined()
    expect(isProgressRedraw('|==>   | 1/9 - 1.41it/s [encoding]')).toBe(true)
    expect(isProgressRedraw('loading 121MB/s (cache)')).toBe(true)
  })

  it('knows a redraw by its rate', () => {
    expect(isProgressRedraw('|==>   | 1/8 - 12.0s/it')).toBe(true)
    expect(isProgressRedraw('|==>   | 1/9 - 1.41it/s')).toBe(true)
    expect(isProgressRedraw('  |####  | 108/251 - 637.50MB/s')).toBe(true)
    expect(isProgressRedraw('[ERROR] sampling for image 1/1 failed after 0.31s')).toBe(false)
  })

  it('tells a tile announcement from other lines', () => {
    expect(parseTileAnnouncement('[VERBOSE] tiling.cpp:203  - processing 9 tiles')).toBe(9)
    expect(parseTileAnnouncement('processing 49 tiles')).toBe(49)
    expect(parseTileAnnouncement('[VERBOSE] tiling.cpp:201  - num tiles : 3, 3')).toBeUndefined()
    expect(parseTileAnnouncement('processing 9 latents')).toBeUndefined()
    expect(parseTileAnnouncement('|====>    | 3/9 - 1.30s/it')).toBeUndefined()
    expect(parseTileAnnouncement('processing tiles')).toBeUndefined()
    expect(parseTileAnnouncement('processing nine tiles')).toBeUndefined()
  })
})

describe('diagnosticTail', () => {
  it('omits empty records and never leaves half of a Unicode character at the budget boundary', () => {
    expect(diagnosticTail(['useful', ''])).toBe('useful')
    expect(diagnosticTail(['🚀'], 1, 1)).toBe('')
    expect(diagnosticTail(['🚀a'], 1, 2)).toBe('🚀')
  })

  it('keeps the CPU retry signature ahead of stack symbols that contain error words', () => {
    const stack = Array.from({ length: 60 }, (_, i) => 'frame #' + i + ' ggml_error_handler')
    const reasons = ['unsupported  ops', 'GGML_ABORT']
    const tail = diagnosticTail([...reasons, ...stack], 2, 100)
    expect(tail.split('\n').slice(0, 2)).toEqual(reasons)
    expect(tail).toContain('frame #59')
    expect(tail.length).toBeLessThanOrEqual(100)
  })

  it('retains the recovery reason and runtime failures ahead of a repeated backtrace', () => {
    const failures = [
      'execution engine cannot make enough memory available',
      'not implemented for this device',
      'unsupported kernel',
      'CUDA runtime: device lost',
      'GGML_ASSERT(false)',
      'fatal signal 11',
      'uncaught exception',
    ]
    const lines = [...failures, ...Array<string>(30).fill('stack frame')]
    const tail = diagnosticTail(lines)
    expect(tail.split('\n')).toEqual([...failures, 'stack frame'])
    expect(classifyExit(tail, undefined)).toBe('OUT_OF_MEMORY')
  })

  it('reserves space for the newest diagnostics and cuts only between whole characters', () => {
    expect(diagnosticTail(['error ' + 'x'.repeat(100), 'fatal', 'info'], 2, 12)).toBe('error \nfatal')
    expect(diagnosticTail(['a😀b'], 2, 2)).toBe('a')
    expect(diagnosticTail(['error'], 1, 0)).toBe('')
  })

  it('puts marked lines first', () => {
    const lines = ["ggml_metal: error: unsupported op 'RMS_NORM'", 'GGML_ABORT']
    for (let i = 0; i < 30; i++) lines.push(`frame #${i} 0x${i.toString(16).padStart(8, '0')}`)
    const tail = diagnosticTail(lines, 20, 1500).split('\n')
    expect(tail[0]).toBe("ggml_metal: error: unsupported op 'RMS_NORM'")
    expect(tail[1]).toBe('GGML_ABORT')
    // Context: the last max(keep/2, 4) = 10 lines follow, de-duplicated.
    expect(tail).toHaveLength(12)
    expect(tail.at(-1)).toBe('frame #29 0x0000001d')
  })

  it('is capped and de-duplicated', () => {
    expect(diagnosticTail(['error x', 'error x', 'error x'], 20, 1500)).toBe('error x')
    expect(diagnosticTail(['a'.repeat(2000)], 20, 100)).toHaveLength(100)
    expect(diagnosticTail([])).toBe('')
  })

  it('keeps only the last marked lines, and at least four lines of context', () => {
    const lines = Array.from({ length: 10 }, (_, i) => `error ${i}`).concat(['a', 'b', 'c', 'd', 'e'])
    expect(diagnosticTail(lines, 2, 1500).split('\n')).toEqual(['error 8', 'error 9', 'b', 'c', 'd', 'e'])
  })
})

describe('classifyExit', () => {
  it('reads an out-of-memory death from the code or the output', () => {
    expect(classifyExit('', 137)).toBe('OUT_OF_MEMORY')
    expect(classifyExit('ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate', 1)).toBe(
      'OUT_OF_MEMORY'
    )
    expect(classifyExit('CUDA error: Out Of Memory', 1)).toBe('OUT_OF_MEMORY')
    expect(classifyExit('cudaErrorMemoryAllocation', 1)).toBe('OUT_OF_MEMORY')
    expect(classifyExit('CUDA_ERROR_OUT_OF_MEMORY', 1)).toBe('OUT_OF_MEMORY')
    // The Vulkan fixture of the chat classifier (test/fixtures/app/errors/oom_vulkan_device_memory.json).
    expect(classifyExit('vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n', 1)).toBe('OUT_OF_MEMORY')
    expect(
      classifyExit('Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)', 1)
    ).toBe('OUT_OF_MEMORY')
    // sd.cpp's model manager refusing a graph that does not fit, the server still alive (no code).
    expect(
      classifyExit(
        'wan_vae segment 1/1 (graph) failed during weight preparation\n' +
          '[WARN   ] model_manager.cpp:1699 - model manager cannot make enough memory available on MTL0: need 27600.43 MB device / 27600.43 MB budget, available 14907.70 MB device',
        undefined
      )
    ).toBe('OUT_OF_MEMORY')
    // From build 1084 (leejet/stable-diffusion.cpp#2321) the execution engine prints the same refusal.
    expect(
      classifyExit(
        '[WARN   ] execution_engine.cpp:939 - execution engine cannot make enough memory available on MTL0: need 27600.43 MB device / 27600.43 MB budget, available 14907.70 MB device / 14907.70 MB budget',
        undefined
      )
    ).toBe('OUT_OF_MEMORY')
    expect(classifyExit("unsupported op 'RMS_NORM'\nGGML_ABORT", -6)).toBe('ENGINE_CRASHED')
    expect(classifyExit('', undefined)).toBe('ENGINE_CRASHED')
  })
})

describe('GpuFaultWatch', () => {
  it('remembers a pagefault reported before the command buffer failure', () => {
    const watch = new GpuFaultWatch()
    watch.onLine('PAGEFAULT')
    watch.onLine('command buffer 4 stopped')
    watch.onLine('cleanup complete')
    expect(watch.tripped).toBe(true)
  })

  // The markers of `fatal_gpu_error_since` (`jobs.rs`, app commit ec1fd3ea7).
  it('trips on an address fault or an error-state backend, in any case', () => {
    for (const line of ['error: GPU Address Fault', 'ggml_metal: BACKEND IS IN ERROR STATE']) {
      const watch = new GpuFaultWatch()
      expect(watch.tripped).toBe(false)
      watch.onLine(line)
      expect(watch.tripped, line).toBe(true)
    }
  })

  it('trips on a command buffer and a pagefault only together, even on separate lines', () => {
    const watch = new GpuFaultWatch()
    watch.onLine('ggml_metal: command buffer 3 failed with status 5')
    expect(watch.tripped).toBe(false)
    watch.onLine('IOGPUMetalError: pagefault')
    expect(watch.tripped).toBe(true)
    const pagefaultOnly = new GpuFaultWatch()
    pagefaultOnly.onLine('pagefault')
    pagefaultOnly.onLine('|=====> | 3/4 - 1.2s/it')
    expect(pagefaultOnly.tripped).toBe(false)
  })
})
