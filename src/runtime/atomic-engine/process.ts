import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { dirname } from 'node:path'
import { createInterface } from 'node:readline'
import { setTimeout as delay } from 'node:timers/promises'
import type { StrataControlStatus } from '../strata/index.js'
import { nativeLibraryEnv } from '../shared/index.js'
import type { SamplingRequest } from '../shared/index.js'

interface Generation {
  count: number
  prompt: number
  token(id: number): void
  done(result: { count: number; reason: string }): void
  fail(error: Error): void
}

export class AtomicProcess {
  private child?: ChildProcessWithoutNullStreams
  private state: StrataControlStatus['state'] = 'starting'
  private active: Generation | undefined
  private closed: Promise<void> = Promise.resolve()
  private readyError = ''
  constructor(
    private readonly exe: string,
    private readonly args: string[],
    private readonly context: number,
    private readonly platform: NodeJS.Platform,
    private readonly env: NodeJS.ProcessEnv,
    private readonly ordinal?: number
  ) {}

  async start(_timeoutMs: number, signal?: AbortSignal) {
    const env = await nativeLibraryEnv(this.exe, this.platform, this.env)
    signal?.throwIfAborted()
    if (this.ordinal !== undefined) {
      env.CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
      env.CUDA_VISIBLE_DEVICES = String(this.ordinal)
    }
    const child = spawn(this.exe, this.args, {
      cwd: dirname(this.exe),
      env,
      windowsHide: true,
      stdio: 'pipe',
    })
    this.child = child
    this.closed = new Promise((resolve) =>
      child.once('close', () => {
        this.state = 'stopped'
        this.reject(new Error('Atomic Engine exited.'))
        resolve()
      })
    )
    const broken = (error: Error) => {
      this.state = 'failed'
      this.reject(error)
      child.kill('SIGKILL')
    }
    child.on('error', broken)
    child.stdin.on('error', broken)
    child.stdout.on('error', broken)
    child.stderr.resume()
    const lines = createInterface({ input: child.stdout, crlfDelay: Infinity })
    lines.on('line', (line) => {
      try {
        this.line(line)
      } catch (e) {
        broken(e instanceof Error ? e : new Error(String(e)))
      }
    })
    return this.status()
  }
  async status(): Promise<StrataControlStatus> {
    return {
      state: this.state,
      ...(this.child?.pid ? { hostPid: this.child.pid, instanceId: String(this.child.pid) } : {}),
      ...(this.readyError ? { error: this.readyError } : {}),
    }
  }
  private reject(error: Error) {
    const pending = this.active
    this.active = undefined
    pending?.fail(error)
  }
  private line(line: string) {
    const [frame, arg, prompt, , , reason] = line.split(' ')
    if (frame === 'READY' && this.state === 'starting') {
      if (!/^\d+$/.test(arg ?? '') || Number(arg) < this.context)
        throw new Error('Atomic Engine reported a smaller context than requested.')
      this.state = 'ready'
    } else if (frame === 'ERR') {
      if (this.state === 'starting') {
        this.state = 'failed'
        this.readyError = 'native_start_failed'
      }
      this.reject(new Error(line.slice(4, 516)))
    } else if (frame === 'T' || frame === 'DONE') {
      const current = this.active
      if (!current || !/^\d+$/.test(arg ?? '')) throw new Error('Invalid Atomic Engine generation frame.')
      if (frame === 'T') {
        current.count++
        current.token(Number(arg))
        return
      }
      if (Number(arg) !== current.count || Number(prompt) !== current.prompt || !reason)
        throw new Error('Invalid Atomic Engine completion.')
      this.active = undefined
      if (!['stop', 'length', 'cancel', 'context', 'context_length'].includes(reason))
        current.fail(new Error('Atomic Engine ended generation: ' + reason))
      else current.done({ count: current.count, reason })
    }
  }
  generate(
    ids: number[],
    max: number,
    sampler: SamplingRequest,
    signal: AbortSignal,
    token: (id: number) => void
  ) {
    signal.throwIfAborted()
    const child = this.child
    if (!child || this.state !== 'ready' || this.active) throw new Error('Atomic Engine is unavailable.')
    const args = Object.entries({
      temperature: sampler.temperature,
      top_p: sampler.topP,
      top_k: sampler.topK,
      seed: sampler.seed,
    })
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => k + '=' + v)
    const stop = () => {
      if (!child.stdin.destroyed) child.stdin.write('STOP\n')
    }
    signal.addEventListener('abort', stop, { once: true })
    return new Promise<{ count: number; reason: string }>((done, fail) => {
      this.active = { prompt: ids.length, count: 0, token, done, fail }
      child.stdin.write(['GEN', max, ...args, ids.join(',')].join(' ') + '\n')
    }).finally(() => signal.removeEventListener('abort', stop))
  }
  async stop() {
    const child = this.child
    if (!child || this.state === 'stopped') return true
    if (!child.stdin.destroyed && !child.stdin.writableEnded) child.stdin.end('STOP\nQUIT\n')
    const exited = () => Promise.race([this.closed.then(() => true), delay(2000, false, { ref: false })])
    if (await exited()) return true
    child.kill('SIGKILL')
    return exited()
  }
}
