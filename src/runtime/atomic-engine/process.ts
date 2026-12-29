import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { dirname } from 'node:path'
import { createInterface } from 'node:readline'
import { setTimeout as delay } from 'node:timers/promises'
import type { StrataControlStatus } from '../strata/index.js'
import { nativeLibraryEnv } from '../shared/index.js'
import type { SamplingRequest } from '../shared/index.js'

import type { MayaWorker } from './maya-image.js'
export interface AtomicSampling extends SamplingRequest {
  minP?: number
  penaltyRepeat?: number
  penaltyFreq?: number
  penaltyPresent?: number
  penaltyLastN?: number
}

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
  private readonly info = new Map<string, string>()
  private negotiatedContext?: number
  get contextLength() {
    if (typeof this.context === 'number') return this.context
    if (this.negotiatedContext === undefined) throw new Error('Nano context is not ready.')
    return this.negotiatedContext
  }
  private stderrTail = ''
  constructor(
    private readonly exe: string,
    private readonly args: string[],
    private readonly context: number | { cap: number },
    private readonly platform: NodeJS.Platform,
    private readonly env: NodeJS.ProcessEnv,
    private readonly ordinal?: number,
    private readonly maya?: MayaWorker
  ) {}

  async start(_timeoutMs: number, signal?: AbortSignal) {
    const env = await nativeLibraryEnv(this.exe, this.platform, this.env)
    signal?.throwIfAborted()
    if (this.ordinal !== undefined) {
      env.CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
      env.CUDA_VISIBLE_DEVICES = String(this.ordinal)
    }
    const child = spawn(this.exe, this.args, {
      cwd: this.maya?.cwd ?? dirname(this.exe),
      env,
      windowsHide: true,
      stdio: 'pipe',
    })
    this.child = child
    this.closed = new Promise((resolve) =>
      child.once('close', () => {
        if (this.state === 'starting' && this.maya)
          this.readyError ||= this.stderrTail.trim() || 'Maya exited during startup.'
        this.state = 'stopped'
        this.reject(new Error('Atomic Engine exited.'))
        resolve()
      })
    )
    const broken = (error: Error) => {
      this.state = 'failed'
      if (this.maya) this.readyError = error.message
      this.reject(error)
      child.kill('SIGKILL')
    }
    child.on('error', broken)
    child.stdin.on('error', broken)
    child.stdout.on('error', broken)
    if (this.maya)
      child.stderr.on('data', (b: Buffer) => {
        this.stderrTail = (this.stderrTail + b.toString()).slice(-1024)
      })
    else child.stderr.resume()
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
    if (this.maya && (frame === 'INFO' || frame === 'DP')) {
      for (const field of line.split(' ').slice(1)) {
        const [key, value] = field.split('=')
        if (key && value) this.info.set(key, value)
      }
      if (frame === 'DP') {
        this.maya.log?.(
          'DSpark offered=' +
            Number(this.info.get('ds_offered') ?? 0) +
            ' kept=' +
            Number(this.info.get('ds_kept') ?? 0)
        )
      }
      return
    }
    if (frame === 'READY' && this.state === 'starting') {
      if (
        this.maya &&
        (this.info.get('engine_kind') !== 'ds4' ||
          (this.maya.dspark && this.info.get('dspark') !== '1') ||
          (this.maya.vision &&
            (this.info.get('vision') !== 'ds4' || this.info.get('image_token') !== '129264')))
      )
        throw new Error('Maya did not activate all requested features.')
      const reported = Number(arg)
      if (!/^\d+$/.test(arg ?? '') || !Number.isSafeInteger(reported))
        throw new Error('Invalid Atomic Engine context.')
      if (typeof this.context === 'number') {
        if (reported < this.context)
          throw new Error('Atomic Engine reported a smaller context than requested.')
      } else {
        if (reported < 2 || reported > this.context.cap)
          throw new Error('Nano context is outside the manifest limits.')
        this.negotiatedContext = reported
      }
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
      if (this.maya)
        this.maya.log?.(
          'Maya generated=' +
            arg +
            ' prompt=' +
            prompt +
            ' prompt_ms=' +
            line.split(' ')[3] +
            ' decode_ms=' +
            line.split(' ')[4]
        )
      if (!['stop', 'length', 'cancel', 'context', 'context_length'].includes(reason))
        current.fail(new Error('Atomic Engine ended generation: ' + reason))
      else current.done({ count: current.count, reason })
    }
  }
  generate(
    ids: number[],
    max: number,
    sampler: AtomicSampling,
    signal: AbortSignal,
    token: (id: number) => void,
    pictureFile?: string
  ) {
    signal.throwIfAborted()
    const child = this.child
    if (!child || this.state !== 'ready' || this.active) throw new Error('Atomic Engine is unavailable.')
    const args = Object.entries({
      temperature: sampler.temperature,
      top_p: sampler.topP,
      top_k: sampler.topK,
      min_p: sampler.minP,
      penalty_repeat: sampler.penaltyRepeat,
      penalty_freq: sampler.penaltyFreq,
      penalty_present: sampler.penaltyPresent,
      penalty_last_n: sampler.penaltyLastN,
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
      child.stdin.write(
        [
          pictureFile ? 'GENI' : 'GEN',
          max,
          ...args,
          ...(pictureFile ? [pictureFile] : []),
          ids.join(','),
        ].join(' ') + '\n'
      )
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
