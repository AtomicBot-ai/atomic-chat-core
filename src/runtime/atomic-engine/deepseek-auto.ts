import { randomUUID } from 'node:crypto'
import { setTimeout as sleep } from 'node:timers/promises'
import { AtomicCoreError } from '../../contracts/index.js'
import { invalidRequest, isRecord, OpenAiRequestError } from '../shared/index.js'
import type { StrataControlStatus } from '../strata/index.js'
import type { MayaWorker } from './maya-image.js'
import type { AtomicProcess } from './process.js'

// Size Maya's window before generation. An uncapped reply may use all remaining positions.
const mayaGrowthReserve = 2048

type Native = Pick<AtomicProcess, 'start' | 'stop' | 'status' | 'generate' | 'contextLength'>

// These options need an encoder or a response channel the gateway does not
// provide. Reject them before sending GEN.
function validateRequest(raw: Record<string, unknown>) {
  const unsupported = (key: string) => {
    throw invalidRequest('Unsupported DeepSeek request option.', key)
  }
  if (raw.best_of != null && raw.best_of !== 1) unsupported('best_of')
  if (raw.logprobs != null && raw.logprobs !== false) unsupported('logprobs')
  if (raw.script_filter != null && raw.script_filter !== 'off') unsupported('script_filter')
  for (const key of [
    'top_logprobs',
    'strata_pin',
    'strata_prefix',
    'strata_checkpoint',
    'strata_tune',
    'cvec',
    'experimental_speed_projection',
    'grammar',
    'guided_json',
    'guided_regex',
    'guided_choice',
    'structured_outputs',
    'typical_p',
    'mirostat',
    'stop_token_ids',
    'min_tokens',
    'min_new_tokens',
  ])
    if (raw[key] != null) unsupported(key)
  for (const key of [
    'logit_bias',
    'allowed_token_ids',
    'strata_mcp',
    'do_sample',
    'ignore_eos',
    'reasoning_budget_tokens',
    'reasoning_budget',
    'thinking_token_budget',
    'thinking_budget',
    'thinking_budget_tokens',
    'thinking_max_codeblocks',
    'output_format',
  ]) {
    const value = raw[key]
    if (isRecord(value) ? Object.keys(value).length : Array.isArray(value) ? value.length : value)
      unsupported(key)
  }
  if (isRecord(raw.thinking) && raw.thinking.budget_tokens != null) unsupported('thinking.budget_tokens')
  for (const key of ['text', 'output_config']) {
    const block = raw[key]
    if (isRecord(block) && block.format != null && !(isRecord(block.format) && block.format.type === 'text'))
      unsupported(key + '.format')
  }
}

function greedy(raw: Record<string, unknown>) {
  // Accept the untouched defaults hint from older Atomic Chat clients.
  const defaults = raw.atomic_r2_defaults === true
  return (
    ((raw.temperature ?? 0) === 0 || (defaults && raw.temperature === 0.7)) &&
    ((raw.top_p ?? 1) === 1 || (defaults && raw.top_p === 0.8)) &&
    ((raw.top_k ?? 0) === 0 || raw.top_k === 1 || (defaults && raw.top_k === 20)) &&
    ((raw.repeat_penalty ?? 1) === 1 || (defaults && raw.repeat_penalty === 1.12)) &&
    (raw.repetition_penalty ?? 1) === 1 &&
    (raw.min_p ?? 0) === 0 &&
    (raw.frequency_penalty ?? 0) === 0 &&
    (raw.presence_penalty ?? 0) === 0 &&
    raw.penalty_last_n == null &&
    raw.repeat_last_n == null
  )
}

type Prepared = { native: Native; worker: MayaWorker }
// Only a Maya session may resize its process. R2 always keeps its READY window.
export class DeepSeekAuto {
  private readonly instanceId = randomUUID()
  private readonly close = new AbortController()
  private currentPid?: number
  private window = 0
  private switching?: Promise<void>
  private failed = false
  private timeout = 0
  constructor(
    private current: Native,
    private readonly maya?: {
      worker: MayaWorker
      prepare(context: number, signal: AbortSignal): Promise<Prepared>
      capacity: number
    }
  ) {}
  get runtime() {
    return this.maya ? ('maya-ds4' as const) : ('ds41-r2' as const)
  }
  get capacity() {
    return this.maya?.capacity ?? this.window
  }
  get pid() {
    return this.currentPid
  }
  get contextLength() {
    return this.window
  }
  async start(timeout: number, signal?: AbortSignal) {
    this.timeout = timeout
    const startup = AbortSignal.any([
      this.close.signal,
      AbortSignal.timeout(timeout),
      ...(signal ? [signal] : []),
    ])
    return this.ready(startup)
  }
  private async ready(startup: AbortSignal) {
    startup.throwIfAborted()
    await this.current.start(this.timeout, startup)
    for (;;) {
      startup.throwIfAborted()
      const state = await this.current.status()
      startup.throwIfAborted()
      if (state.state === 'ready' && state.hostPid) {
        this.currentPid = state.hostPid
        this.window = this.current.contextLength
        return { ...state, instanceId: this.instanceId }
      }
      if (state.state !== 'starting')
        throw new AtomicCoreError('MODEL_LOAD_FAILED', 'DeepSeek worker failed to start.', state.error)
      await sleep(100, undefined, { signal: startup })
    }
  }

  async status(): Promise<StrataControlStatus> {
    if (this.failed) return { state: 'failed', instanceId: this.instanceId }
    if (this.switching) return { state: 'ready', instanceId: this.instanceId }
    const current = this.current
    const state = await current.status()
    if (current !== this.current || this.switching) return this.status()
    return { ...state, instanceId: this.instanceId }
  }
  private async growMaya(context: number, signal: AbortSignal, prepared?: Prepared) {
    if (!this.maya) throw new Error('R2 cannot resize a running session.')
    if (!(await this.current.stop()))
      throw new AtomicCoreError('GPU_BUSY', 'DeepSeek worker exit was not confirmed.')
    signal.throwIfAborted()
    const { native, worker } = prepared ?? (await this.maya.prepare(context, signal))
    signal.throwIfAborted()
    this.current = native
    await this.ready(signal)
    this.maya.worker = worker
  }
  async select(
    raw: Record<string, unknown>,
    ids: number[],
    images: number,
    max?: number,
    prepareImages?: (worker: MayaWorker, context: number) => Promise<void>
  ) {
    if (this.failed || this.close.signal.aborted) throw new Error('DeepSeek session unavailable.')
    if (this.maya) {
      if (ids.length >= this.capacity)
        throw new OpenAiRequestError(
          400,
          'Prompt exceeds the Maya context window.',
          'messages',
          'invalid_request_error',
          'context_length_exceeded'
        )
      if (images > 8) throw invalidRequest('At most eight images per request.', 'messages')
      // Each image replaces one placeholder with at most 1024 positions.
      const need = Math.min(this.capacity, ids.length + (max ?? mayaGrowthReserve) + images * 1023)
      const reuse = need <= this.window
      const context = reuse ? this.window : Math.min(this.capacity, Math.max(this.window * 2, need))
      const signal = AbortSignal.any([this.close.signal, AbortSignal.timeout(this.timeout)])
      let prepared: Prepared | undefined
      if (images && prepareImages) {
        if (!reuse) prepared = await this.maya.prepare(context, signal)
        await prepareImages(prepared?.worker ?? this.maya.worker, context)
        signal.throwIfAborted()
      }
      if (!reuse) {
        this.switching = this.growMaya(context, signal, prepared)
        try {
          await this.switching
        } catch (error) {
          this.failed = true
          throw error
        } finally {
          delete this.switching
        }
      }
      return this.maya.worker
    }
    validateRequest(raw)
    if (images) throw invalidRequest('R2 accepts text only.', 'messages')
    if (!greedy(raw))
      throw invalidRequest(
        'R2 requires greedy decoding without sampling filters or penalties.',
        'temperature'
      )
    if (
      raw.tool_choice != null &&
      raw.tool_choice !== 'auto' &&
      !(raw.tool_choice === 'none' && !(Array.isArray(raw.tools) && raw.tools.length))
    )
      throw invalidRequest('R2 supports automatic tool selection only.', 'tool_choice')
    if (ids[0] !== 0 || ids.at(-2) !== 128804 || (ids.at(-1) !== 128821 && ids.at(-1) !== 128822))
      throw invalidRequest('Invalid DeepSeek chat template.', 'messages')
    if (ids.length + 8 >= this.window)
      throw new OpenAiRequestError(
        400,
        'Prompt exceeds the R2 context window including eight reserved positions.',
        'messages',
        'invalid_request_error',
        'context_length_exceeded'
      )
  }
  generate(...args: Parameters<AtomicProcess['generate']>) {
    if (this.failed || this.switching || this.close.signal.aborted)
      throw new Error('DeepSeek session unavailable.')
    return this.current.generate(...args)
  }
  async stop() {
    this.close.abort()
    await this.switching?.catch(() => {})
    return this.current.stop()
  }
}
