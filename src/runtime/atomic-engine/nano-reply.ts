import { randomUUID } from 'node:crypto'
import { isRecord, type Delta, type FinishReason } from '../shared/index.js'

interface Proposal {
  name: string
  arguments?: string
}

function validArguments(value: string) {
  try {
    return isRecord(JSON.parse(value))
  } catch {
    return false
  }
}

// Only the tokenizer can open a call. A v15 call group ends at EOS, so even
// SSE clients must wait for the entire group before receiving actionable deltas.
export class NanoReplyParser {
  private content = ''
  private reasoning = ''
  private depth = 0
  private pending = ''
  private proposals: Proposal[] = []
  private malformed = false
  private calls: { id: string; type: 'function'; function: { name: string; arguments: string } }[] = []
  stopped = false

  constructor(
    private readonly stops: readonly string[],
    private readonly tools: { names: ReadonlySet<string>; parallel: boolean }
  ) {}

  control(marker: string): Delta[] {
    if (this.stopped) return []
    if (marker === '[THINK]') {
      if (this.proposals.length) this.malformed = true
      this.depth++
      return this.emit(this.pending.length)
    }
    if (marker === '[/THINK]' && this.depth) {
      this.depth--
      return []
    }
    if (this.depth || !this.tools.names.size) return this.add(marker)
    if (marker === '[TOOL_CALLS]') {
      this.proposals.push({ name: '' })
      return this.emit(this.pending.length)
    }
    const current = this.proposals.at(-1)
    if (marker === '[ARGS]' && current && current.arguments === undefined) {
      current.arguments = ''
      return []
    }
    this.malformed = true
    return this.add(marker)
  }

  add(text: string): Delta[] {
    if (this.stopped || !text) return []
    if (this.depth) {
      this.reasoning += text
      return [{ reasoning_content: text }]
    }
    const current = this.proposals.at(-1)
    if (current) {
      if (current.arguments === undefined) current.name += text
      else current.arguments += text
      return []
    }
    this.pending += text
    let end = this.pending.length
    for (const stop of this.stops) {
      if (!stop) continue
      const index = this.pending.indexOf(stop)
      if (index >= 0) {
        this.stopped = true
        end = Math.min(end, index)
      }
    }
    if (!this.stopped) {
      for (let i = 0; i < end; i++) {
        if (this.stops.some((stop) => stop.startsWith(this.pending.slice(i)))) return this.emit(i)
      }
    }
    return this.emit(end)
  }

  private emit(length: number): Delta[] {
    const content = this.pending.slice(0, length)
    this.pending = this.stopped ? '' : this.pending.slice(length)
    this.content += content
    return content ? [{ content }] : []
  }

  flush(complete: boolean): Delta[] {
    if (!this.proposals.length) return this.emit(this.pending.length)
    if (
      !complete ||
      this.malformed ||
      (!this.tools.parallel && this.proposals.length > 1) ||
      !this.proposals.every((p) => this.tools.names.has(p.name) && p.arguments && validArguments(p.arguments))
    ) {
      this.pending = this.proposals
        .map((p) => '[TOOL_CALLS]' + p.name + (p.arguments === undefined ? '' : '[ARGS]' + p.arguments))
        .join('')
      return this.emit(this.pending.length)
    }
    this.calls = this.proposals.map((p) => ({
      id: 'call_' + randomUUID().replaceAll('-', ''),
      type: 'function',
      function: { name: p.name, arguments: p.arguments! },
    }))
    return [{ tool_calls: this.calls.map((call, index) => ({ index, ...call })) }]
  }

  finish(reason: 'length' | 'eos'): FinishReason {
    if (this.calls.length) return 'tool_calls'
    return reason === 'length' ? 'length' : 'stop'
  }

  message() {
    const content = this.content.replace(/^\s*\n/, '')
    return {
      role: 'assistant',
      content: content || !this.calls.length ? content : null,
      ...(this.reasoning.trim() ? { reasoning_content: this.reasoning.replace(/^\n+|\n+$/g, '') } : {}),
      ...(this.calls.length ? { tool_calls: this.calls } : {}),
    }
  }
}
