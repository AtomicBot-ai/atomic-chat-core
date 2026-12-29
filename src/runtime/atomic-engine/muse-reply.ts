import { randomUUID } from 'node:crypto'
import type { Delta, FinishReason } from '../shared/index.js'
import { museInvocation } from './muse-atem.js'

function heldLength(text: string, markers: readonly string[]) {
  let held = 0
  for (const marker of markers) {
    for (let n = Math.min(text.length, marker.length - 1); n > held; n--) {
      if (text.endsWith(marker.slice(0, n))) {
        held = n
        break
      }
    }
  }
  return held
}

type Call = { id: string; type: 'function'; function: { name: string; arguments: string } }

export class MuseReplyParser {
  private state: 'header' | 'hidden' | 'visible' | 'call' | 'boundary' | 'end' | 'invalid' = 'header'
  // The prompt already supplied <|start|>assistant for the first message.
  private pending = 'assistant'
  private recipient = ''
  private content = ''
  private readonly proposals: Call[] = []
  private calls: Call[] = []
  stopped = false

  constructor(
    private readonly stops: readonly string[],
    private readonly tools: readonly unknown[] = [],
    private readonly parallel = true
  ) {}

  // Invoked only for special token IDs. Never search decoded text for a header,
  // even when a hidden message quotes the full structure of another message.
  control(marker: string): Delta[] {
    if (this.stopped || this.state === 'invalid') return []
    if (this.state === 'visible') {
      this.state = 'end'
      this.stopped = marker !== '<|eot|>' && marker !== '<|end_of_text|>'
      return this.emit(this.pending.length)
    }
    if (this.state === 'boundary' && marker === '<|start|>') {
      this.state = 'header'
      return []
    }
    if (this.state === 'header' && marker === '<|message|>') {
      const match = /^assistant to=([^\s<>]+)$/.exec(this.pending)
      this.pending = ''
      if (!match) {
        this.state = 'invalid'
        return []
      }
      this.recipient = match[1]!
      if (this.recipient === 'user') {
        this.proposals.length = 0
        this.state = 'visible'
      } else if (this.recipient === 'self' || this.recipient === 'commentary') this.state = 'hidden'
      else this.state = this.tools.length ? 'call' : 'hidden'
      return []
    }
    const terminal = marker === '<|eot|>' || marker === '<|end_of_text|>'
    if (this.state === 'call' && (terminal || marker === '<|eom|>')) {
      const fn = museInvocation(this.pending, this.recipient, this.tools)
      this.pending = ''
      if (fn && (this.parallel || !this.proposals.length)) {
        this.proposals.push({
          id: 'call_' + randomUUID().replaceAll('-', ''),
          type: 'function',
          function: fn,
        })
        this.state = terminal ? 'end' : 'boundary'
        return []
      }
    }
    if (this.state === 'hidden' && marker === '<|eom|>') this.state = 'boundary'
    else this.state = 'invalid'
    return []
  }

  add(text: string): Delta[] {
    if (this.stopped || !text || this.state === 'hidden' || this.state === 'invalid') return []
    if (this.state === 'boundary' || this.state === 'end') {
      this.state = 'invalid'
      return []
    }
    this.pending += text
    if (this.state !== 'visible') return []
    let cut = this.pending.length
    for (const marker of this.stops) {
      if (!marker) continue
      const index = this.pending.indexOf(marker)
      if (index >= 0) cut = Math.min(cut, index)
    }
    this.stopped = cut < this.pending.length
    return this.emit(this.stopped ? cut : cut - heldLength(this.pending, this.stops))
  }

  private emit(length: number): Delta[] {
    const content = this.pending.slice(0, length)
    this.pending = this.stopped ? '' : this.pending.slice(length)
    this.content += content
    return content ? [{ content }] : []
  }

  flush(complete: boolean): Delta[] {
    if (this.state === 'visible') return this.emit(this.pending.length)
    // r16 may consume the terminal ID itself. Only DONE stop can stand in for
    // it, and an EOM still promises another message, never a finished group.
    if (!complete || this.stopped) return []
    if (this.state === 'call') this.control('<|eot|>')
    if (this.state !== 'end' || !this.proposals.length) return []
    this.calls = this.proposals
    return [{ tool_calls: this.calls.map((call, index) => ({ index, ...call })) }]
  }

  finish(reason: 'length' | 'eos'): FinishReason {
    if (this.calls.length) return 'tool_calls'
    return reason === 'length' && !this.stopped ? 'length' : 'stop'
  }

  message() {
    return this.calls.length
      ? { role: 'assistant', content: null, tool_calls: this.calls }
      : { role: 'assistant', content: this.content }
  }
}
