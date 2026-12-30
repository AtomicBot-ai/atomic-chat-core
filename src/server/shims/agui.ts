/**
 * The AG-UI protocol (ag-ui.com) over Chat Completions: one `RunAgentInput` becomes one streamed
 * request, and its chunks become the run's events. The caller's tools go to the model and their
 * calls come back to the caller; nothing is run here.
 */

import { isJsonObject } from './json.js'
import type { JsonObject, JsonValue } from './json.js'

const list = (value: JsonValue | undefined): JsonValue[] => (Array.isArray(value) ? value : [])

/** The words of a message; anything but text is refused rather than dropped. */
function textOf(content: JsonValue | undefined): string {
  if (content === undefined || content === null) return ''
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) throw new Error('Message content must be text.')
  return content
    .map((part) => {
      if (!isJsonObject(part) || part['type'] !== 'text' || typeof part['text'] !== 'string')
        throw new Error('Only text content is supported.')
      return part['text']
    })
    .join('\n')
}

/** Throws `Error` with a caller-facing message for anything it cannot run. */
export function agUiToChatRequest(input: JsonValue, model: string): JsonObject {
  if (
    !isJsonObject(input) ||
    typeof input['threadId'] !== 'string' ||
    typeof input['runId'] !== 'string' ||
    !Array.isArray(input['messages'])
  )
    throw new Error('threadId, runId and messages are required.')
  if (list(input['resume']).length > 0)
    throw new Error('This agent raises no interrupts, so there is nothing to resume.')

  // One leading system message: strict chat templates refuse a second.
  const system: string[] = []
  const messages: JsonValue[] = []
  for (const message of input['messages']) {
    if (!isJsonObject(message)) throw new Error('Every message must be an object.')
    const role = message['role']
    if (role === 'reasoning' || role === 'activity') continue
    const content = textOf(message['content'])
    if (role === 'system' || role === 'developer') system.push(content)
    else if (role === 'user') messages.push({ role, content })
    else if (role === 'tool') messages.push({ role, tool_call_id: message['toolCallId'] ?? '', content })
    else if (role === 'assistant') {
      const calls = list(message['toolCalls'])
      messages.push(calls.length > 0 ? { role, content, tool_calls: calls } : { role, content })
    } else throw new Error(`Unknown message role: ${String(role)}`)
  }
  for (const item of list(input['context'])) {
    if (isJsonObject(item)) system.push(`${textOf(item['description'])}: ${textOf(item['value'])}`)
  }
  const state = input['state']
  if (isJsonObject(state) && Object.keys(state).length > 0)
    system.push(`Shared state: ${JSON.stringify(state)}`)
  if (system.length > 0) messages.unshift({ role: 'system', content: system.join('\n') })

  const tools = list(input['tools']).map((tool): JsonValue => {
    if (!isJsonObject(tool) || typeof tool['name'] !== 'string') throw new Error('Every tool needs a name.')
    return {
      type: 'function',
      function: {
        name: tool['name'],
        description: tool['description'] ?? '',
        parameters: tool['parameters'] ?? { type: 'object', properties: {} },
      },
    }
  })
  return { model, messages, stream: true, ...(tools.length > 0 ? { tools } : {}) }
}

/** Turns one answer's chat completion chunks into AG-UI events. */
export class AgUiRun {
  private readonly messageId: string
  private textOpen = false
  private reasoningOpen = false
  /** Upstream index of each open tool call, and its id. */
  private readonly calls = new Map<number, string>()
  private over = false

  constructor(
    private readonly threadId: string,
    private readonly runId: string
  ) {
    this.messageId = `${runId}-message`
  }

  get finished(): boolean {
    return this.over
  }

  started(): JsonObject {
    return { type: 'RUN_STARTED', threadId: this.threadId, runId: this.runId }
  }

  chunk(chunk: JsonValue): JsonObject[] {
    if (this.over || !isJsonObject(chunk)) return []
    const failure = chunk['error']
    if (failure !== undefined && failure !== null) {
      const message = isJsonObject(failure) ? failure['message'] : failure
      return [this.error(typeof message === 'string' ? message : 'The model failed.')]
    }
    const choice = list(chunk['choices'])[0]
    if (!isJsonObject(choice)) return []
    const delta = isJsonObject(choice['delta']) ? choice['delta'] : {}
    const out: JsonObject[] = []

    const thought = delta['reasoning_content'] ?? delta['reasoning']
    if (typeof thought === 'string' && thought !== '') {
      const messageId = `${this.messageId}-reasoning`
      if (!this.reasoningOpen) {
        this.reasoningOpen = true
        out.push(
          { type: 'REASONING_START', messageId },
          { type: 'REASONING_MESSAGE_START', messageId, role: 'reasoning' }
        )
      }
      out.push({ type: 'REASONING_MESSAGE_CONTENT', messageId, delta: thought })
    }

    const text = delta['content']
    if (typeof text === 'string' && text !== '') {
      this.endReasoning(out)
      if (!this.textOpen) {
        this.textOpen = true
        out.push({ type: 'TEXT_MESSAGE_START', messageId: this.messageId, role: 'assistant' })
      }
      out.push({ type: 'TEXT_MESSAGE_CONTENT', messageId: this.messageId, delta: text })
    }

    for (const call of list(delta['tool_calls'])) {
      if (!isJsonObject(call)) continue
      this.endReasoning(out)
      this.endText(out)
      const index = typeof call['index'] === 'number' ? call['index'] : 0
      const fn = isJsonObject(call['function']) ? call['function'] : {}
      let toolCallId = this.calls.get(index)
      if (toolCallId === undefined) {
        toolCallId = typeof call['id'] === 'string' ? call['id'] : `${this.runId}-call-${index}`
        this.calls.set(index, toolCallId)
        out.push({
          type: 'TOOL_CALL_START',
          toolCallId,
          toolCallName: typeof fn['name'] === 'string' ? fn['name'] : '',
          parentMessageId: this.messageId,
        })
      }
      const args = fn['arguments']
      if (typeof args === 'string' && args !== '')
        out.push({ type: 'TOOL_CALL_ARGS', toolCallId, delta: args })
    }

    if (typeof choice['finish_reason'] === 'string') out.push(...this.done())
    return out
  }

  /** Closes what is open and ends the run; nothing after the first end. */
  done(): JsonObject[] {
    if (this.over) return []
    this.over = true
    const out: JsonObject[] = []
    this.endReasoning(out)
    this.endText(out)
    for (const toolCallId of this.calls.values()) out.push({ type: 'TOOL_CALL_END', toolCallId })
    this.calls.clear()
    out.push({ type: 'RUN_FINISHED', threadId: this.threadId, runId: this.runId })
    return out
  }

  error(message: string): JsonObject {
    this.over = true
    return { type: 'RUN_ERROR', message }
  }

  private endReasoning(out: JsonObject[]): void {
    if (!this.reasoningOpen) return
    this.reasoningOpen = false
    const messageId = `${this.messageId}-reasoning`
    out.push({ type: 'REASONING_MESSAGE_END', messageId }, { type: 'REASONING_END', messageId })
  }

  private endText(out: JsonObject[]): void {
    if (!this.textOpen) return
    this.textOpen = false
    out.push({ type: 'TEXT_MESSAGE_END', messageId: this.messageId })
  }
}
