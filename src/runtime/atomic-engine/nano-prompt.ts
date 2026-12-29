import type { StrataCapabilities } from '../../contracts/index.js'
import { invalidRequest, isRecord, parseCommonChatRequest, textOf } from '../shared/index.js'
import type { QwenTokenizer } from './tokenizer.js'

function validName(name: unknown): name is string {
  return typeof name === 'string' && /^[a-zA-Z0-9_-]{1,64}$/.test(name)
}

// Tekken v15 uses JSON with spaces after separators, including in nested schemas.
function tekkenJson(value: unknown) {
  return JSON.stringify(value).replace(/"(?:\\.|[^"\\])*"|[:,]/g, (s) => (s.length === 1 ? s + ' ' : s))
}

function definitions(tools: unknown[] | null) {
  const names = new Set<string>()
  const available = tools?.map((t) => {
    if (!isRecord(t) || t.type !== 'function' || !isRecord(t.function))
      throw invalidRequest('Nano expects function tools.', 'tools')
    const { name, description = '', parameters = {}, strict } = t.function
    if (!validName(name) || names.has(name))
      throw invalidRequest('Expected unique OpenAI function names.', 'tools')
    if (
      typeof description !== 'string' ||
      !isRecord(parameters) ||
      (parameters.type !== undefined && parameters.type !== 'object') ||
      (parameters.properties !== undefined && !isRecord(parameters.properties)) ||
      (parameters.required !== undefined &&
        (!Array.isArray(parameters.required) || parameters.required.some((k) => typeof k !== 'string')))
    )
      throw invalidRequest('Invalid Nano function definition.', 'tools')
    if (strict != null && strict !== false)
      throw invalidRequest('Nano does not support strict tool schemas.', 'tools')
    names.add(name)
    return { type: 'function', function: { name, description, parameters } }
  })
  return { names, available }
}

function argumentsObject(value: unknown) {
  if (typeof value === 'string') {
    try {
      value = JSON.parse(value)
    } catch {
      throw invalidRequest('Invalid tool arguments JSON.', 'messages')
    }
  }
  if (!isRecord(value)) throw invalidRequest('Tool arguments must be an object.', 'messages')
  return value
}

export function nanoPrompt(
  raw: unknown,
  caps: StrataCapabilities,
  tok: Pick<QwenTokenizer, 'control' | 'encode'>
) {
  if (!isRecord(raw) || !Array.isArray(raw.messages)) throw invalidRequest('Expected messages.', 'messages')
  const chat = { ...parseCommonChatRequest(raw, caps), images: [] }
  if (raw.functions != null || raw.function_call != null || (raw.tools != null && !Array.isArray(raw.tools)))
    throw invalidRequest('Expected an array of OpenAI tools.', 'tools')
  if (chat.tools && !caps.tools) throw invalidRequest('Tools unavailable.', 'tools')
  if (raw.parallel_tool_calls != null && typeof raw.parallel_tool_calls !== 'boolean')
    throw invalidRequest('Expected a boolean.', 'parallel_tool_calls')
  const { names, available } = definitions(chat.tools)
  if (chat.responseFormat)
    throw invalidRequest('Nano does not support constrained output.', 'response_format')
  const kwargs = isRecord(raw.chat_template_kwargs) ? raw.chat_template_kwargs : {}
  const effort = kwargs.reasoning_effort ?? raw.reasoning_effort ?? 'low'
  if (
    typeof effort !== 'string' ||
    !['low', 'high', 'max'].includes(effort) ||
    (raw.reasoning_effort !== undefined && raw.reasoning_effort !== effort) ||
    (kwargs.enable_thinking !== undefined && kwargs.enable_thinking !== true) ||
    (kwargs.thinking !== undefined && kwargs.thinking !== true) ||
    (kwargs.thinking_mode !== undefined && kwargs.thinking_mode !== 'thinking')
  )
    throw invalidRequest('Unsupported or conflicting Nano reasoning settings.', 'reasoning_effort')

  const ids = [tok.control('<s>')]
  function text(value: string) {
    for (const id of tok.encode(value)) ids.push(id)
  }
  function block(name: string, value: string) {
    ids.push(tok.control('[' + name + ']'))
    text(value)
    ids.push(tok.control('[/' + name + ']'))
  }
  const messages: unknown[] = raw.messages
  const first = messages[0]
  const system = isRecord(first) && (first.role === 'system' || first.role === 'developer')
  if (system) block('SYSTEM_PROMPT', textOf(first.content, 'messages'))
  if (available) {
    // Fail before generation if this vocabulary cannot carry the whole exchange.
    for (const token of ['[TOOL_CALLS]', '[ARGS]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]']) tok.control(token)
    block('AVAILABLE_TOOLS', tekkenJson(available))
  }
  block('MODEL_SETTINGS', '{"reasoning_effort": "' + effort + '"}')
  // v15 has no call IDs on the token stream. Pair results by OpenAI ID before
  // rendering them in call order, even if the client completed them in reverse.
  const seen = new Set<string>()
  const pending = new Map<string, string | undefined>()
  let remaining = 0
  for (const m of messages.slice(system ? 1 : 0)) {
    if (!isRecord(m) || m.function_call != null || (m.role !== 'assistant' && m.tool_calls != null))
      throw invalidRequest('Invalid Nano message.', 'messages')
    const content = textOf(m.content, 'messages')
    if (m.role === 'tool') {
      const id = m.tool_call_id
      if (typeof id !== 'string' || !pending.has(id) || pending.get(id) !== undefined || m.content == null)
        throw invalidRequest('Expected one result per outstanding tool call.', 'messages')
      pending.set(id, content)
      if (--remaining === 0) {
        for (const result of pending.values()) block('TOOL_RESULTS', result!)
        pending.clear()
      }
      continue
    }
    if (remaining) throw invalidRequest('Missing tool results.', 'messages')
    if (m.role === 'user' && m.content != null) {
      block('INST', content)
      continue
    }
    if (m.role !== 'assistant' || (m.tool_calls != null && !Array.isArray(m.tool_calls)))
      throw invalidRequest('Expected a user or assistant message.', 'messages')
    text(content)
    for (const call of m.tool_calls ?? []) {
      if (
        !caps.tools ||
        !isRecord(call) ||
        call.type !== 'function' ||
        !isRecord(call.function) ||
        !validName(call.function.name) ||
        typeof call.id !== 'string' ||
        !call.id.trim() ||
        seen.has(call.id)
      )
        throw invalidRequest('Expected a function call with a unique ID.', 'messages')
      seen.add(call.id)
      pending.set(call.id, undefined)
      remaining++
      ids.push(tok.control('[TOOL_CALLS]'))
      text(call.function.name)
      ids.push(tok.control('[ARGS]'))
      text(tekkenJson(argumentsObject(call.function.arguments)))
    }
    ids.push(tok.control('</s>'))
  }
  const last = messages.at(-1)
  if (remaining || !isRecord(last) || (last.role !== 'user' && last.role !== 'tool'))
    throw invalidRequest('Expected a final user message or complete tool results.', 'messages')
  // The model emits the opening reasoning token itself.
  return { chat, ids, thinking: false, nanoTools: { names, parallel: raw.parallel_tool_calls !== false } }
}
