import type { StrataCapabilities } from '../../contracts/index.js'
import { parseGeniexChatRequest } from '../geniex/index.js'
import { invalidRequest, isRecord } from '../shared/index.js'
import type { QwenTokenizer } from './tokenizer.js'

export function nanoPrompt(
  raw: unknown,
  caps: StrataCapabilities,
  tok: Pick<QwenTokenizer, 'control' | 'encode'>
) {
  const chat = parseGeniexChatRequest(raw, caps)
  if (!isRecord(raw)) throw invalidRequest('Expected a chat request.', 'messages')
  if (chat.tools) throw invalidRequest('Nano supports text only.', 'tools')
  if (chat.images.length) throw invalidRequest('Nano supports text only.', 'messages')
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
  const content = (m: (typeof chat.messages)[number]) =>
    m.content.map((p) => (p.type === 'text' ? p.text : '')).join('')
  const first = chat.messages[0]
  const system = first?.role === 'system'
  if (system) block('SYSTEM_PROMPT', content(first))
  block('MODEL_SETTINGS', '{"reasoning_effort": "' + effort + '"}')
  for (const m of chat.messages.slice(system ? 1 : 0)) {
    if (m.role === 'user') block('INST', content(m))
    else if (m.role === 'assistant' && !m.tool_calls?.length) {
      text(content(m))
      ids.push(tok.control('</s>'))
    } else throw invalidRequest('Nano expects an optional initial system message and text turns.', 'messages')
  }
  // The model emits the opening reasoning token itself.
  return { chat, ids, thinking: false }
}
