import { invalidRequest, isRecord } from '../shared/index.js'
import { parseGeniexChatRequest } from '../geniex/index.js'
import type { StrataCapabilities } from '../../contracts/index.js'
import type { QwenTokenizer } from './tokenizer.js'

const toolPrefix =
  '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n'

export function qwenPrompt(
  raw: unknown,
  caps: StrataCapabilities,
  tokenizer: Pick<QwenTokenizer, 'control' | 'encode'>
) {
  const chat = parseGeniexChatRequest(raw, caps)
  if (!isRecord(raw) || !Array.isArray(raw.messages))
    throw invalidRequest('Expected chat messages.', 'messages')
  if (chat.tools && !caps.tools)
    throw invalidRequest('This Atomic Engine build does not support tools.', 'tools')
  if (chat.responseFormat)
    throw invalidRequest(
      'This Atomic Engine protocol does not support constrained output.',
      'response_format'
    )
  const kwargs = isRecord(raw.chat_template_kwargs) ? raw.chat_template_kwargs : {}
  const requested = kwargs.reasoning_effort ?? raw.reasoning_effort
  const effort =
    requested === 'none'
      ? 'off'
      : (requested ?? ((kwargs.enable_thinking ?? caps.reasoning) ? 'high' : 'off'))
  if (
    !['xhigh', 'high', 'low', 'off'].includes(String(effort)) ||
    (kwargs.enable_thinking !== undefined && kwargs.enable_thinking !== (effort !== 'off')) ||
    (!caps.reasoning && effort !== 'off')
  )
    throw invalidRequest('Unsupported or conflicting Qwen4 reasoning settings.', 'reasoning_effort')
  const ids: number[] = []
  const text = (s: string) => {
    for (const id of tokenizer.encode(s)) ids.push(id)
  }
  const control = (s: string) => {
    ids.push(tokenizer.control(s))
  }
  const start = (role: string) => {
    control('<|im_start|>')
    text(role + '\n')
  }
  const end = () => {
    control('<|im_end|>')
    text('\n')
  }
  start('system')
  text('Reasoning effort is set to ' + effort + '.')
  if (chat.tools) {
    text(
      '\n\n' +
        toolPrefix +
        chat.tools.map((t) => JSON.stringify(t)).join('\n') +
        '\n</tools>\n\nIf you choose to call a function, use exactly this format:\n'
    )
    control('<tool_call>')
    text(
      '\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n'
    )
    control('</tool_call>')
  }
  end()
  let callIds: (string | null)[] = []
  const lastUser = chat.messages.map((m) => m.role).lastIndexOf('user')
  const rows = chat.messages.map((m, i) => ({ m, i }))
  for (let i = 0; i < rows.length; i++) {
    if (rows[i]!.m.role === 'assistant') callIds = rows[i]!.m.tool_calls?.map((c) => c.id) ?? []
    if (rows[i]!.m.role !== 'tool') continue
    let j = i
    while (j < rows.length && rows[j]!.m.role === 'tool') j++
    const run = rows.slice(i, j)
    if (run.every(({ m }) => m.tool_call_id && callIds.includes(m.tool_call_id))) {
      run.sort((a, b) => callIds.indexOf(a.m.tool_call_id!) - callIds.indexOf(b.m.tool_call_id!))
      for (let k = 0; k < run.length; k++) rows[i + k] = run[k]!
    }
    i = j - 1
  }
  for (const { m, i } of rows) {
    start(m.role)
    const content = m.content.map((p) => (p.type === 'text' ? p.text : '')).join('')
    if (m.role === 'assistant') {
      control('<think>')
      const row: unknown = raw.messages[i]
      const reasoning = isRecord(row) ? (row.reasoning_content ?? row.reasoning) : undefined
      if (typeof reasoning === 'string' && (kwargs.preserve_thinking !== false || i >= lastUser))
        text(reasoning.trim())
      control('</think>')
      text(content.trim())
      for (const call of m.tool_calls ?? []) {
        let args: unknown
        try {
          args = JSON.parse(call.arguments || '{}')
        } catch {
          throw invalidRequest('Invalid tool arguments.', 'messages')
        }
        if (!isRecord(args)) throw invalidRequest('Tool arguments must be an object.', 'messages')
        control('<tool_call>')
        text(
          '\n<function=' +
            call.name +
            '>\n' +
            Object.entries(args)
              .map(
                ([k, v]) =>
                  '<parameter=' +
                  k +
                  '>\n' +
                  (typeof v === 'string' ? v : JSON.stringify(v)) +
                  '\n</parameter>\n'
              )
              .join('') +
            '</function>\n'
        )
        control('</tool_call>')
      }
    } else text(content + (m.role === 'tool' ? '\n' : ''))
    end()
  }
  start('assistant')
  control('<think>')
  if (effort === 'off') control('</think>')
  return { chat, ids, thinking: effort !== 'off' }
}

// Interpret XML parameters against the requested function's schema so a string such as "42" stays a string.
export function qwenToolCall(body: string, tools: readonly unknown[]) {
  const fn = /^\s*<function=([^<>\s]+)>\s*([\s\S]*?)\s*<\/function>\s*$/.exec(body)
  if (!fn) return null
  const declared = tools
    .filter(isRecord)
    .map((t) => t.function)
    .filter(isRecord)
    .find((f) => f.name === fn[1])
  if (!declared) return null
  const schema =
    isRecord(declared.parameters) && isRecord(declared.parameters.properties)
      ? declared.parameters.properties
      : {}
  const args: Record<string, unknown> = Object.create(null)
  const pattern = /<parameter=([^<>\s]+)>\n?([\s\S]*?)\n?<\/parameter>\s*/gy
  const fields = fn[2]!.trim()
  while (pattern.lastIndex < fields.length) {
    const m = pattern.exec(fields)
    if (!m) return null
    const name = m[1]!,
      value = m[2]!,
      field = schema[name]
    if (isRecord(field) && field.type && field.type !== 'string') {
      try {
        args[name] = JSON.parse(value)
      } catch {
        args[name] = value
      }
    } else args[name] = value
  }
  return [{ name: fn[1]!, arguments: JSON.stringify(args) }]
}
