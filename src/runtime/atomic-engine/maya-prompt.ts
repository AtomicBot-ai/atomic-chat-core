import type { StrataCapabilities } from '../../contracts/index.js'
import { parseGeniexChatRequest } from '../geniex/index.js'
import { invalidRequest, isRecord } from '../shared/index.js'
import type { QwenTokenizer } from './tokenizer.js'

export const dsml = { open: '<｜DSML｜ calls>', close: '</｜DSML｜ calls>' }
const effort: Record<string, number> = {
  none: 75,
  minimal: 50,
  low: 50,
  medium: 75,
  high: 75,
  xhigh: 75,
  max: 100,
}
const instructions =
  '## Tools\n\nYou have access to a set of tools to help answer the user\'s question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="$TOOL_NAME">\n<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name="$TOOL_NAME2">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set ' +
  '`string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n'

function invoke(call: { name: string; arguments: string }) {
  let args
  try {
    args = JSON.parse(call.arguments || '{}')
  } catch {
    throw invalidRequest('Invalid DSML arguments.', 'messages')
  }
  if (!isRecord(args)) throw invalidRequest('Expected a DSML argument object.', 'messages')
  const rows = Object.entries(args).map(
    ([k, v]) =>
      '<｜DSML｜ parameter name="' +
      k +
      '" string="' +
      (typeof v === 'string') +
      '">' +
      (typeof v === 'string' ? v : JSON.stringify(v)) +
      '</｜DSML｜ parameter>'
  )
  return '<｜DSML｜ invoke name="' + call.name + '">\n' + rows.join('\n') + '\n</｜DSML｜ invoke>'
}

export function mayaPrompt(
  raw: unknown,
  caps: StrataCapabilities,
  tok: Pick<QwenTokenizer, 'control' | 'encode'>
) {
  const chat = parseGeniexChatRequest(raw, caps)
  if (!isRecord(raw) || !Array.isArray(raw.messages)) throw invalidRequest('Expected messages.', 'messages')
  if (chat.responseFormat)
    throw invalidRequest('Maya does not support constrained output.', 'response_format')
  if (chat.tools && !caps.tools) throw invalidRequest('Tools unavailable.', 'tools')
  const kwargs = isRecord(raw.chat_template_kwargs) ? raw.chat_template_kwargs : {}
  const level = kwargs.reasoning_effort ?? raw.reasoning_effort ?? 'high'
  const thinking =
    kwargs.enable_thinking ??
    kwargs.thinking ??
    (kwargs.thinking_mode === undefined
      ? level !== 'none' && caps.reasoning
      : kwargs.thinking_mode === 'thinking')
  const budget = typeof level === 'number' ? level : effort[String(level)]
  if (
    !budget ||
    !Number.isInteger(budget) ||
    budget < 1 ||
    budget > 100 ||
    typeof thinking !== 'boolean' ||
    (thinking && !caps.reasoning) ||
    (kwargs.thinking_mode !== undefined && !['thinking', 'chat'].includes(String(kwargs.thinking_mode)))
  )
    throw invalidRequest('Invalid DeepSeek thinking settings.', 'reasoning_effort')
  const ids: number[] = []
  const control = (s: string) => {
    ids.push(tok.control(s))
  }
  const text = (s: string) => {
    for (const t of tok.encode(s)) ids.push(t)
  }
  const markup = (s: string) => {
    for (const part of s.split(/(｜DSML｜|<\/?think>)/u))
      if (['｜DSML｜', '<think>', '</think>'].includes(part)) control(part)
      else if (part) text(part)
  }
  const tools = chat.tools?.filter(isRecord).map((t) => (isRecord(t.function) ? t.function : t))
  const messages = chat.messages
  const keep = !!tools || kwargs.drop_thinking === false
  const last = messages.findLastIndex((m, i) => m.role === 'user' || (m.role === 'system' && i > 0))
  const system = messages[0]?.role === 'system'
  control('<｜begin▁of▁sentence｜>')
  if (thinking || system || tools) control('<｜System｜>')
  if (thinking)
    text(
      'Reasoning Effort: ' +
        budget +
        ' (range 1-100, the higher the value, the more thorough the reasoning)\n\n'
    )
  if (system) text(messages[0]!.content.map((p) => (p.type === 'text' ? p.text : '')).join(''))
  if (tools)
    markup(
      '\n\n' +
        instructions +
        tools.map((t) => JSON.stringify(t)).join('\n') +
        '\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n'
    )
  let callIds: (string | null)[] = []
  for (let i = system ? 1 : 0; i < messages.length; i++) {
    const m = messages[i]!
    const body = m.content.map((p) => (p.type === 'text' ? p.text : '')).join('')
    if (m.role === 'assistant') {
      if (thinking && (keep || i > last)) {
        const original: unknown = raw.messages[i]
        const thought = isRecord(original)
          ? (original.reasoning_content ?? original.thinking ?? original.reasoning)
          : undefined
        if (typeof thought === 'string') text(thought)
        control('</think>')
      }
      text(body)
      callIds = m.tool_calls?.map((c) => c.id) ?? []
      if (m.tool_calls?.length)
        markup('\n\n' + dsml.open + '\n' + m.tool_calls.map(invoke).join('\n') + '\n' + dsml.close)
      control('<｜end▁of▁sentence｜>')
      continue
    }
    if (m.role === 'system') {
      control('<｜System｜>')
      text(body)
    } else {
      control('<｜User｜>')
      const group = [m]
      while (['user', 'tool'].includes(messages[i + 1]?.role ?? '')) group.push(messages[++i]!)
      if (group.every((row) => row.role === 'tool' && row.tool_call_id && callIds.includes(row.tool_call_id)))
        group.sort((a, b) => callIds.indexOf(a.tool_call_id!) - callIds.indexOf(b.tool_call_id!))
      let first = true
      for (const row of group)
        for (const p of row.content) {
          if (!first) text('\n\n')
          first = false
          if (p.type === 'image') control('<｜deepseek_image｜>')
          else text(row.role === 'tool' ? '<tool_result>' + p.text + '</tool_result>' : p.text)
        }
    }
    if (!messages[i + 1] || messages[i + 1]?.role === 'assistant') {
      control('<｜Assistant｜>')
      control(thinking && (keep || i >= last) ? '<think>' : '</think>')
    }
  }
  return { chat, ids, thinking }
}

export function mayaToolCalls(body: string, tools: readonly unknown[]) {
  const allowed = new Set(
    tools.filter(isRecord).map((t) => (isRecord(t.function) ? t.function.name : t.name))
  )
  const calls = []
  const invoke = /<｜DSML｜ invoke name="([^"]+)">\s*([\s\S]*?)<\/｜DSML｜ invoke>\s*/gy
  const input = body.trim()
  while (invoke.lastIndex < input.length) {
    const row = invoke.exec(input)
    if (!row || !allowed.has(row[1])) return null
    const params =
      /<｜DSML｜ parameter name="([^"]+)" string="(true|false)">([\s\S]*?)<\/｜DSML｜ parameter>\s*/gy
    const fields = row[2]!.trim()
    const args: Record<string, unknown> = Object.create(null)
    while (params.lastIndex < fields.length) {
      const p = params.exec(fields)
      if (!p || Object.hasOwn(args, p[1]!)) return null
      try {
        args[p[1]!] = p[2] === 'true' ? p[3] : JSON.parse(p[3]!)
      } catch {
        return null
      }
    }
    calls.push({ name: row[1]!, arguments: JSON.stringify(args) })
  }
  return calls.length ? calls : null
}
