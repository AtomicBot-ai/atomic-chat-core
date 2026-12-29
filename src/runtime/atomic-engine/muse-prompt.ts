import type { StrataCapabilities } from '../../contracts/index.js'
import { invalidRequest, isRecord, parseCommonChatRequest } from '../shared/index.js'
import type { QwenTokenizer } from './tokenizer.js'

// Fixed system text from tokenizer.chat_template in AtomicChat Muse Glimmer 1.5.
// OpenAI function tools share the single unnamed namespace in this template.
const toolInstructions = `In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas`
const examples = `Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as \`example_function_name_1\` rather than \`example_tool_name_1.example_function_name_1\`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.`

function recipients(first?: string) {
  return [
    'Use the appropriate recipient for each message:\n',
    '- "self": private reasoning and tool planning.',
    '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.',
    ...(first ? ['- "tool" or "[tool name]": the name of the tool to call.'] : []),
    '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n',
    `# Valid recipients: "self", "commentary", ${first ? `"[func_name] (e.g., ${first})", ` : ''}"user".`,
  ].join('\n')
}

// r16's OpenAI frontend normalizes high to xhigh before rendering the GGUF.
// A disabled effort leaves no template setting, which Muse renders as low.
function effort(value: unknown) {
  if (value == null || value === '') return undefined
  if (value === false) return 'off'
  if (typeof value === 'string') {
    const key = value.trim().toLowerCase()
    if (['none', 'minimal', 'off', 'disabled', 'false'].includes(key)) return 'off'
    if (key === 'low') return 8
    if (key === 'medium') return 32
    if (['high', 'xhigh', 'max', 'maximum'].includes(key)) return 512
  }
  throw invalidRequest('Unsupported Muse reasoning effort.', 'reasoning_effort')
}

function reasoningStrength(raw: Record<string, unknown>) {
  const nested = isRecord(raw.reasoning) ? raw.reasoning.effort : undefined
  let level = effort(raw.reasoning_effort) ?? effort(nested)
  const kwargs = raw.chat_template_kwargs ?? {}
  if (!isRecord(kwargs)) throw invalidRequest('Expected template options.', 'chat_template_kwargs')
  for (const [key, value] of Object.entries(kwargs)) {
    if (key === 'enable_thinking' && !value) level = 'off'
    if ((key === 'reasoning_effort' || key === 'thinking_mode') && level !== 'off')
      level = effort(value) ?? level
  }
  return level === 'off' ? 8 : (level ?? 8)
}

function escapeText(value: string) {
  return value.replaceAll('<|', '< |').replaceAll('<image>', '< image>').replaceAll('<video>', '< video>')
}

function attribute(key: string) {
  return escapeText(key)
    .replace(/[\r\n]/g, ' ')
    .replaceAll('&', '&amp;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
}

function functionName(name: unknown): name is string {
  return (
    typeof name === 'string' &&
    /^[a-zA-Z0-9_-]{1,64}$/.test(name) &&
    !['self', 'user', 'commentary', 'developer', 'system'].includes(name)
  )
}

// The template's tojson filter separates fields and values with a space.
function json(value: unknown) {
  return JSON.stringify(value).replace(/"(?:\\.|[^"\\])*"|[:,]/g, (s) => (s.length === 1 ? s + ' ' : s))
}

function definitions(tools: unknown[]) {
  const names = new Set<string>()
  const lines = tools.map((tool) => {
    if (!isRecord(tool) || tool.type !== 'function' || !isRecord(tool.function))
      throw invalidRequest('Muse expects OpenAI function tools.', 'tools')
    const { name, description = '', parameters = {}, strict, defer_loading } = tool.function
    if (!functionName(name) || names.has(name))
      throw invalidRequest('Expected unique function names distinct from Muse recipients.', 'tools')
    if ((strict != null && strict !== false) || defer_loading || tool.defer_loading)
      throw invalidRequest('Muse does not support strict or deferred functions.', 'tools')
    if (
      typeof description !== 'string' ||
      !isRecord(parameters) ||
      (parameters.type !== undefined && parameters.type !== 'object') ||
      (parameters.properties !== undefined && !isRecord(parameters.properties)) ||
      (parameters.required !== undefined &&
        (!Array.isArray(parameters.required) || parameters.required.some((k) => typeof k !== 'string')))
    )
      throw invalidRequest('Invalid Muse function definition.', 'tools')
    names.add(name)
    const schema = Object.keys(parameters).length ? parameters : { type: 'object', properties: {} }
    return escapeText(
      json({
        name,
        description,
        parameters: Object.hasOwn(schema, 'additionalProperties')
          ? schema
          : { ...schema, additionalProperties: false },
      })
    )
  })
  return {
    first: names.values().next().value,
    text: toolInstructions + '\n' + lines.join('\n') + '\n\n' + examples,
  }
}

function invocation(name: string, args: unknown) {
  if (typeof args === 'string') {
    try {
      args = JSON.parse(args)
    } catch {
      throw invalidRequest('Invalid tool arguments JSON.', 'messages')
    }
  }
  if (!isRecord(args)) throw invalidRequest('Tool arguments must be an object.', 'messages')
  const lines = ['<atem:function_calls>', '<atem:invoke name="' + name + '">']
  for (const [key, value] of Object.entries(args)) {
    const text = escapeText(typeof value === 'string' ? value : json(value))
    // ATEM has no quoting convention for literal delimiters inside a parameter.
    if (/<\/?atem:/i.test(text)) throw invalidRequest('Ambiguous ATEM markup in tool arguments.', 'messages')
    lines.push('<atem:parameter name="' + attribute(key) + '">' + text + '</atem:parameter>')
  }
  return [...lines, '</atem:invoke>', '</atem:function_calls>'].join('\n')
}

function content(value: unknown): string {
  if (value == null) return ''
  if (typeof value === 'string') return escapeText(value)
  if (Array.isArray(value))
    return escapeText(
      value
        .map((part) => {
          if (
            isRecord(part) &&
            (part.type === 'text' || part.type === 'input_text' || part.type === 'output_text') &&
            typeof part.text === 'string'
          )
            return part.text
          throw invalidRequest('Muse supports text parts only.', 'messages')
        })
        .join('')
    )
  throw invalidRequest('Muse expects text messages.', 'messages')
}

function localDate() {
  const now = new Date()
  return [now.getFullYear(), now.getMonth() + 1, now.getDate()]
    .map((n) => String(n).padStart(2, '0'))
    .join('-')
}

export function musePrompt(
  raw: unknown,
  caps: StrataCapabilities,
  tok: Pick<QwenTokenizer, 'control' | 'encode'>,
  date = localDate()
) {
  if (!isRecord(raw) || !Array.isArray(raw.messages)) throw invalidRequest('Expected messages.', 'messages')
  const common = parseCommonChatRequest(raw, caps)
  if (raw.functions != null || raw.function_call != null || (raw.tools != null && !Array.isArray(raw.tools)))
    throw invalidRequest('Expected an array of OpenAI tools.', 'tools')
  if (common.tools && !caps.tools) throw invalidRequest('Tools unavailable.', 'tools')
  if (raw.parallel_tool_calls != null && typeof raw.parallel_tool_calls !== 'boolean')
    throw invalidRequest('Expected a boolean.', 'parallel_tool_calls')
  const tools = common.tools && definitions(common.tools)
  if (common.responseFormat)
    throw invalidRequest('Muse does not support constrained output.', 'response_format')
  const strength = reasoningStrength(raw)

  const ids = [tok.control('<|begin_of_text|>')]
  function text(value: string) {
    for (const id of tok.encode(value)) ids.push(id)
  }
  function block(header: string, value: string, endTurn = true) {
    ids.push(tok.control('<|start|>'))
    text(header)
    ids.push(tok.control('<|message|>'))
    text(value)
    ids.push(tok.control(endTurn ? '<|eot|>' : '<|eom|>'))
  }
  const messages: unknown[] = raw.messages
  const first = messages[0]
  const system = isRecord(first) && (first.role === 'system' || first.role === 'developer')
  if (system && (first.tool_calls != null || first.function_call != null || first.tool_call_id != null))
    throw invalidRequest('Unexpected tool fields on instructions.', 'messages')
  const instructions = system
    ? content(first.content)
        .replaceAll('Reasoning effort', 'Reasoning strength')
        .replaceAll('Reasoning Effort', 'Reasoning Strength')
        .replaceAll('reasoning effort', 'reasoning strength')
        .replaceAll('REASONING EFFORT', 'REASONING STRENGTH')
    : ''
  const parts = [
    'You are an open source large language model trained by Meta Superintelligence Labs',
    'Knowledge cutoff: 2026-02-28.',
    'Current date: ' + date + '.',
  ]
  if (instructions) parts.push(instructions)
  if (tools) parts.push(tools.text)
  if (!instructions.toLowerCase().includes('reasoning strength:'))
    parts.push('Reasoning strength: ' + strength + '.')
  parts.push(recipients(tools?.first))
  block('system', parts.join('\n\n'))

  // OpenAI IDs do not appear in Muse messages. Restore call order before
  // dropping the IDs, including when parallel calls share a function name.
  const seen = new Set<string>()
  const pending = new Map<string, { name: string; result?: string }>()
  let remaining = 0
  for (const m of messages.slice(system ? 1 : 0)) {
    if (
      !isRecord(m) ||
      m.function_call != null ||
      (m.role !== 'tool' && m.tool_call_id != null) ||
      (m.tool_calls != null && (m.role !== 'assistant' || !Array.isArray(m.tool_calls)))
    )
      throw invalidRequest('Invalid Muse message.', 'messages')
    const body = content(m.content)
    if (m.role === 'tool') {
      const call = typeof m.tool_call_id === 'string' && pending.get(m.tool_call_id)
      if (!call || call.result !== undefined || m.content == null || (m.name != null && m.name !== call.name))
        throw invalidRequest('Expected one matching result per tool call.', 'messages')
      call.result = body
      if (--remaining === 0) {
        for (const { name, result } of pending.values())
          block('tool ' + name, '<tool_output name="' + name + '">\n' + result + '\n</tool_output>')
        pending.clear()
      }
      continue
    }
    if (remaining) throw invalidRequest('Missing tool results.', 'messages')
    if (m.role === 'user') {
      const stamp =
        m.render_timestamp && typeof m.timestamp === 'string' && m.timestamp
          ? '[' + escapeText(m.timestamp).replace(/[\r\n]/g, ' ') + '] '
          : ''
      block('user', stamp + body)
    } else if (m.role === 'system' || m.role === 'developer') block(m.role, body)
    else if (m.role === 'assistant') {
      const reasoning = m.reasoning_content || m.reasoning
      if (reasoning) {
        if (typeof reasoning !== 'string') throw invalidRequest('Expected text reasoning.', 'messages')
        block('assistant to=self', escapeText(reasoning), false)
      }
      // Past calls remain relevant even when the current request selects
      // tool_choice=none or offers a different set of functions.
      if (Array.isArray(m.tool_calls) && m.tool_calls.length) {
        if (!caps.tools) throw invalidRequest('Tool history unavailable.', 'messages')
        if (body) block('assistant to=commentary', body, false)
        for (const call of m.tool_calls) {
          if (
            !isRecord(call) ||
            call.type !== 'function' ||
            !isRecord(call.function) ||
            !functionName(call.function.name) ||
            typeof call.id !== 'string' ||
            !call.id.trim() ||
            seen.has(call.id)
          )
            throw invalidRequest('Expected a function call with a unique ID.', 'messages')
          const name = call.function.name
          seen.add(call.id)
          pending.set(call.id, { name })
          block(
            'assistant to=' + name,
            invocation(name, call.function.arguments),
            pending.size === m.tool_calls.length
          )
        }
        remaining = pending.size
        continue
      }
      const recipient = m.recipient || 'user'
      if (recipient !== 'user' && recipient !== 'self' && recipient !== 'commentary')
        throw invalidRequest('Unsupported Muse recipient.', 'messages')
      if (body || !reasoning) block('assistant to=' + recipient, body, recipient === 'user')
    } else throw invalidRequest('Unsupported Muse role.', 'messages')
  }
  const last = messages.at(-1)
  if (remaining || !isRecord(last) || (last.role !== 'user' && last.role !== 'tool'))
    throw invalidRequest('Expected a final user message or complete tool results.', 'messages')
  ids.push(tok.control('<|start|>'))
  text('assistant')
  const chat = { ...common, images: [], sampler: { temperature: 0, ...common.sampler } }
  return { chat, ids, thinking: false }
}
