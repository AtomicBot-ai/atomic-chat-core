import { isRecord } from '../shared/index.js'

// The GGUF template escapes attribute names, but parameter bodies are raw
// strings or JSON, not XML. Decode an entity exactly once and only in a name.
function attribute(value: string) {
  const entities: Record<string, string> = { 'amp': '&', 'lt': '<', 'gt': '>', 'quot': '"', '#39': "'" }
  return value.replace(/&(amp|lt|gt|quot|#39);/g, (_, key: string) => entities[key]!)
}

function parameter(raw: string, schema: unknown) {
  const field = isRecord(schema) ? schema : {}
  const types = Array.isArray(field.type) ? field.type : [field.type ?? 'string']
  // A string "42" or "true" must not change type or lose surrounding spaces.
  let value: unknown = raw
  if (!types.includes('string')) {
    try {
      value = JSON.parse(raw)
    } catch {
      return undefined
    }
    const type = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value
    if (typeof value === 'number' && !Number.isFinite(value)) return undefined
    if (!types.includes(type) && !(types.includes('integer') && Number.isInteger(value))) return undefined
  }
  if (Array.isArray(field.enum) && !field.enum.includes(value)) return undefined
  return value
}

/** One complete ATEM invocation addressed to this specific declared function. */
export function museInvocation(body: string, recipient: string, tools: readonly unknown[]) {
  const open = /^\s*<atem:function_calls>\s*<atem:invoke name="([^"<>]+)">\s*/.exec(body)
  if (!open || attribute(open[1]!) !== recipient) return
  const tool = tools.find(
    (t) => isRecord(t) && t.type === 'function' && isRecord(t.function) && t.function.name === recipient
  )
  if (!isRecord(tool) || !isRecord(tool.function)) return
  const schema = isRecord(tool.function.parameters) ? tool.function.parameters : {}
  const properties = isRecord(schema.properties) ? schema.properties : {}
  const args: Record<string, unknown> = Object.create(null)
  const start = /<atem:parameter name="([^"<>]+)">/y
  const end = '</atem:parameter>'
  let offset = open[0].length
  while (body.startsWith('<atem:parameter', offset)) {
    start.lastIndex = offset
    const match = start.exec(body)
    if (!match) return
    const name = attribute(match[1]!)
    if (Object.hasOwn(args, name)) return
    // The Muse renderer sets additionalProperties to false when omitted.
    const field = Object.hasOwn(properties, name) ? properties[name] : schema.additionalProperties
    if (field === undefined || field === false) return
    const close = body.indexOf(end, start.lastIndex)
    if (close === -1) return
    const raw = body.slice(start.lastIndex, close)
    if (/<\/?atem:/i.test(raw)) return
    const value = parameter(raw, field)
    if (value === undefined) return
    args[name] = value
    offset = close + end.length
    while (offset < body.length && /\s/.test(body[offset]!)) offset++
  }
  if (!/^<\/atem:invoke>\s*<\/atem:function_calls>\s*$/.test(body.slice(offset))) return
  if (Array.isArray(schema.required) && schema.required.some((k) => !Object.hasOwn(args, k))) return
  try {
    return { name: recipient, arguments: JSON.stringify(args) }
  } catch {
    // Extremely deep generated JSON can parse but exceed the encoder's stack.
    return undefined
  }
}
