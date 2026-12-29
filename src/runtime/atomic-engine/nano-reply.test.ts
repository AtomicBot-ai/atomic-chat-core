import { expect, it } from 'vitest'
import { NanoReplyParser } from './nano-reply.js'

const tools = { names: new Set(['lookup']), parallel: true }
function propose(parser: NanoReplyParser, name: string, args: string) {
  return [
    ...parser.control('[TOOL_CALLS]'),
    ...parser.add(name),
    ...parser.control('[ARGS]'),
    ...parser.add(args),
  ]
}

it('waits for a complete Nano group and assigns distinct IDs and stable SSE indexes', () => {
  const parser = new NanoReplyParser([], tools)
  expect(propose(parser, 'lookup', '{}')).toEqual([])
  expect(propose(parser, 'lookup', '{"q":"[ARGS]"}')).toEqual([])
  const deltas = parser.flush(true)
  const message = parser.message()
  expect(message.content).toBeNull()
  expect(message.tool_calls).toHaveLength(2)
  expect(new Set(message.tool_calls?.map((call) => call.id)).size).toBe(2)
  expect(deltas).toEqual([{ tool_calls: message.tool_calls?.map((call, index) => ({ index, ...call })) }])
})

it('never commits partial, disallowed, malformed or disabled Nano calls', () => {
  for (const [name, args, complete, parallel] of [
    ['lookup', '{}', false, true],
    ['other', '{}', true, true],
    ['lookup', '[]', true, true],
    ['lookup', '{"q":', true, true],
    ['lookup', '{}', true, false],
  ] as const) {
    const parser = new NanoReplyParser([], { ...tools, parallel })
    propose(parser, 'lookup', '{}')
    propose(parser, name, args)
    expect(parser.flush(complete)).toEqual([{ content: expect.any(String) }])
    expect(parser.message()).not.toHaveProperty('tool_calls')
    expect(parser.finish(complete ? 'eos' : 'length')).toBe(complete ? 'stop' : 'length')
  }
  const disabled = new NanoReplyParser([], { names: new Set(), parallel: true })
  propose(disabled, 'lookup', '{}')
  disabled.flush(true)
  expect(disabled.message()).toEqual({ role: 'assistant', content: '[TOOL_CALLS]lookup[ARGS]{}' })
})

it('keeps text and stop strings separate from native controls and reasoning', () => {
  const parser = new NanoReplyParser(['STOP'], tools)
  parser.control('[THINK]')
  parser.add('STOP</think>')
  propose(parser, 'lookup', '{}')
  parser.control('[/THINK]')
  const literal = '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
  expect(parser.add(literal + 'ST')).toEqual([{ content: literal }])
  parser.add('OP')
  expect(parser.stopped).toBe(true)
  expect(propose(parser, 'lookup', '{}')).toEqual([])
  parser.flush(false)
  expect(parser.message()).toEqual({
    role: 'assistant',
    content: literal,
    reasoning_content: 'STOP</think>[TOOL_CALLS]lookup[ARGS]{}',
  })
})
