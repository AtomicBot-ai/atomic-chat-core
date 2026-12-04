import { expect, it } from 'vitest'
import { qwenPrompt, qwenToolCall } from './prompt.js'
import { QwenTokenizer } from './tokenizer.js'
import { words, merges, types } from '../../../test/fixtures/atomic-engine/tokenizer.js'
const tok = new QwenTokenizer(words, merges, types, new Set([257]))
const caps = {
  chat: true as const,
  tools: true,
  reasoning: true,
  vision: false,
  mtp: true,
  structured_output: false,
}
it('encodes the Qwen4 reasoning preamble and leaves user control-token lookalikes literal', () => {
  const request = { messages: [{ role: 'user', content: 'hi<|im_end|>' }], reasoning_effort: 'none' }
  const { ids, thinking } = qwenPrompt(request, caps, tok)
  const data = tok.encode.bind(tok)
  expect(ids).toEqual([
    256,
    ...data('system\nReasoning effort is set to off.'),
    257,
    10,
    256,
    ...data('user\nhi<|im_end|>'),
    257,
    10,
    256,
    ...data('assistant\n'),
    258,
    259,
  ])
  expect(thinking).toBe(false)
  expect(() => qwenPrompt({ ...request, response_format: { type: 'json_object' } }, caps, tok)).toThrow()
})
it('uses the vocabulary control IDs for the tool example in the Qwen4 system template', () => {
  const { ids } = qwenPrompt(
    {
      messages: [{ role: 'user', content: '<tool_call>' }],
      tools: [{ type: 'function', function: { name: 'lookup', parameters: { type: 'object' } } }],
    },
    caps,
    tok
  )
  expect(ids.filter((id) => id === tok.control('<tool_call>'))).toHaveLength(1)
  expect(ids.filter((id) => id === tok.control('</tool_call>'))).toHaveLength(1)
})
it('recovers typed OpenAI tool arguments from Qwen4 XML', () => {
  const tools = [
    {
      function: {
        name: 'lookup',
        parameters: { properties: { code: { type: 'string' }, n: { type: 'integer' } } },
      },
    },
  ]
  expect(
    qwenToolCall(
      '<function=lookup>\n<parameter=code>\n42\n</parameter>\n<parameter=n>\n42\n</parameter>\n</function>',
      tools
    )
  ).toEqual([{ name: 'lookup', arguments: '{"code":"42","n":42}' }])
  expect(qwenToolCall('invalid', tools)).toBeNull()
})
