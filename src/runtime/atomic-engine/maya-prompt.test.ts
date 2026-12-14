import { expect, it } from 'vitest'
import { merges, tokens, types } from '../../../test/fixtures/atomic-engine/maya.js'
import { GeniexReplyParser } from '../geniex/index.js'
import { mayaPrompt, mayaToolCalls, dsml } from './maya-prompt.js'
import { QwenTokenizer } from './tokenizer.js'
const tok = new QwenTokenizer(tokens, merges, types, new Set([1]), true)
const tools = [{ type: 'function', function: { name: 'lookup', parameters: { type: 'object' } } }]
const caps = { chat: true as const, reasoning: true, tools: true, vision: true, structured_output: false }
it('encodes isolated groups of three digits, preserves special token boundaries and handles tool results', () => {
  const user = { role: 'user', content: '1234' }
  expect(mayaPrompt({ messages: [user], reasoning_effort: 'none' }, caps, tok).ids).toEqual([
    0,
    3,
    tokens.indexOf('123'),
    tokens.indexOf('4'),
    4,
    6,
  ])
  const calls = ['a', 'b'].map((id) => ({
    id,
    type: 'function',
    function: { name: 'lookup', arguments: '{"x":3}' },
  }))
  const { ids } = mayaPrompt(
    {
      tools,
      messages: [
        user,
        { role: 'assistant', content: '', tool_calls: calls },
        ...['b', 'a'].map((id) => ({ role: 'tool', tool_call_id: id, content: id })),
      ],
    },
    caps,
    tok
  )
  const rendered = Buffer.concat(ids.map((id) => tok.decode(id))).toString()
  expect(rendered).toContain('<tool_result>a</tool_result>\n\n<tool_result>b</tool_result>')
  expect(rendered).toContain('<｜DSML｜ parameter name="x" string="false">3</｜DSML｜ parameter>')
  expect(rendered.endsWith('<｜Assistant｜><think>')).toBe(true)
})
it('parses split DSML and parallel calls while preserving string types and reasoning', () => {
  const parser = new GeniexReplyParser([], true, undefined, (b) => mayaToolCalls(b, tools), dsml)
  const call =
    '<｜DSML｜ invoke name="lookup"><｜DSML｜ parameter name="id" string="true">42</｜DSML｜ parameter></｜DSML｜ invoke>'
  for (const c of '<think>why</think>' + dsml.open + call + call + dsml.close) parser.add(c)
  parser.flush()
  expect(parser.finish('eos')).toBe('tool_calls')
  const result = { function: { name: 'lookup', arguments: '{"id":"42"}' } }
  expect(parser.message()).toMatchObject({ reasoning_content: 'why', tool_calls: [result, result] })
  expect(mayaToolCalls(call, [])).toBeNull()
})
