import { expect, it } from 'vitest'
import { museInvocation } from './muse-atem.js'

const parameters = {
  type: 'object',
  properties: {
    'a&b': { type: 'string' },
    'count': { type: 'integer' },
    'ratio': { type: 'number' },
    'enabled': { type: 'boolean' },
    'ids': { type: 'array' },
    'options': { type: ['object', 'null'] },
  },
  required: ['count'],
}
const tools = [{ type: 'function', function: { name: 'lookup', parameters } }]
const field = (name: string, value: string) =>
  '<atem:parameter name="' + name + '">' + value + '</atem:parameter>\n'
const call = (fields: string) =>
  '<atem:function_calls>\n<atem:invoke name="lookup">\n' + fields + '</atem:invoke>\n</atem:function_calls>'

it('preserves raw ATEM string bodies, decodes attributes once and converts typed arguments', () => {
  const raw = ' 042\nx < y &amp; z '
  const body = call(
    field('a&amp;b', raw) +
      field('count', '2') +
      field('ratio', '0.5') +
      field('enabled', 'false') +
      field('ids', '["a", "b"]') +
      field('options', '{"where": {"id": 3}}')
  )
  expect(JSON.parse(museInvocation(body, 'lookup', tools)!.arguments)).toEqual({
    'a&b': raw,
    'count': 2,
    'ratio': 0.5,
    'enabled': false,
    'ids': ['a', 'b'],
    'options': { where: { id: 3 } },
  })
  expect(
    JSON.parse(
      museInvocation(call(field('count', '1') + field('options', 'null')), 'lookup', tools)!.arguments
    )
  ).toEqual({ count: 1, options: null })
})

it('rejects ambiguous, invalid or incomplete ATEM rather than extracting a valid-looking substring', () => {
  const count = field('count', '1')
  for (const body of [
    call(''),
    call(count + count),
    call(field('count', '0.5')),
    call(count + field('ids', '{}')),
    call(count + field('enabled', 'yes')),
    call(count + field('constructor', 'bad')),
    call(count + field('a&amp;b', field('count', '2'))),
    call(count).slice(0, -1),
    'quote ' + call(count),
    call(count) + call(count),
    call(count) + ' tail',
  ])
    expect(museInvocation(body, 'lookup', tools)).toBeUndefined()
})
