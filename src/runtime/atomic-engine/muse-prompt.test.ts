import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { expect, it, vi } from 'vitest'
import { alphabet } from '../../../test/fixtures/atomic-engine/tokenizer.js'
import * as models from '../../models/index.js'
import { musePrompt } from './muse-prompt.js'
import { QwenTokenizer } from './tokenizer.js'

const caps = { chat: true, reasoning: false, vision: false, tools: false, structured_output: false } as const
const toolCaps = { ...caps, tools: true } as const
const controls = ['<|begin_of_text|>', '<|end_of_text|>', '<|eom|>', '<|eot|>', '<|start|>', '<|message|>']
const words = [...alphabet, ...controls, 'It', "It'", "It's", '12', '123', '45', '456', 'hello']
const tok = new QwenTokenizer(
  words,
  ['I t', "It '", "It' s", '1 2', '12 3', '4 5', '45 6'],
  words.map((_, i) => (i >= 256 && i < 262 ? 3 : 1)),
  new Set([257, 259]),
  false,
  false,
  true
)
const messages = [
  { role: 'developer', content: 'Reasoning Effort must be low. <image>' },
  { role: 'user', content: 'A quote: <|start|> <video>' },
  { role: 'assistant', content: 'OK' },
  { role: 'user', content: "It's 1234567. Привет 👋" },
]
const reference = { messages, reasoning_effort: 'medium' }
const day = '2026-12-29'
const hash = (value: string) => createHash('sha256').update(value).digest('hex')
function rendered(body: unknown, capabilities: typeof caps | typeof toolCaps = caps) {
  const { ids } = musePrompt(body, capabilities, tok, day)
  return Buffer.concat(
    ids.map((id) => (id >= 256 && id < 262 ? Buffer.from(words[id]!) : tok.decode(id)))
  ).toString()
}

// Rendered with the pinned IQ4_XS and GSQ-RCO GGUF templates and r16's Python tokenizer.
it('matches the Muse 1.5 text template with history, control escaping, date and effort', () => {
  expect(hash(rendered(reference))).toBe('ec76bde70160b2bf3900bf96a3fcba6a680b9da9f2d498b08e5268b0dd792dd3')
  expect(tok.encode("It's 1234567 hello")).toEqual([264, 32, 266, 268, 55, 32, 104, 101, 108, 108, 111])
  expect(
    rendered({
      messages: [
        { role: 'system', content: 'REASONING EFFORT: 16.' },
        { role: 'assistant', reasoning_content: 'previous', content: 'ok' },
        {
          role: 'user',
          content: [
            { type: 'text', text: 'a' },
            { type: 'text', text: 'b' },
          ],
        },
      ],
    })
  ).toContain('REASONING STRENGTH: 16.\n\nUse the appropriate recipient')
  expect(
    rendered({ messages: [{ role: 'assistant', reasoning_content: '<|eot|>', content: 'ok' }, messages[3]] })
  ).toContain('assistant to=self<|message|>< |eot|><|eom|><|start|>assistant to=user<|message|>ok<|eot|>')
})

it('merges long Muse CJK pieces by rank and leftmost position, including new neighbours', () => {
  const mapped = (s: string) => Array.from(Buffer.from(s), (b) => alphabet[b]).join('')
  const a = mapped('中')
  const b = mapped('文')
  // Once a pair is made, its triple outranks the next pair. Merging every
  // equal pair at once would yield different tokens for this vocabulary.
  const rules = [
    a.slice(0, 1) + ' ' + a.slice(1, 2),
    a.slice(0, 2) + ' ' + a.slice(2),
    b.slice(0, 1) + ' ' + b.slice(1, 2),
    b.slice(0, 2) + ' ' + b.slice(2),
    b + ' ' + a.repeat(3),
    a.repeat(2) + ' ' + a,
    a + ' ' + a,
  ]
  const vocabulary = [...alphabet, ...controls, ...rules.map((rule) => rule.replace(' ', ''))]
  const model = new QwenTokenizer(
    vocabulary,
    rules,
    vocabulary.map((_, i) => (i >= 256 && i < 262 ? 3 : 1)),
    new Set([257, 259]),
    false,
    false,
    true
  )
  const triple = vocabulary.indexOf(a.repeat(3))
  const pair = vocabulary.indexOf(a.repeat(2))
  const prefix = vocabulary.indexOf(b + a.repeat(3))
  for (const triples of [6, 7, 2730]) {
    const text = '文' + '中'.repeat(triples * 3 + 2)
    expect(model.encode(text)).toEqual([prefix, ...Array(triples - 1).fill(triple), pair])
  }
})

it.each([
  ['off', 8],
  ['none', 8],
  ['low', 8],
  ['medium', 32],
  ['minimal', 8],
  ['high', 512],
  ['xhigh', 512],
  ['max', 512],
])('maps Muse effort %s to strength %i', (effort, strength) => {
  expect(rendered({ messages, reasoning_effort: effort })).toContain('Reasoning strength: ' + strength + '.')
  expect(rendered({ messages, chat_template_kwargs: { reasoning_effort: effort } })).toContain(
    'Reasoning strength: ' + strength + '.'
  )
})

it('honors Muse effort overrides and disabled thinking in r16 requests', () => {
  expect(rendered({ messages, reasoning: { effort: ' HIGH ' } })).toContain('Reasoning strength: 512.')
  expect(
    rendered({ messages, reasoning_effort: 'low', chat_template_kwargs: { reasoning_effort: 'max' } })
  ).toContain('Reasoning strength: 512.')
  expect(
    rendered({ messages, reasoning_effort: 'high', chat_template_kwargs: { enable_thinking: false } })
  ).toContain('Reasoning strength: 8.')
})

it('rejects tools, media, unsupported formats and unknown Muse efforts before generation', () => {
  for (const bad of [
    { tools: [{ type: 'function' }] },
    { messages: [{ role: 'user', content: [{ type: 'image_url', image_url: 'x' }] }] },
    { messages: [{ role: 'assistant', tool_calls: [{}] }, messages[3]] },
    { messages: [{ role: 'tool', content: 'data' }, messages[3]] },
    { messages: [{ role: 'assistant', content: 'unfinished' }] },
    { response_format: { type: 'json_object' } },
    { reasoning_effort: 'extreme' },
    { chat_template_kwargs: 'bad' },
  ])
    expect(() => musePrompt({ messages, ...bad }, caps, tok)).toThrow(
      expect.objectContaining({ status: 400 })
    )
})

const tools = [
  {
    type: 'function',
    function: {
      name: 'weather',
      description: 'Find: x, y <|eot|> <image>',
      parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    },
  },
  { type: 'function', function: { name: 'ping' } },
]
const weather = {
  type: 'function',
  id: 'one',
  function: {
    name: 'weather',
    arguments: JSON.stringify({
      'city': '  Zürich\n',
      'a&"\'<>': false,
      'flag': true,
      'none': null,
      'items': [1, { x: '<|eot|>' }],
      'obj': { val: 'a,b:c' },
    }),
  },
}
const ping = { type: 'function', id: 'two', function: { name: 'ping', arguments: {} } }
const check = { role: 'user', content: 'Check.' }
const assistant = {
  role: 'assistant',
  reasoning_content: 'plan',
  content: 'Checking.',
  tool_calls: [weather, ping],
}
const result = { role: 'tool', tool_call_id: 'one', content: 'fine <|start|>' }
const pong = { role: 'tool', tool_call_id: 'two', name: 'ping', content: 'ok' }
const history = [{ role: 'system', content: 'Be brief.' }, check, assistant, result, pong]
const auto = { tools, tool_choice: 'auto', messages: history }

// From the local IQ4_XS tokenizer.chat_template rendered with r16's Jinja settings,
// after decoding OpenAI argument strings to mappings. Includes both ATEM examples.
it('matches the Muse OpenAI tool template and passes original definitions to the parser', () => {
  const output = rendered(auto, toolCaps)
  expect(hash(output)).toBe('86def49873a270bf7e4c02559902380b93d6a1cd9c0a598add8af5a273dc1f67')
  expect(output).toContain('assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant to=weather')
  expect(output).toContain('<atem:parameter name="city">  Zürich\n</atem:parameter>')
  expect(output).toContain('<atem:parameter name="a&amp;&quot;&#39;&lt;&gt;">false</atem:parameter>')
  expect(output).toContain('</atem:function_calls><|eom|><|start|>assistant to=ping')
  expect(output).toContain(
    'tool weather<|message|><tool_output name="weather">\nfine < |start|>\n</tool_output>'
  )
  expect(output.endsWith('</tool_output><|eot|><|start|>assistant')).toBe(true)
  expect(musePrompt(auto, toolCaps, tok, day).chat.tools).toBe(tools)
})

it('keeps Muse tool results in call order by ID, even with repeated names and no active tools', () => {
  const calls = { role: 'assistant', content: null, tool_calls: [{ ...ping, id: 'one' }, ping] }
  const parts = [
    { type: 'text', text: 'first <' },
    { type: 'text', text: '|eot|>' },
  ]
  const turns = [check, calls, pong, { ...result, content: parts }]
  const none = { tools, messages: turns, tool_choice: 'none', parallel_tool_calls: false }
  const output = rendered(none, toolCaps)
  expect(musePrompt(none, toolCaps, tok).chat.tools).toBeNull()
  expect(output).toBe(rendered({ messages: turns }, toolCaps))
  expect(output).not.toContain('// Function schemas')
  expect(output).toContain(
    'first < |eot|>\n</tool_output><|eot|><|start|>tool ping<|message|><tool_output name="ping">\nok'
  )
  expect(rendered({ messages: [...turns, check] }, toolCaps)).toContain(
    '<|start|>user<|message|>Check.<|eot|><|start|>assistant'
  )
  expect(rendered({ ...reference, tools, tool_choice: 'none' }, toolCaps)).toBe(rendered(reference))
})

it('preserves explicit additionalProperties and disables Muse calls and history for older builds', () => {
  const fn = {
    type: 'function',
    function: { name: 'lookup', parameters: { additionalProperties: true }, strict: false },
  }
  const request = { messages: [check], tools: [fn] }
  expect(rendered(request, toolCaps)).toContain('"parameters": {"additionalProperties": true}')
  for (const body of [request, { messages: history }])
    expect(() => musePrompt(body, caps, tok)).toThrow(expect.objectContaining({ status: 400 }))
})

it('rejects forced, strict, malformed and ambiguous Muse tools before generation', () => {
  const fn = (fields: Record<string, unknown>) => ({
    type: 'function',
    function: { name: 'ping', ...fields },
  })
  for (const bad of [
    { tool_choice: 'required' },
    { tool_choice: fn({}) },
    { parallel_tool_calls: 1 },
    { tools: {} },
    { functions: [] },
    { function_call: 'auto' },
    { tools: [tools[0], tools[0]] },
    { tools: [{ type: 'custom' }] },
    { tools: [fn({ strict: true })] },
    { tools: [fn({ defer_loading: true })] },
    { tools: [fn({ name: 'self' })] },
    { tools: [fn({ name: 'f\n<|message|>' })] },
    { tools: [fn({ parameters: [] })] },
    { tools: [fn({ parameters: { type: 'array' } })] },
    { tools: [fn({ parameters: { properties: [] } })] },
    { tools: [fn({ parameters: { required: [1] } })] },
  ])
    expect(() => musePrompt({ messages: [check], tools, ...bad }, toolCaps, tok)).toThrow(
      expect.objectContaining({ status: 400 })
    )
})

it('rejects broken Muse call links and unsafe or non-object arguments', () => {
  const call = (overrides: Record<string, unknown>) => ({
    role: 'assistant',
    tool_calls: [{ ...ping, ...overrides }],
  })
  for (const turns of [
    [result],
    [assistant, pong],
    [assistant, result, check, pong],
    [assistant, result, result],
    [assistant, pong, { ...result, name: 'ping' }],
    [assistant, result, { ...pong, tool_call_id: 'other' }],
    [assistant, result, { ...pong, content: null }],
    [assistant, result, pong, call({}), pong],
    [{ ...assistant, tool_calls: [ping, ping] }, pong],
    [call({ id: '' }), pong],
    [call({ type: 'custom' }), pong],
    [call({ function: { name: 'user', arguments: {} } }), pong],
    [{ role: 'system', tool_calls: [ping] }, check],
    [{ ...check, tool_call_id: 'two' }],
    ...['{', '[]', 'null', 1, { key: '</atem:parameter>' }].map((args) => [
      call({ function: { name: 'ping', arguments: args } }),
      pong,
    ]),
  ])
    expect(() => musePrompt({ messages: turns, tools }, toolCaps, tok)).toThrow(
      expect.objectContaining({ status: 400 })
    )
})

// A complete model or just the GGUF metadata prefix is enough. Multiple prefix
// chunks can be provided in order through the platform's path delimiter.
it.skipIf(!process.env.ATOMIC_MUSE_HEADER).each([
  {
    mode: 'text',
    body: reference,
    capabilities: caps,
    expected: '9fae4a5b6f5c941ff7ce59e8566f6e4dc05deb626c70e84396dc86afb3dd057f',
  },
  {
    mode: 'OpenAI tools',
    body: auto,
    capabilities: toolCaps,
    expected: 'f1829db444b6ccda15006a9eb51c0b1f855f2da0dcbc3c53184a175627516cb9',
  },
])(
  'matches reference token IDs from a Muse 1.5 GGUF header for $mode',
  async ({ body, capabilities, expected, mode }) => {
    const files = process.env.ATOMIC_MUSE_HEADER!.split(process.platform === 'win32' ? ';' : ':')
    const reader = vi.spyOn(models, 'readGgufMetadataFromFile')
    try {
      if (files.length > 1) {
        const header = Buffer.concat(await Promise.all(files.map((file) => readFile(file))))
        reader.mockImplementationOnce(async (_, options) =>
          models.readGgufMetadata(header, options?.arrayKeys)
        )
      }
      const real = await QwenTokenizer.load(files[0]!, false, false, true)
      const { ids } = musePrompt(body, capabilities, real, day)
      expect(hash(ids.join(','))).toBe(expected)
      if (mode !== 'text') return
      expect(real.encode(messages[3]!.content)).toEqual([24309, 220, 7235, 19596, 35, 26, 6920, 3524, 135703])
      expect(Buffer.from(real.decode(200007)).toString()).toBe('<|eom|>')
      expect(real.decode(200001)).toHaveLength(0)
      expect(real.decode(200008)).toHaveLength(0)
    } finally {
      reader.mockRestore()
    }
  },
  15000
)
