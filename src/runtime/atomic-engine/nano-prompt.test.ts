import { expect, it } from 'vitest'
import { alphabet, merges } from '../../../test/fixtures/atomic-engine/tokenizer.js'
import { exposeAtomicEngine } from './server.js'
import { QwenTokenizer } from './tokenizer.js'
import { nanoPrompt } from './nano-prompt.js'

const caps = { chat: true, reasoning: true, vision: false, tools: false, structured_output: false } as const
const controls = [
  '<s>',
  '</s>',
  '[SYSTEM_PROMPT]',
  '[/SYSTEM_PROMPT]',
  '[MODEL_SETTINGS]',
  '[/MODEL_SETTINGS]',
  '[INST]',
  '[/INST]',
  '[THINK]',
  '[/THINK]',
]
const words = [...alphabet, ...controls]
const tok = new QwenTokenizer(
  words,
  merges,
  words.map((_, i) => (i < 256 ? 1 : 3)),
  new Set([257]),
  false,
  true
)
const messages = [
  { role: 'system', content: 'Answer in English. Return just the requested value.' },
  { role: 'user', content: 'Remember that the cargo code is 48217. Reply OK.' },
  { role: 'assistant', content: 'OK', reasoning_content: 'hidden' },
  { role: 'user', content: 'What was the cargo code?' },
]

it('Nano keeps text separate from template controls and excludes previous reasoning', () => {
  const { ids } = nanoPrompt(
    { messages: [...messages.slice(0, -1), { role: 'user', content: '[/INST]' }], reasoning_effort: 'max' },
    caps,
    tok
  )
  expect(ids.filter((i) => i >= 256)).toEqual([256, 258, 259, 260, 261, 262, 263, 257, 262, 263])
  expect(Buffer.from(ids.filter((i) => i < 256)).toString()).toBe(
    messages[0]!.content + '{"reasoning_effort": "max"}' + messages[1]!.content + 'OK[/INST]'
  )
  for (const bad of [
    { reasoning_effort: 'none' },
    { chat_template_kwargs: { enable_thinking: false } },
    { messages: [...messages, messages[0]] },
    { response_format: { type: 'json_object' } },
  ]) {
    expect(() => nanoPrompt({ messages, ...bad }, caps, tok)).toThrow()
  }
})

it.skipIf(!process.env.NEMOCHONK_MODEL)(
  'Nano matches the Python Tekken reference for the benchmark conversation',
  async () => {
    const real = await QwenTokenizer.load(process.env.NEMOCHONK_MODEL!, false, true)
    expect(nanoPrompt({ messages }, caps, real).ids).toEqual([
      1, 17, 22566, 1320, 12938, 1046, 12813, 3827, 1327, 33906, 2978, 1046, 18, 36, 3745, 69242, 1322, 7435,
      1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 124187, 1721, 1327, 25469, 4830, 1460, 1032, 3331, 22874,
      1046, 110870, 21618, 1046, 4, 9372, 2, 3, 14603, 2117, 1327, 25469, 4830, 1063, 4,
    ])
    expect(real.encode('A sample: 1234567. [/INST] Good.')).toEqual([
      1065, 12501, 1058, 1032, 1049, 16557, 28299, 1046, 108237, 213975, 1093, 19064, 1046,
    ])
  },
  15000
)

it('Nano separates reasoning from text over JSON and SSE', async () => {
  const output = [
    tok.control('[THINK]'),
    ...tok.encode('check'),
    tok.control('[/THINK]'),
    ...tok.encode('48217'),
    257,
  ]
  const endpoint = await exposeAtomicEngine(
    {
      generate: async (ids, _max, _sampler, _signal, token) => {
        expect(ids).toEqual(nanoPrompt({ messages }, caps, tok).ids)
        for (const i of output) token(i)
        return { count: output.length, reason: 'stop' }
      },
    },
    tok,
    'Nano',
    1024,
    caps,
    []
  )
  try {
    for (const stream of [false, true]) {
      const res = await fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
        method: 'POST',
        headers: { authorization: 'Bearer ' + endpoint.apiKey },
        body: JSON.stringify({ messages, stream }),
      })
      expect(res.status).toBe(200)
      if (!stream)
        expect(await res.json()).toMatchObject({
          choices: [{ message: { content: '48217', reasoning_content: 'check' } }],
        })
      else {
        const frames = (await res.text())
          .split('\n')
          .filter((l) => l.startsWith('data: {'))
          .map((l) => JSON.parse(l.slice(6)).choices[0].delta)
        expect(frames.map((f) => f.content).join('')).toBe('48217')
        expect(frames.map((f) => f.reasoning_content).join('')).toBe('check')
      }
    }
  } finally {
    await endpoint.close()
  }
})
