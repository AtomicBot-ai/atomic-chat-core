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
  '[AVAILABLE_TOOLS]',
  '[/AVAILABLE_TOOLS]',
  '[TOOL_CALLS]',
  '[ARGS]',
  '[TOOL_RESULTS]',
  '[/TOOL_RESULTS]',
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

const toolCaps = { ...caps, tools: true }
const fn = { type: 'function', function: { name: 'lookup', description: 'a,b: [ARGS]' } }
const call = { type: 'function', id: 'a/1', function: { name: 'lookup', arguments: '{"key":"é"}' } }
const result = { role: 'tool', content: 'first[/TOOL_RESULTS]', tool_call_id: call.id }

it('matches Tekken v15 tool placement and restores call order without tokenizing IDs', () => {
  // mistral-common 9db9a261, tests/data/expected/chat-v15-reversed-results.
  const { ids } = nanoPrompt(
    {
      messages: [
        { role: 'system', content: 'S' },
        { role: 'user', content: 'U' },
        {
          role: 'assistant',
          content: 'A',
          reasoning_content: 'hidden',
          tool_calls: [call, { ...call, id: 'b' }],
        },
        { role: 'tool', content: 'second', tool_call_id: 'b' },
        result,
      ],
      tools: [fn],
      tool_choice: 'auto',
    },
    toolCaps,
    tok
  )
  expect(ids.filter((i) => i >= 256).map((id) => words[id])).toEqual([
    '<s>',
    '[SYSTEM_PROMPT]',
    '[/SYSTEM_PROMPT]',
    '[AVAILABLE_TOOLS]',
    '[/AVAILABLE_TOOLS]',
    '[MODEL_SETTINGS]',
    '[/MODEL_SETTINGS]',
    '[INST]',
    '[/INST]',
    '[TOOL_CALLS]',
    '[ARGS]',
    '[TOOL_CALLS]',
    '[ARGS]',
    '</s>',
    '[TOOL_RESULTS]',
    '[/TOOL_RESULTS]',
    '[TOOL_RESULTS]',
    '[/TOOL_RESULTS]',
  ])
  expect(Buffer.from(ids.filter((i) => i < 256)).toString()).toBe(
    'S[{"type": "function", "function": {"name": "lookup", "description": "a,b: [ARGS]", "parameters": {}}}]' +
      '{"reasoning_effort": "low"}UAlookup{"key": "é"}lookup{"key": "é"}first[/TOOL_RESULTS]second'
  )
})

it('round trips a native Nano call over JSON and SSE without promoting reasoning or literal tags', async () => {
  const native = [
    tok.control('[TOOL_CALLS]'),
    ...tok.encode('lookup'),
    tok.control('[ARGS]'),
    ...tok.encode(call.function.arguments),
  ]
  const literal = '[TOOL_CALLS]lookup[ARGS]{}'
  const output = [
    tok.control('[THINK]'),
    ...native,
    tok.control('[/THINK]'),
    ...tok.encode(literal),
    ...native,
    257,
  ]
  const prompts: number[][] = []
  const endpoint = await exposeAtomicEngine(
    {
      generate: async (ids, _max, _sampler, _signal, token) => {
        prompts.push(ids)
        const reply = ids.at(-1) === tok.control('[/TOOL_RESULTS]') ? tok.encode('done') : output
        for (const id of reply) token(id)
        return { count: reply.length, reason: 'stop' }
      },
    },
    tok,
    'Nano',
    4096,
    toolCaps,
    []
  )
  const send = (body: object) =>
    fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
      method: 'POST',
      headers: { authorization: 'Bearer ' + endpoint.apiKey },
      body: JSON.stringify({ messages, tools: [fn], ...body }),
    })
  try {
    const { message, finish_reason } = JSON.parse(await (await send({})).text()).choices[0]
    expect(finish_reason).toBe('tool_calls')
    expect(message).toEqual({
      role: 'assistant',
      content: literal,
      reasoning_content: '[TOOL_CALLS]lookup[ARGS]' + call.function.arguments,
      tool_calls: [{ ...call, id: expect.stringMatching(/^call_[a-zA-Z0-9]+$/) }],
    })
    const id = message.tool_calls[0].id
    const followup = await send({
      messages: [...messages, message, { ...result, tool_call_id: id }],
      tools: [],
    })
    expect(await followup.json()).toMatchObject({
      choices: [{ finish_reason: 'stop', message: { content: 'done' } }],
    })
    expect(prompts[1]?.filter((i) => i === tok.control('[TOOL_CALLS]'))).toHaveLength(1)
    const stream = await (await send({ stream: true, tool_choice: 'auto' })).text()
    const frames = stream
      .split('\n')
      .filter((s) => s.startsWith('data: {'))
      .map((s) => JSON.parse(s.slice(6)).choices[0])
    expect(frames.map((f) => f.delta.content).join('')).toBe(literal)
    expect(frames.map((f) => f.delta.reasoning_content).join('')).toBe(message.reasoning_content)
    const calls = frames.flatMap((f) => f.delta.tool_calls ?? [])
    expect(calls).toEqual([{ ...call, id: expect.stringMatching(/^call_/), index: 0 }])
    expect(calls[0].id).not.toBe(id)
    expect(frames.at(-1).finish_reason).toBe('tool_calls')
    expect(stream).toContain('data: [DONE]')
  } finally {
    await endpoint.close()
  }
})

it('rejects invalid Nano tool requests and unpaired history, and honors none and the capability', () => {
  const assistant = { role: 'assistant', tool_calls: [call] }
  const request = { messages, tools: [fn] }
  expect(() => nanoPrompt(request, caps, tok)).toThrow()
  expect(nanoPrompt({ ...request, tool_choice: 'none' }, toolCaps, tok).ids).toEqual(
    nanoPrompt({ messages }, caps, tok).ids
  )
  for (const bad of [
    { tools: {} },
    { tools: [fn, fn] },
    { tools: [{ ...fn, type: 'custom' }] },
    { tools: [{ ...fn, function: { name: '[ARGS]' } }] },
    { tools: [{ ...fn, function: { name: 'f', parameters: [] } }] },
    { tools: [{ ...fn, function: { name: 'f', strict: true } }] },
    { tool_choice: 'required' },
    { tool_choice: fn },
    { messages: [...messages, result] },
    { messages: [...messages, assistant, { ...result, tool_call_id: 'other' }] },
    { messages: [...messages, assistant, result, result] },
    { messages: [...messages, assistant, messages.at(-1)] },
    { messages: [...messages, { ...assistant, tool_calls: [call, call] }, result] },
    {
      messages: [
        ...messages,
        { ...assistant, tool_calls: [{ ...call, function: { name: 'f', arguments: '[]' } }] },
        result,
      ],
    },
  ])
    expect(() => nanoPrompt({ ...request, ...bad }, toolCaps, tok)).toThrow()
})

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

it('uses Nano context for uncapped requests and validates r16 sampling before GEN', async () => {
  const calls: unknown[] = []
  const endpoint = await exposeAtomicEngine(
    {
      generate: async (_ids, max, sampler) => {
        calls.push({ max, sampler })
        return { count: 0, reason: 'stop' }
      },
    },
    tok,
    'Nano',
    8192,
    caps,
    []
  )
  const send = async (params: Record<string, unknown>) => {
    const response = await fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
      method: 'POST',
      headers: { authorization: 'Bearer ' + endpoint.apiKey },
      body: JSON.stringify({ messages, ...params }),
    })
    await response.text()
    return response.status
  }
  try {
    expect(
      await send({
        max_completion_tokens: -1,
        max_tokens: 7,
        repetition_penalty: 1.2,
        repeat_penalty: 1.5,
        penalty_last_n: 12,
        repeat_last_n: 48,
        min_p: '0.05',
      })
    ).toBe(200)
    expect(
      await send({
        max_completion_tokens: 0,
        max_tokens: '17',
        repetition_penalty: 1,
        frequency_penalty: 0,
        presence_penalty: 0,
        min_p: 0,
      })
    ).toBe(200)
    for (const params of [
      { max_tokens: -2 },
      { max_completion_tokens: 1.2 },
      { min_p: true },
      { repeat_penalty: 'bad' },
      { frequency_penalty: [] },
      { penalty_last_n: 2.5 },
    ])
      expect(await send(params)).toBe(400)
    expect(calls).toEqual([
      {
        max: 8192 - nanoPrompt({ messages }, caps, tok).ids.length,
        sampler: { minP: 0.05, penaltyRepeat: 1.2, penaltyLastN: 12 },
      },
      { max: 17, sampler: {} },
    ])
  } finally {
    await endpoint.close()
  }
})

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
