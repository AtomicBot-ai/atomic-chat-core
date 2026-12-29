import { it, expect } from 'vitest'
import { exposeAtomicEngine } from './server.js'
import { QwenTokenizer } from './tokenizer.js'
import { words, merges, types } from '../../../test/fixtures/atomic-engine/tokenizer.js'

it.each(['Nano', 'Muse'])('%s validates repeat penalties and sampling filters before GEN', async (model) => {
  const nano = model === 'Nano'
  const controls = nano
    ? [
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
    : ['<|begin_of_text|>', '<|end_of_text|>', '<|eom|>', '<|eot|>', '<|start|>', '<|message|>']
  const tokenizer = new QwenTokenizer(
    [...words, ...controls],
    merges,
    [...types, ...controls.map(() => 3)],
    new Set([words.length + 1]),
    false,
    nano,
    !nano
  )
  const calls: unknown[] = []
  const endpoint = await exposeAtomicEngine(
    {
      generate: async (_ids, _max, sampler) => {
        calls.push(sampler)
        return { count: 0, reason: 'stop' }
      },
    },
    tokenizer,
    model,
    4096,
    { chat: true, reasoning: nano, vision: false, tools: false, structured_output: false },
    []
  )
  const send = (params: Record<string, unknown>) =>
    fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
      method: 'POST',
      headers: { authorization: 'Bearer ' + endpoint.apiKey },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hello' }], ...params }),
    })
  try {
    for (const [key, values] of Object.entries({
      repeat_penalty: [0, '0', -1, 1e-50, 1e40],
      repetition_penalty: [0, -0.5],
      top_p: [-0.1, 1.1],
      min_p: [-0.1, 1.1],
      top_k: [-1, 0.1, 2147483648],
    })) {
      for (const value of values) {
        const response = await send({ [key]: value })
        expect(response.status).toBe(400)
        expect(await response.json()).toMatchObject({ error: { param: key } })
      }
    }
    expect(calls).toHaveLength(0)
    const response = await send({
      temperature: 0.7,
      top_p: 0.3,
      top_k: 0,
      min_p: 0.05,
      repetition_penalty: 1,
      repeat_penalty: 0,
    })
    expect(response.status).toBe(200)
    await response.text()
    expect(calls).toEqual([{ temperature: 0.7, topP: 0.3, topK: 0, minP: 0.05 }])
  } finally {
    await endpoint.close()
  }
})

it('serves authenticated model metadata and a context overflow before generating', async () => {
  const endpoint = await exposeAtomicEngine(
    {
      generate: () => {
        throw new Error('unexpected generation')
      },
    },
    new QwenTokenizer(words, merges, types, new Set([257])),
    'test',
    8,
    { chat: true, reasoning: false, vision: false, tools: false, structured_output: false },
    []
  )
  const url = 'http://127.0.0.1:' + endpoint.port
  try {
    const headers = { authorization: 'Bearer ' + endpoint.apiKey }
    expect((await fetch(url + '/v1/models')).ok).toBe(false)
    expect(await (await fetch(url + '/v1/models', { headers })).json()).toMatchObject({
      data: [{ id: 'test', context_length: 8 }],
    })
    const res = await fetch(url + '/v1/chat/completions', {
      method: 'POST',
      headers,
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hello' }] }),
    })
    expect(res.status).toBe(400)
    expect(await res.json()).toMatchObject({ error: { code: 'context_length_exceeded' } })
  } finally {
    await endpoint.close()
  }
})

it('separates thinking and UTF-8 output across token frames and reports exact usage', async () => {
  const output = [...Buffer.from('обдумываю'), 259, ...Buffer.from('答案'), 257]
  const endpoint = await exposeAtomicEngine(
    {
      generate: async (_ids, _max, _sampler, _signal, token) => {
        for (const id of output) token(id)
        return { count: output.length, reason: 'stop' }
      },
    },
    new QwenTokenizer(words, merges, types, new Set([257])),
    'test',
    1024,
    { chat: true, reasoning: true, vision: false, tools: false, structured_output: false },
    []
  )
  try {
    const res = await fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
      method: 'POST',
      headers: { authorization: 'Bearer ' + endpoint.apiKey },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }] }),
    })
    expect(await res.json()).toMatchObject({
      choices: [{ finish_reason: 'stop', message: { content: '答案', reasoning_content: 'обдумываю' } }],
      usage: { completion_tokens: output.length },
    })
  } finally {
    await endpoint.close()
  }
})
