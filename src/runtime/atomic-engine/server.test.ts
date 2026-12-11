import { it, expect } from 'vitest'
import { exposeAtomicEngine } from './server.js'
import { QwenTokenizer } from './tokenizer.js'
import { words, merges, types } from '../../../test/fixtures/atomic-engine/tokenizer.js'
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

it('gives a request that names no output the default budget, and a client cap the client asked for', async () => {
  const seen: number[] = []
  const endpoint = await exposeAtomicEngine(
    {
      generate: async (_ids, max, _sampler, _signal, token) => {
        seen.push(max)
        token(257)
        return { count: 1, reason: 'stop' }
      },
    },
    new QwenTokenizer(words, merges, types, new Set([257])),
    'test',
    16_384,
    { chat: true, reasoning: false, vision: false, tools: false, structured_output: false },
    []
  )
  try {
    const post = (body: object) =>
      fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
        method: 'POST',
        headers: { authorization: 'Bearer ' + endpoint.apiKey },
        body: JSON.stringify(body),
      })
    await post({ messages: [{ role: 'user', content: 'hi' }] })
    await post({ messages: [{ role: 'user', content: 'hi' }], max_tokens: 4096 })
    expect(seen[0]!).toBeGreaterThan(2048)
    expect(seen[1]).toBe(4096)
  } finally {
    await endpoint.close()
  }
})
