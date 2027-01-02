import { it, expect, vi } from 'vitest'
import { countPromptTokens } from '../../server/compaction/index.js'
import * as images from './maya-image.js'
import { DeepSeekAuto } from './deepseek-auto.js'
import type { AtomicProcess } from './process.js'
import { tokens, merges as dsMerges, types as dsTypes } from '../../../test/fixtures/atomic-engine/maya.js'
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

it('uses the remaining Qwen4 window in Auto and honors explicit output limits', async () => {
  const context = 131072
  const generate = vi.fn<AtomicProcess['generate']>(async () => ({ count: 0, reason: 'stop' }))
  const endpoint = await exposeAtomicEngine(
    { generate },
    new QwenTokenizer(words, merges, types, new Set([257])),
    'test',
    context,
    { chat: true, reasoning: true, vision: false, tools: false, structured_output: false },
    []
  )
  try {
    for (const [options, limit] of [
      [{}, undefined],
      [{ stream: true }, undefined],
      [{ max_tokens: 512 }, 512],
      [{ max_completion_tokens: 8192, max_tokens: 512 }, 8192],
      [{ max_completion_tokens: context }, undefined],
    ] as const) {
      generate.mockClear()
      const response = await fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
        method: 'POST',
        headers: { authorization: 'Bearer ' + endpoint.apiKey },
        body: JSON.stringify({ messages: [{ role: 'user', content: 'hello' }], ...options }),
      })
      const text = await response.text()
      expect(response.status, text).toBe(200)
      expect(generate).toHaveBeenCalledOnce()
      const [ids, max] = generate.mock.calls[0]!
      expect(ids.length).toBeGreaterThan(0)
      expect(max).toBe(limit ?? context - ids.length)
    }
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

// Keep the byte vocabulary small but use the actual 1214 control IDs.
class DeepSeekTokenizer extends QwenTokenizer {
  override control(text: string) {
    const ids: Record<string, number> = {
      '<｜Assistant｜>': 128804,
      '<think>': 128821,
      '</think>': 128822,
      '<｜deepseek_image｜>': 129264,
    }
    return ids[text] ?? super.control(text)
  }
}
const ds = new DeepSeekTokenizer(tokens, dsMerges, dsTypes, new Set([1]), true)
const tools = [{ type: 'function', function: { name: 'lookup', parameters: { type: 'object' } } }]
const defaults = { atomic_r2_defaults: true, temperature: 0.7, top_k: 20, top_p: 0.8, repeat_penalty: 1.12 }

async function deepSeekGateway(maya = false) {
  const native = (hostPid: number) => {
    const status = async () => ({ state: 'ready' as const, hostPid })
    return {
      start: status,
      status,
      contextLength: 8192,
      stop: async () => true,
      generate: vi.fn<AtomicProcess['generate']>(async () => ({ count: 0, reason: 'stop' })),
    }
  }
  const r2 = native(15)
  const worker = { exe: 'maya', cwd: '.', env: {}, vision: true, dspark: false }
  const auto = new DeepSeekAuto(
    r2,
    maya ? { worker, capacity: 8192, prepare: async () => ({ native: r2, worker }) } : undefined
  )
  await auto.start(3000)
  const endpoint = await exposeAtomicEngine(
    auto,
    ds,
    'ds',
    4096,
    { chat: true, reasoning: true, tools: true, vision: maya, structured_output: false },
    [],
    undefined,
    auto
  )
  const url = 'http://127.0.0.1:' + endpoint.port + '/v1/'
  const headers = { authorization: 'Bearer ' + endpoint.apiKey }
  const send = (params: Record<string, unknown>) =>
    fetch(url + 'chat/completions', {
      method: 'POST',
      headers,
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }], ...params }),
    })
  const models = async () => (await fetch(url + 'models', { headers })).json()
  return { r2, send, models, endpoint, close: endpoint.close }
}

it('counts a DeepSeek prompt and bounds the R2 reply by READY without switching', async () => {
  const { endpoint, send, r2, close } = await deepSeekGateway()
  try {
    const request = {
      messages: [{ role: 'user', content: 'hi' }],
      chat_template_kwargs: { enable_thinking: false },
    }
    const measured = await countPromptTokens(
      {
        provider: 'atomic-engine',
        modelId: 'ds',
        apiKey: endpoint.apiKey,
        port: endpoint.port,
        policy: { deepseekRuntime: 'ds41-r2', routes: [{ method: 'POST', path: '/tokenize' }] },
      },
      request
    )
    expect(measured.exact).toBe(true)
    const result = await send({ ...request, ...defaults, max_tokens: 9000 })
    expect(result.status).toBe(200)
    await result.text()
    const [ids, max] = r2.generate.mock.calls[0]!
    expect(ids.length).toBe(measured.tokens)
    expect(max).toBe(8192 - ids.length - 8)
  } finally {
    await close()
  }
})

it('serves R2 automatic DSML with real reasoning controls, default sampling and eight spare positions', async () => {
  const { r2, send, models, close } = await deepSeekGateway()
  try {
    expect(await models()).toMatchObject({ data: [{ context_length: 8192 }] })
    const thought = 'quote </think> still thinking'
    const call = '<｜DSML｜ calls><｜DSML｜ invoke name="lookup"></｜DSML｜ invoke></｜DSML｜ calls>'
    r2.generate.mockImplementation(async (_ids, _max, _sampler, _signal, token) => {
      const output = [...ds.encode(thought), 128822, ...ds.encode(call), 1]
      output.forEach(token)
      return { count: output.length, reason: 'stop' }
    })
    const response = await send({ ...defaults, seed: 7, tools, tool_choice: 'auto' })
    expect(await response.json()).toMatchObject({
      choices: [
        {
          finish_reason: 'tool_calls',
          message: {
            content: null,
            reasoning_content: thought,
            tool_calls: [{ function: { name: 'lookup', arguments: '{}' } }],
          },
        },
      ],
    })
    const [ids, max, sampler] = r2.generate.mock.calls[0]!
    expect(ids.slice(-2)).toEqual([128804, 128821])
    expect(ids.length + max + 8).toBe(8192)
    expect(sampler).toEqual({ temperature: 0, seed: 7 })
  } finally {
    await close()
  }
})

it('keeps R2 after invalid requests including custom sampling', async () => {
  const { r2, send, models, close } = await deepSeekGateway()
  try {
    for (const bad of [
      { logprobs: 0 },
      { logit_bias: { 1: 5 } },
      { tool_choice: 'required', tools },
      { min_p: -1 },
      {
        messages: [
          { role: 'user', content: [{ type: 'image_url', image_url: 'data:image/png;base64,AQ==' }] },
        ],
      },
      { messages: [{ role: 'user', content: 'x'.repeat(16384) }] },
    ]) {
      const response = await send({ ...defaults, ...bad })
      expect(response.status).toBe(400)
      await response.text()
    }
    const explicit = await send({
      temperature: 0.5,
      top_p: 0.4,
      min_p: 0.1,
      frequency_penalty: 0.2,
      repeat_penalty: 1.3,
      repeat_last_n: 17,
    })
    expect(explicit.status).toBe(400)
    await explicit.text()
    expect(await models()).toMatchObject({ data: [{ context_length: 8192 }] })
    await (await send(defaults)).text()
    expect(r2.generate).toHaveBeenCalledOnce()
  } finally {
    await close()
  }
})

it('reports a partial R2 stream failure exactly once without replaying on Maya', async () => {
  const { r2, send, close } = await deepSeekGateway()
  try {
    r2.generate.mockImplementation(async (_ids, _max, _sampler, _signal, token) => {
      token(128821)
      ds.encode('why').forEach(token)
      token(128822)
      ds.encode('ok').forEach(token)
      throw new Error('generation interrupted')
    })
    const response = await send({
      stream: true,
      reasoning_effort: 'none',
      temperature: 0,
      top_k: 1,
      max_completion_tokens: 12,
    })
    const text = await response.text()
    expect(text).toContain('"reasoning_content":"w"')
    expect(text).toContain('"content":"o"')
    expect(text.match(/generation interrupted/g)).toHaveLength(1)
    expect(text.match(/\[DONE\]/g)).toHaveLength(1)
    expect(r2.generate).toHaveBeenCalledOnce()
    expect(r2.generate.mock.calls[0]![1]).toBe(12)
  } finally {
    await close()
  }
})

it.each([undefined, 9000])('uses the Maya window after image expansion with max_tokens %s', async (limit) => {
  const { r2: maya, send, close } = await deepSeekGateway(true)
  const cleanup = vi.fn(async () => {})
  const pictures = vi.spyOn(images, 'mayaPictures').mockImplementation(async (_worker, ids) => {
    ids.push(...Array<number>(10).fill(4))
    return { file: 'image.dsi', cleanup }
  })
  try {
    const request = (mime: string) =>
      send({
        temperature: 0.4,
        repeat_penalty: 1.3,
        max_tokens: limit,
        messages: [
          {
            role: 'user',
            content: [
              { type: 'image_url', image_url: 'data:' + mime + ';base64,AQ==' },
              { type: 'text', text: 'hi' },
            ],
          },
        ],
      })
    const bad = await request('image/gif')
    expect(bad.status).toBe(400)
    await bad.text()
    expect(pictures).not.toHaveBeenCalled()
    const good = await request('image/png')
    const text = await good.text()
    expect(good.status, text).toBe(200)
    const [ids, max, sampler, , , file] = maya.generate.mock.calls[0]!
    expect(ids.length + max).toBe(8192)
    expect(sampler).toMatchObject({ temperature: 0.4, penaltyRepeat: 1.3 })
    expect(file).toBe('image.dsi')
    expect(cleanup).toHaveBeenCalledOnce()
  } finally {
    pictures.mockRestore()
    await close()
  }
})
