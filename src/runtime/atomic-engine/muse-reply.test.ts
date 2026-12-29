import { randomUUID } from 'node:crypto'
import { readFile, unlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { expect, it, vi } from 'vitest'
import { alphabet, merges } from '../../../test/fixtures/atomic-engine/tokenizer.js'
import { MuseReplyParser } from './muse-reply.js'
import { AtomicProcess } from './process.js'
import { exposeAtomicEngine } from './server.js'
import { QwenTokenizer } from './tokenizer.js'

const visible = ' to=user<|message|>'
const boundary = '<|eom|><|start|>assistant'
const hidden = ' to=self<|message|>private' + boundary + ' to=commentary<|message|>status' + boundary
// A control ID is indivisible. Split only ordinary byte tokens in these fixtures.
function parse(raw: string, stops: string[] = [], split = 0) {
  const parser = new MuseReplyParser(stops)
  const deltas = raw.split(/(<\|\w+\|>)/).flatMap((chunk, index) => {
    if (index % 2) return parser.control(chunk)
    if (split < 0) return [...chunk].flatMap((c) => parser.add(c))
    return [...parser.add(chunk.slice(0, split)), ...parser.add(chunk.slice(split))]
  })
  deltas.push(...parser.flush(true))
  return deltas.map((d) => ('content' in d ? d.content : 'unexpected channel')).join('')
}

it('only opens a Muse reply at a complete assistant recipient boundary at every split', () => {
  for (const prefix of ['', hidden]) {
    const raw = prefix + visible + 'Привет <3<|eot|>ignored'
    for (let i = -1; i <= 'assistant to=commentary'.length; i++) expect(parse(raw, [], i)).toBe('Привет <3')
  }
  for (const raw of [
    'plain',
    ' to=self<|message|>private',
    ' to=tool<|message|>args',
    hidden + ' to=user<|mess',
    ' to=self<|message|>' + visible + 'private',
  ])
    expect(parse(raw, [], -1)).toBe('')
  expect(parse(visible + 'yes<|eo')).toBe('yes<|eo')
  expect(parse(visible + 'a<|eom|>private')).toBe('a')
  expect(parse(visible + 'a<|start|>assistant to=self')).toBe('a')
  expect(parse(visible + 'a<|end_of_text|>hidden')).toBe('a')
  expect(parse(hidden + visible + 'aSTOPtail', ['private', 'STOP'], 3)).toBe('a')
  expect(parse(visible + 'aST', ['STOP'])).toBe('aST')
  expect(parse(visible + '<think>literal</think>')).toBe('<think>literal</think>')
})

function museTokenizer() {
  const words = [
    ...alphabet,
    '<|begin_of_text|>',
    '<|end_of_text|>',
    '<|eom|>',
    '<|eot|>',
    '<|start|>',
    '<|message|>',
    'ab',
    'abc',
  ]
  return new QwenTokenizer(
    words,
    merges,
    words.map((_, i) => (i >= 256 && i < 262 ? 3 : 1)),
    new Set([257, 259]),
    false,
    false,
    true
  )
}

const tools = [
  {
    type: 'function',
    function: { name: 'lookup', parameters: { type: 'object', properties: { key: { type: 'string' } } } },
  },
]
const atem = (key: string) =>
  '<atem:function_calls>\n<atem:invoke name="lookup">\n<atem:parameter name="key">' +
  key +
  '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'

it('withholds Muse calls on an invalid recipient, unfinished group or non-stop termination', () => {
  for (const [recipient, body, end, complete] of [
    ['self', atem('hidden'), '', true],
    ['commentary', atem('hidden'), '', true],
    ['other', atem('x').replace('lookup', 'other'), '', true],
    ['other', atem('x'), '', true],
    ['lookup', atem('x').slice(0, -2), '', true],
    ['lookup', atem('x'), '<|eom|>', true],
    ['lookup', atem('x'), '', false],
    ['lookup', atem('x') + atem('y'), '', true],
  ] as const) {
    const parser = new MuseReplyParser([], tools, true)
    parser.add(' to=lookup')
    parser.control('<|message|>')
    parser.add(atem('first'))
    expect(parser.control('<|eom|>')).toEqual([])
    parser.control('<|start|>')
    parser.add('assistant to=' + recipient)
    parser.control('<|message|>')
    parser.add(body)
    if (end) parser.control(end)
    expect(parser.flush(complete)).toEqual([])
    expect(parser.message()).toEqual({ role: 'assistant', content: '' })
    expect(parser.finish(complete ? 'eos' : 'length')).toBe(complete ? 'stop' : 'length')
  }
})

it('returns only declared Muse ATEM calls in JSON and SSE with or without a terminal ID', async () => {
  const tok = museTokenizer()
  const start = [tok.control('<|eom|>'), tok.control('<|start|>'), ...tok.encode('assistant')]
  const message = (recipient: string, value: string) => [
    ...tok.encode(' to=' + recipient),
    tok.control('<|message|>'),
    ...tok.encode(value),
  ]
  const quoted = boundary + ' to=lookup<|message|>' + atem('fake')
  const parallel = [
    ...message('self', quoted),
    ...start,
    ...message('lookup', atem('é')),
    ...start,
    ...message('lookup', atem('42')),
  ]
  let output = parallel
  const endpoint = await exposeAtomicEngine(
    {
      generate: async (_ids, _max, _sampler, _signal, token) => {
        for (const id of output) token(id)
        return { count: output.length, reason: 'stop' }
      },
    },
    tok,
    'Muse',
    8192,
    { chat: true, reasoning: false, vision: false, tools: true, structured_output: false },
    []
  )
  const send = async (options: object) => {
    const response = await fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
      method: 'POST',
      headers: { authorization: 'Bearer ' + endpoint.apiKey },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hello' }], tools, ...options }),
    })
    const raw = await response.text()
    expect(response.status, raw).toBe(200)
    return raw
  }
  const expected = ['é', '42'].map((key) => ({
    id: expect.stringMatching(/^call_[a-zA-Z0-9]+$/),
    type: 'function',
    function: { name: 'lookup', arguments: JSON.stringify({ key }) },
  }))
  try {
    const choice = JSON.parse(await send({ tool_choice: 'auto' })).choices[0]
    expect(choice.finish_reason).toBe('tool_calls')
    expect(choice.message).toEqual({ role: 'assistant', content: null, tool_calls: expected })
    expect(choice.message.tool_calls[0].id).not.toBe(choice.message.tool_calls[1].id)
    output = [...parallel, tok.control('<|eot|>')]
    const stream = await send({ stream: true })
    expect(stream).not.toMatch(/fake|atem:|to=self/)
    const frames = stream
      .split('\n')
      .filter((s) => s.startsWith('data: {'))
      .map((s) => JSON.parse(s.slice(6)).choices[0])
    const calls = frames.flatMap((f) => f.delta.tool_calls ?? [])
    expect(calls).toEqual(expected.map((call, index) => ({ index, ...call })))
    expect(calls[0].id).not.toBe(calls[1].id)
    expect(frames.at(-1).finish_reason).toBe('tool_calls')
    expect(stream).toContain('data: [DONE]')
    for (const options of [{ parallel_tool_calls: false }, { tool_choice: 'none' }]) {
      expect(JSON.parse(await send(options)).choices[0].message).toEqual({ role: 'assistant', content: '' })
    }
    output = [...message('user', quoted), tok.control('<|end_of_text|>')]
    expect(JSON.parse(await send({})).choices[0].message).toEqual({ role: 'assistant', content: quoted })
    output = [...tok.encode(' to=lookup<|message|>' + atem('fake'))]
    expect(JSON.parse(await send({})).choices[0].message).toEqual({ role: 'assistant', content: '' })
  } finally {
    await endpoint.close()
  }
})

it('sends Muse GEN over stdio and returns only final UTF-8 text in JSON and SSE, including stop cancellation', async () => {
  const tok = museTokenizer()
  const output = [
    ...tok.encode(' to=self'),
    261,
    ...tok.encode('private'),
    258,
    260,
    ...tok.encode('assistant to=user'),
    261,
    ...tok.encode('Ответ!ENDtail'),
    259,
  ]
  const log = resolve(tmpdir(), 'atomic-muse-gen-' + randomUUID())
  const native = new AtomicProcess(
    process.execPath,
    [
      resolve('test/fixtures/atomic-engine/native.cjs'),
      '--serve',
      '--auto',
      '--max-context',
      '4096',
      '--eos-ids',
      '200008,200001',
    ],
    4096,
    process.platform,
    { ...process.env, FIXTURE_TOKENS: output.join(','), FIXTURE_LOG: log }
  )
  const generate = vi.spyOn(native, 'generate')
  const endpoint = await exposeAtomicEngine(
    native,
    tok,
    'Muse',
    4096,
    { chat: true, reasoning: false, tools: false, vision: false, structured_output: false },
    []
  )
  try {
    await native.start(2000)
    const deadline = AbortSignal.timeout(3000)
    while ((await native.status()).state === 'starting') await delay(10, undefined, { signal: deadline })
    for (const stream of [false, true]) {
      const response = await fetch('http://127.0.0.1:' + endpoint.port + '/v1/chat/completions', {
        method: 'POST',
        headers: { authorization: 'Bearer ' + endpoint.apiKey },
        body: JSON.stringify({
          messages: [{ role: 'user', content: 'Hello' }],
          stream,
          max_tokens: stream ? -1 : 0,
          ...(stream
            ? { stop: 'END', presence_penalty: 0.5, repeat_last_n: -1 }
            : {
                min_p: 0.1,
                repeat_penalty: 1.12,
                frequency_penalty: -0.25,
                repeat_last_n: 24,
              }),
        }),
      })
      const raw = await response.text()
      expect(response.status, raw).toBe(200)
      expect(raw).not.toMatch(/private|reasoning_content|to=self|to=user|<\|/)
      const [ids, max, , signal] = generate.mock.calls.at(-1)!
      expect(ids.slice(-10)).toEqual([260, ...tok.encode('assistant')])
      expect(max).toBe(4096 - ids.length)
      const keys = stream
        ? 'penalty_present=0.5 penalty_last_n=64'
        : 'min_p=0.1 penalty_repeat=1.12 penalty_freq=-0.25 penalty_last_n=24'
      const lines = (await readFile(log, 'utf8')).split('\n').filter((line) => line.startsWith('GEN '))
      expect(lines.at(-1)).toBe(['GEN', max, 'temperature=0', keys, ids.join(',')].join(' '))
      expect(signal.aborted).toBe(stream)
      if (stream) {
        const choices = raw
          .split('\n')
          .filter((line) => line.startsWith('data: {'))
          .map((line) => JSON.parse(line.slice(6)).choices[0])
        expect(choices.map((c) => c.delta.content).join('')).toBe('Ответ!')
        expect(choices.at(-1).finish_reason).toBe('stop')
        expect(raw).toContain('data: [DONE]')
      } else {
        expect(JSON.parse(raw)).toMatchObject({
          choices: [{ message: { role: 'assistant', content: 'Ответ!ENDtail' }, finish_reason: 'stop' }],
          usage: { completion_tokens: output.length, prompt_tokens: ids.length },
        })
      }
    }
  } finally {
    await endpoint.close()
    await native.stop()
    await unlink(log).catch(() => {})
  }
})
