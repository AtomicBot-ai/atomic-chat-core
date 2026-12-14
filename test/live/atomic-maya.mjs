// Run against the compiled CLI after staging a local CUDA archive. See docs/atomic-maya.md.
import assert from 'node:assert/strict'
import { test } from 'node:test'

const model = process.env.ATOMIC_LIVE_MAYA_MODEL
const url = 'http://127.0.0.1:' + Number(process.env.ATOMIC_LIVE_MAYA_PORT || 8080) + '/v1'
const enabled = process.env.ATOMIC_LIVE === '1' && !!model
const red =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC'
const user = (content) => ({ role: 'user', content })
async function request(messages, overrides = {}) {
  const res = await fetch(url + '/chat/completions', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model,
      temperature: 0,
      reasoning_effort: 'none',
      max_tokens: 8,
      messages,
      ...overrides,
    }),
    signal: AbortSignal.timeout(600000),
  })
  if (!res.ok) assert.fail(res.status + ' ' + (await res.text()).slice(0, 512))
  return res
}

test('Maya answers through the public Atomic Engine route', { skip: !enabled }, async () => {
  const models = await (await fetch(url + '/models')).json()
  assert.ok(models.data.some((m) => m.id === model))
  const reply = await (await request([user('What is 2+2?')])).json()
  assert.match(reply.choices[0].message.content, /\b4\b/)
  assert.equal(reply.usage.prompt_tokens, 11)
  console.log('Greedy output', JSON.stringify(reply.choices[0].message.content), reply.usage)
})
test('Maya streams reasoning and finishes the event stream', { skip: !enabled }, async () => {
  const text = await (
    await request([user('What is 6 times 7?')], { stream: true, reasoning_effort: 'low' })
  ).text()
  assert.match(text, /"reasoning_content"/)
  assert.match(text, /data: \[DONE\]/)
  assert.doesNotMatch(text, /"error":/)
})
test('Maya calls a tool and reads its result', { skip: !enabled }, async () => {
  const tools = [
    {
      type: 'function',
      function: {
        name: 'lookup',
        description: 'Return the code for a city.',
        parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
      },
    },
  ]
  const messages = [user('Use lookup for Paris. Then reply with only its code.')]
  const reply = await (await request(messages, { tools, max_tokens: 64 })).json()
  const { message, finish_reason } = reply.choices[0]
  assert.equal(finish_reason, 'tool_calls')
  const call = message.tool_calls[0]
  assert.equal(call.function.name, 'lookup')
  assert.equal(JSON.parse(call.function.arguments).city, 'Paris')
  const answer = await (
    await request([...messages, message, { role: 'tool', tool_call_id: call.id, content: '86724' }], {
      tools,
    })
  ).json()
  assert.match(answer.choices[0].message.content, /86724/)
})
test('Maya recognizes a red PNG', { skip: !enabled }, async () => {
  const reply = await (
    await request([
      user([
        { type: 'image_url', image_url: { url: red } },
        { type: 'text', text: 'What color is this image? Answer with one word.' },
      ]),
    ])
  ).json()
  assert.match(reply.choices[0].message.content, /red/i)
  assert.ok(reply.usage.prompt_tokens >= 184)
})
