import type { ServerResponse } from 'node:http'
import { afterEach, describe, expect, it } from 'vitest'
import {
  closeAll,
  localSession,
  postJson,
  remoteProvider,
  startPublic,
  startUpstream,
} from '../../../test/helpers/public-server.js'
import { responsesStream, startStub } from '../../../test/helpers/chatgpt-stub.js'
import { withAgUiRoute } from './agui.js'

describe('POST /agui', () => {
  afterEach(closeAll)

  const input = { threadId: 't', runId: 'r', messages: [{ id: '1', role: 'user', content: 'hi' }] }
  const part = (value: object) => `data: ${JSON.stringify(value)}\n\n`
  const said = part({ choices: [{ delta: { content: 'héllo' } }] })
  const stop = part({ choices: [{ delta: {}, finish_reason: 'stop' }] })

  async function engine(write: (res: ServerResponse) => void) {
    const bodies: string[] = []
    const { port } = await startUpstream((_req, body, res) => {
      bodies.push(body)
      res.writeHead(200, { 'content-type': 'text/event-stream' })
      write(res)
    })
    return { port, bodies }
  }
  const eventsOf = async (res: Response) =>
    (await res.text())
      .split('\n\n')
      .filter(Boolean)
      .map((line) => JSON.parse(line.slice(6)))
  const local = (port: number) => startPublic({ sessions: [localSession(port)] })

  it('runs the running local model', async () => {
    const { port, bodies } = await engine((res) => res.end(said + stop))
    const res = await postJson(await local(port), '/agui', input)
    expect(res.headers.get('content-type')).toBe('text/event-stream')
    expect((await eventsOf(res)).map((e) => e.type)).toEqual([
      'RUN_STARTED',
      'TEXT_MESSAGE_START',
      'TEXT_MESSAGE_CONTENT',
      'TEXT_MESSAGE_END',
      'RUN_FINISHED',
    ])
    expect(JSON.parse(bodies[0]!).model).toBe('demo')
  })

  it('keeps a character split between two chunks', async () => {
    const bytes = Buffer.from(said + stop)
    const cut = bytes.indexOf(0xc3) + 1
    const { port } = await engine((res) => {
      res.write(bytes.subarray(0, cut))
      setTimeout(() => res.end(bytes.subarray(cut)), 20)
    })
    const events = await eventsOf(await postJson(await local(port), '/agui', input))
    expect(events.find((e) => e.type === 'TEXT_MESSAGE_CONTENT').delta).toBe('héllo')
  })

  it.each([
    ['a cut answer', (res: ServerResponse) => res.end(said)],
    ['a plain JSON answer', (res: ServerResponse) => res.end('{"choices":[]}')],
  ])('ends %s with RUN_ERROR', async (_name, write) => {
    const { port } = await engine(write)
    const events = await eventsOf(await postJson(await local(port), '/agui', input))
    expect(events.at(-1).type).toBe('RUN_ERROR')
  })

  it('reports an upstream failure in the run', async () => {
    const { port } = await startUpstream((_req, _body, res) => res.writeHead(500).end('broken'))
    const events = await eventsOf(await postJson(await local(port), '/agui', input))
    expect(events.at(-1)).toMatchObject({ type: 'RUN_ERROR', message: expect.stringContaining('500') })
  })

  it('uses a named cloud model', async () => {
    const { port, bodies } = await engine((res) => res.end(said + stop))
    const server = await startPublic({ remote: [remoteProvider({ baseUrl: `http://127.0.0.1:${port}/v1` })] })
    await (await postJson(server, '/agui', { ...input, forwardedProps: { model: 'cloud-model' } })).text()
    expect(JSON.parse(bodies[0]!).model).toBe('cloud-model')
  })

  it('never picks a cloud model by itself', async () => {
    const server = await startPublic({ remote: [remoteProvider()] })
    expect((await postJson(server, '/agui', input)).status).toBe(503)
  })

  it('keeps the key, method and input checks', async () => {
    const server = await startPublic({}, { apiKey: 'secret' })
    expect((await postJson(server, '/agui', input)).status).toBe(401)
    const url = `http://127.0.0.1:${server.port}/v1/agui`
    const auth = { authorization: 'Bearer secret' }
    expect((await fetch(url, { headers: auth })).status).toBe(405)
    expect((await fetch(url, { method: 'POST', headers: auth, body: 'no' })).status).toBe(400)
  })

  it('stops the engine when the caller leaves', async () => {
    let closed = false
    const { port } = await engine((res) => {
      res.write(said)
      res.on('close', () => (closed = true))
    })
    const stopper = new AbortController()
    const res = await postJson(await local(port), '/agui', input, { signal: stopper.signal })
    await res.body!.getReader().read()
    stopper.abort()
    await expect.poll(() => closed).toBe(true)
  })

  it('answers with a ChatGPT subscription model', async () => {
    const chatgpt = await startStub((_req, res: ServerResponse) => {
      res.writeHead(200, { 'content-type': 'text/event-stream' })
      res.end(responsesStream('from subscription'))
    })
    try {
      const server = await startPublic({
        remote: [remoteProvider({ provider: 'chatgpt', baseUrl: null, apiKey: null, models: ['gpt-5'] })],
        chatgpt: { baseUrl: chatgpt.url, accessToken: async () => ({ token: 't', accountId: null }) },
      })
      const res = await postJson(server, '/agui', { ...input, forwardedProps: { model: 'gpt-5' } })
      const events = await eventsOf(res)
      expect(events.map((e) => e.type)).toEqual([
        'RUN_STARTED',
        'TEXT_MESSAGE_START',
        'TEXT_MESSAGE_CONTENT',
        'TEXT_MESSAGE_END',
        'RUN_FINISHED',
      ])
    } finally {
      await chatgpt.close()
    }
  })
})

describe('withAgUiRoute', () => {
  it('adds the route and leaves an existing description alone', () => {
    const spec = { paths: {} as Record<string, unknown> }
    withAgUiRoute(spec as never)
    expect(spec.paths['/agui']).toHaveProperty('post')
    const own = { paths: { '/agui': { get: {} } } }
    withAgUiRoute(own)
    expect(own.paths['/agui']).toEqual({ get: {} })
  })
})
