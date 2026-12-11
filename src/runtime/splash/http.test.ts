import { createServer } from 'node:http'
import { expect, it, vi } from 'vitest'
import { splashGateway, splashReady, splashServeProgress } from './http.js'

const ready = {
  instance: { id: 'a'.repeat(24), model: 'atomic/qwen', pid: 123, host: '127.0.0.1', port: 4321 },
  capabilities: { max_context_tokens: 16384 },
  vision: false,
  reasoning_switch: true,
  tool_calls: {},
  structured_output: {},
  memory_actual: { current_bytes: 4096 },
  memory_plan: { budget: { concurrent_requests: 1, context_bounds: { window: 32768, bound: 'memory' } } },
}

it('requires /ready and bearer-authenticated status from the correct process and generation', async () => {
  const identity = { model: 'atomic/qwen', pid: 123, port: 4321, apiKey: 'secret' }
  const fetcher = vi
    .fn<typeof fetch>()
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockImplementation(async (_url, init) => {
      expect(new Headers(init?.headers).get('authorization')).toBe('Bearer secret')
      expect(init?.redirect).toBe('error')
      return Response.json(ready)
    })
  const signal = new AbortController().signal
  expect(await splashReady(identity, signal, fetcher)).toBeNull()
  expect(fetcher).toHaveBeenCalledOnce()
  expect(await splashReady(identity, signal, fetcher)).toMatchObject({
    instanceId: 'a'.repeat(24),
    contextLength: 16384,
    tools: true,
    vision: false,
    structuredOutput: true,
    metalBytes: 4096,
    parallelRequests: 1,
    contextBound: 'memory',
    trainedContext: 32768,
  })
  for (const other of [{ pid: 456 }, { model: 'atomic/other' }, { instanceId: 'b'.repeat(24) }])
    expect(await splashReady({ ...identity, ...other }, signal, fetcher)).toBeNull()
})

it('only accepts startup progress from the tracked PID and bounds warm-up counts', () => {
  expect(splashServeProgress({ pid: 9, phase: 'ready' }, 10)).toBeNull()
  expect(splashServeProgress({ pid: 10, phase: 'warming', warmup: { steps_done: 3, steps: 4 } }, 10)).toEqual(
    { phase: 'warming', completed: 3, total: 4 }
  )
  expect(splashServeProgress({ pid: 10, phase: 'warming', warmup: { steps_done: 5, steps: 4 } }, 10)).toEqual(
    { phase: 'warming' }
  )
})

it('sends exact Splash launch IDs to the private server under its served model name', async () => {
  const routed = vi.fn()
  const upstream = createServer(async (req, res) => {
    const chunks: Buffer[] = []
    for await (const chunk of req) chunks.push(chunk as Buffer)
    const request = JSON.parse(Buffer.concat(chunks).toString())
    routed(request, req.headers.authorization)
    res.setHeader('content-type', 'application/json')
    res.end(JSON.stringify({ choices: [] }))
  })
  await new Promise<void>((resolve) => upstream.listen(0, '127.0.0.1', resolve))
  const port = (upstream.address() as { port: number }).port
  const launchModel = 'splash-binding:' + 'd'.repeat(64)
  const gateway = await splashGateway(
    {
      port,
      apiKey: 'fixture-private',
      launchModel,
      servedModel: 'owner/public-model',
    },
    [],
    () => ({
      instanceId: 'fixture',
      contextLength: 4096,
      tools: false,
      vision: false,
      reasoning: false,
      structuredOutput: false,
    })
  )
  try {
    const response = await fetch(`http://127.0.0.1:${gateway.port}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'authorization': `Bearer ${gateway.apiKey}`, 'content-type': 'application/json' },
      body: JSON.stringify({ model: launchModel, messages: [] }),
    })
    expect(await response.json()).toEqual({ choices: [] })
    expect(routed).toHaveBeenCalledExactlyOnceWith(
      { model: 'owner/public-model', messages: [] },
      'Bearer fixture-private'
    )
  } finally {
    await gateway.close()
    await new Promise<void>((resolve) => upstream.close(() => resolve()))
  }
})
