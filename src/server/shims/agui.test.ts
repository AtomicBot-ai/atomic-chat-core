import { describe, expect, it } from 'vitest'
import { AgUiRun, agUiToChatRequest } from './agui.js'
import type { JsonObject } from './json.js'

describe('the AG-UI translator', () => {
  const types = (events: JsonObject[]) => events.map((e) => e['type'])
  const delta = (run: AgUiRun, value: JsonObject) => run.chunk({ choices: [{ delta: value }] })
  const finish = (run: AgUiRun) => run.chunk({ choices: [{ delta: {}, finish_reason: 'stop' }] })

  it('turns a run into one chat request', () => {
    const request = agUiToChatRequest(
      {
        threadId: 't',
        runId: 'r',
        state: { n: 1 },
        context: [{ description: 'city', value: 'Haifa' }],
        tools: [{ name: 'show', description: 'd', parameters: { type: 'object' } }],
        messages: [
          { id: '1', role: 'developer', content: 'be short' },
          { id: '2', role: 'user', content: [{ type: 'text', text: 'hi' }] },
          { id: '3', role: 'reasoning', content: 'hidden' },
          { id: '4', role: 'tool', toolCallId: 'c', content: 'ok' },
        ],
      },
      'm'
    )
    expect(request).toMatchObject({
      model: 'm',
      stream: true,
      messages: [
        { role: 'system', content: 'be short\ncity: Haifa\nShared state: {"n":1}' },
        { role: 'user', content: 'hi' },
        { role: 'tool', tool_call_id: 'c', content: 'ok' },
      ],
      tools: [{ type: 'function', function: { name: 'show' } }],
    })
  })

  it.each([
    [{ runId: 'r', messages: [] }],
    [{ threadId: 't', runId: 'r', messages: [], resume: [{ interruptId: 'i' }] }],
    [{ threadId: 't', runId: 'r', messages: [{ role: 'user', content: [{ type: 'image' }] }] }],
  ])('refuses %j', (input) => {
    expect(() => agUiToChatRequest(input, 'm')).toThrow()
  })

  it('opens and closes every message and call', () => {
    const run = new AgUiRun('t', 'r')
    const events = [
      run.started(),
      ...delta(run, { reasoning_content: 'so' }),
      ...delta(run, { content: 'Hi' }),
      ...delta(run, {
        tool_calls: [
          { index: 0, id: 'a', function: { name: 'x', arguments: '{' } },
          { index: 1, function: { name: 'y', arguments: '{}' } },
        ],
      }),
      ...delta(run, { tool_calls: [{ index: 0, function: { arguments: '}' } }] }),
      ...finish(run),
    ]
    expect(types(events)).toEqual([
      'RUN_STARTED',
      'REASONING_START',
      'REASONING_MESSAGE_START',
      'REASONING_MESSAGE_CONTENT',
      'REASONING_MESSAGE_END',
      'REASONING_END',
      'TEXT_MESSAGE_START',
      'TEXT_MESSAGE_CONTENT',
      'TEXT_MESSAGE_END',
      'TOOL_CALL_START',
      'TOOL_CALL_ARGS',
      'TOOL_CALL_START',
      'TOOL_CALL_ARGS',
      'TOOL_CALL_ARGS',
      'TOOL_CALL_END',
      'TOOL_CALL_END',
      'RUN_FINISHED',
    ])
    expect(run.done()).toEqual([])
  })

  it('answers with a tool call and no text', () => {
    const run = new AgUiRun('t', 'r')
    const events = [...delta(run, { tool_calls: [{ index: 0, function: { name: 'x' } }] }), ...finish(run)]
    expect(types(events)).toEqual(['TOOL_CALL_START', 'TOOL_CALL_END', 'RUN_FINISHED'])
    expect(events[0]!['toolCallId']).toBe('r-call-0')
  })

  it('ends once on an upstream error', () => {
    const run = new AgUiRun('t', 'r')
    expect(run.chunk({ error: { message: 'boom' } })).toEqual([{ type: 'RUN_ERROR', message: 'boom' }])
    expect(run.finished).toBe(true)
    expect(run.done()).toEqual([])
  })
})
