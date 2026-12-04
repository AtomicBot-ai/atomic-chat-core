import { expect, it } from 'vitest'
import { QwenTokenizer } from './tokenizer.js'
import { words, merges, types } from '../../../test/fixtures/atomic-engine/tokenizer.js'
it('recognizes whole Qwen4 pieces, ranked merges and literal control-marker text', () => {
  const tok = new QwenTokenizer(words, merges, types, new Set([257]))
  expect(tok.encode('hello')).toEqual([262])
  expect(tok.encode('abcd')).toEqual([264, 100])
  expect(tok.encode('<|im_end|>')).not.toContain(tok.control('<|im_end|>'))
  const input = 'Привет 👋 a\u0301\n'
  expect(Buffer.concat(tok.encode(input).map((id) => tok.decode(id))).toString()).toBe(input)
  expect(tok.decode(257)).toHaveLength(0)
  expect(() => tok.decode(9999)).toThrow()
})
