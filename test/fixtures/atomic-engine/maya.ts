import { buildGguf } from '../../helpers/gguf-builder.js'
import { alphabet } from './tokenizer.js'

const markers = [
  '<｜begin▁of▁sentence｜>',
  '<｜end▁of▁sentence｜>',
  '<｜System｜>',
  '<｜User｜>',
  '<｜Assistant｜>',
  '<think>',
  '</think>',
  '｜DSML｜',
  '<｜deepseek_image｜>',
]
export const tokens = [...markers, ...alphabet, '12', '123', '1234']
export const types = tokens.map((_, i) => (i < markers.length ? 3 : 1))
export const merges = ['1 2', '12 3', '123 4']
const model = (split: number) =>
  buildGguf({
    metadata: {
      'split.count': split,
      'split.no': 0,
      'general.architecture': 'deepseek41',
      'deepseek41.block_count': 1,
      'deepseek41.context_length': 8192,
      'deepseek41.embedding_length': 32,
      'deepseek41.attention.compress_ratios': { uints: [0] },
      'deepseek41.expert_count': 2,
      'deepseek41.attention.output_group_count': 2,
      'deepseek41.ple.layers': { uints: [0] },
      'deepseek41.ple.ngram_size': 2,
      'deepseek41.ple.heads_per_ngram': 1,
      'deepseek41.ple.head_offsets': { uints: [0] },
      'deepseek41.ple.head_vocab_sizes': { uints: [3] },
      'deepseek41.ple.layer_multipliers': { uints: [3, 7] },
      'deepseek41.embedding_length_per_layer_input': 32,
      'deepseek41.engram.pad_token_id': 0,
      'deepseek41.engram.token_map': { uints: [0, 1, 2] },
      'tokenizer.ggml.pre': 'joyai-llm',
      'tokenizer.ggml.model': 'gpt2',
      'tokenizer.ggml.tokens': { strings: tokens },
      'tokenizer.ggml.token_type': { uints: types },
      'tokenizer.ggml.merges': { strings: merges },
      'tokenizer.ggml.eos_token_id': 1,
    },
    tensors: [
      { name: 'token_embd.weight', type: 8, dims: [32, tokens.length], bitsPerWeight: 8.5 },
      { name: 'per_layer_token_embd.weight', type: 8, dims: [32, 3], bitsPerWeight: 8.5 },
      { name: 'blk.0.engram_kv.weight', type: 8, dims: [32, 32], bitsPerWeight: 8.5 },
      { name: 'blk.0.engram_gate.weight', type: 0, dims: [32], bitsPerWeight: 32 },
      { name: 'blk.0.ffn_gate_exps.weight', type: 39, dims: [32, 16, 2], bitsPerWeight: 4.25 },
      { name: 'blk.0.attn_output_a.weight', type: 8, dims: [32, 2, 2], bitsPerWeight: 8.5 },
    ],
  })

export const gguf = model(1)
export const shard = model(2)
