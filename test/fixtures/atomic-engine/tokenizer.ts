import { buildGguf } from '../../helpers/gguf-builder.js'
export const controls = ['<|im_start|>','<|im_end|>','<think>','</think>','<tool_call>','</tool_call>']
let extra=256
export const alphabet = Array.from({length:256},(_,b)=>String.fromCharCode((b>=33&&b<=126)||(b>=161&&b<=172)||b>=174?b:extra++))
export const words = [...alphabet,...controls,'hello','ab','abc']
export const types = words.map((_,i)=>i>=256 && i<256+controls.length?3:1)
export const merges = ['a b','ab c']
export const gguf = buildGguf({tensors:[],metadata:{
  'tokenizer.ggml.pre':'qwen4','tokenizer.ggml.model':'gpt2','tokenizer.ggml.tokens':{strings:words},'tokenizer.ggml.token_type':{uints:types},'tokenizer.ggml.merges':{strings:merges},'tokenizer.ggml.eos_token_id':257
}})
