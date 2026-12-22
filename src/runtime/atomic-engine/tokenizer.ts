import { readGgufMetadataFromFile } from '../../models/index.js'

const prefix = 'tokenizer.ggml.'
const preToken =
  /'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\p{White_Space}\p{L}\p{M}\p{N}]+[\r\n]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu

// GPT-2 byte alphabet. Its extra code points encode whitespace and control bytes.
let extra = 256
const alphabet = Array.from({ length: 256 }, (_, b) =>
  String.fromCharCode((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : extra++)
)
const bytes = new Map(alphabet.map((c, b) => [c, b]))

// Each DeepSeek Split stage isolates matches and preserves the gaps for the next stage.
const deepseekStages = [
  /(\p{N}{1,3})/gu,
  /([\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+)/gu,
  /([!-/:-@[-\x60{-~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)/gu,
]
// Tekken splits case transitions and groups long numbers from the right.
const tekken =
  /[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu
const nanoControls = [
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
function pieces(text: string, deepseek: boolean, nano: boolean) {
  if (nano)
    return (text.match(tekken) ?? []).flatMap((piece) => {
      if (!/^\p{N}{4}/u.test(piece)) return [piece]
      const digits = Array.from(piece)
      const head = digits.length % 3 || 3
      const chunks = [digits.slice(0, head).join('')]
      for (let i = head; i < digits.length; i += 3) chunks.push(digits.slice(i, i + 3).join(''))
      return chunks
    })
  if (!deepseek) return text.match(preToken) ?? []
  return deepseekStages.reduce((parts, re) => parts.flatMap((s) => s.split(re).filter(Boolean)), [text])
}
export class QwenTokenizer {
  private readonly ids: Map<string, number>
  private readonly ranks: Map<string, number>
  constructor(
    private readonly tokens: string[],
    merges: string[],
    private readonly types: number[],
    private readonly end: Set<number>,
    readonly deepseek = false,
    readonly nano = false
  ) {
    if (!tokens.length || !merges.length || tokens.length !== types.length || !end.size)
      throw new Error('Incomplete Atomic Engine vocabulary.')
    this.ids = new Map(tokens.map((t, i) => [t, i]))
    this.ranks = new Map(merges.map((m, i) => [m, i]))
    for (const token of nano
      ? nanoControls
      : deepseek
        ? [
            '<｜begin▁of▁sentence｜>',
            '<｜end▁of▁sentence｜>',
            '<｜System｜>',
            '<｜User｜>',
            '<｜Assistant｜>',
            '<think>',
            '</think>',
            '｜DSML｜',
          ]
        : ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>'])
      this.control(token)
  }
  static async load(path: string, deepseek = false, nano = false) {
    const { metadata, arrays } = await readGgufMetadataFromFile(path, {
      chunkSize: 16 * 1024 * 1024,
      arrayKeys: new Set(['tokens', 'merges', 'token_type'].map((k) => prefix + k)),
    })
    if (
      (nano &&
        (deepseek ||
          metadata['general.architecture'] !== 'nemochonk' ||
          Number(metadata[prefix + 'eos_token_id']) !== 2)) ||
      !(nano ? ['tekken-num3'] : deepseek ? ['joyai-llm', 'deepseek3'] : ['qwen4']).includes(
        metadata[prefix + 'pre'] ?? ''
      ) ||
      metadata[prefix + 'model'] !== 'gpt2'
    )
      throw new Error('Unsupported Atomic Engine tokenizer.')
    return new QwenTokenizer(
      arrays?.[prefix + 'tokens'] ?? [],
      arrays?.[prefix + 'merges'] ?? [],
      (arrays?.[prefix + 'token_type'] ?? []).map(Number),
      new Set(
        ['eos', 'eot', 'eom'].flatMap((k) =>
          metadata[prefix + k + '_token_id'] === undefined ? [] : [Number(metadata[prefix + k + '_token_id'])]
        )
      ),
      deepseek,
      nano
    )
  }
  control(text: string) {
    const id = this.ids.get(text)
    if (id === undefined) throw new Error('Missing template token: ' + text)
    return id
  }
  encode(text: string): number[] {
    const out: number[] = []
    for (const piece of pieces(text, this.deepseek, this.nano)) {
      let parts = Array.from(Buffer.from(piece), (b) => alphabet[b]!)
      const whole = this.ids.get(parts.join(''))
      if (!this.deepseek && whole !== undefined && this.types[whole] === 1) {
        out.push(whole)
        continue
      }
      while (parts.length > 1) {
        let rank = Infinity,
          pair = ''
        for (let i = 1; i < parts.length; i++) {
          const key = parts[i - 1] + ' ' + parts[i]
          const r = this.ranks.get(key)
          if (r !== undefined && r < rank) {
            rank = r
            pair = key
          }
        }
        if (!pair) break
        const merged: string[] = []
        for (let i = 0; i < parts.length; i++) {
          const first = parts[i]!
          if (first + ' ' + parts[i + 1] === pair) {
            merged.push(first + parts[i + 1])
            i++
          } else merged.push(first)
        }
        parts = merged
      }
      for (const p of parts) {
        const id = this.ids.get(p)
        if (id === undefined || this.types[id] !== 1) throw new Error('Missing byte token.')
        out.push(id)
      }
    }
    return out
  }
  decode(id: number): Uint8Array {
    if (this.end.has(id)) return Buffer.alloc(0)
    const token = this.tokens[id]
    if (token === undefined) throw new Error('Unknown token ID from Atomic Engine.')
    if (this.nano && token === '[THINK]') return Buffer.from('<think>')
    if (this.nano && token === '[/THINK]') return Buffer.from('</think>')
    if (this.types[id] !== 1) return Buffer.from(token)
    return Uint8Array.from(
      Array.from(token, (c) => {
        const b = bytes.get(c)
        if (b === undefined) throw new Error('Invalid byte token.')
        return b
      })
    )
  }
}
