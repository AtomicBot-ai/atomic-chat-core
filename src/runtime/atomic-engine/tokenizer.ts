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
// Muse's llama4 split keeps English contractions with the word and groups digits from the left.
const llama4 =
  /[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sStTmMdD]|'[rR][eE]|'[vV][eE]|'[lL][lL])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sStTmMdD]|'[rR][eE]|'[vV][eE]|'[lL][lL])?|\p{N}{1,3}| ?[^\p{White_Space}\p{L}\p{N}]+[\r\n/]*|\p{White_Space}*[\r\n]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu
const museControls = [
  '<|begin_of_text|>',
  '<|end_of_text|>',
  '<|eom|>',
  '<|eot|>',
  '<|start|>',
  '<|message|>',
]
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
// A single llama4 piece can contain an entire CJK prompt. Keep the symbols at
// their original byte positions and requeue only neighbours of each merge.
function mergeLongPiece(parts: string[], ranks: ReadonlyMap<string, number>) {
  const n = parts.length
  const prev = new Int32Array(n)
  const next = new Int32Array(n)
  const heap: number[] = []

  function candidate(i: number) {
    const j = next[i]!
    if (j >= n || !parts[i]) return
    const rank = ranks.get(parts[i] + ' ' + parts[j])
    // Order by rank, then leftmost byte. GGUF array and request size limits
    // keep this integer below MAX_SAFE_INTEGER.
    if (rank !== undefined) return rank * n + i
  }
  function enqueue(i: number) {
    const key = candidate(i)
    if (key === undefined) return
    let at = heap.length
    while (at > 0) {
      const parent = Math.floor((at - 1) / 2)
      if (heap[parent]! <= key) break
      heap[at] = heap[parent]!
      at = parent
    }
    heap[at] = key
  }
  function pop() {
    const key = heap[0]!
    const last = heap.pop()!
    if (heap.length) {
      let at = 0
      while (2 * at + 1 < heap.length) {
        let child = 2 * at + 1
        if (child + 1 < heap.length && heap[child + 1]! < heap[child]!) child++
        if (heap[child]! >= last) break
        heap[at] = heap[child]!
        at = child
      }
      heap[at] = last
    }
    return key
  }

  for (let i = 0; i < n; i++) {
    prev[i] = i - 1
    next[i] = i + 1
    enqueue(i)
  }
  while (heap.length) {
    const key = pop()
    const i = key % n
    if (candidate(i) !== key) continue // An earlier merge invalidated this pair.
    const j = next[i]!
    const after = next[j]!
    parts[i] = parts[i]! + parts[j]!
    parts[j] = ''
    next[i] = after
    if (after < n) prev[after] = i
    if (prev[i]! >= 0) enqueue(prev[i]!)
    enqueue(i)
  }
  return parts.filter(Boolean)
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
    readonly nano = false,
    readonly muse = false
  ) {
    if (!tokens.length || !merges.length || tokens.length !== types.length || !end.size)
      throw new Error('Incomplete Atomic Engine vocabulary.')
    this.ids = new Map(tokens.map((t, i) => [t, i]))
    this.ranks = new Map(merges.map((m, i) => [m, i]))
    for (const token of muse
      ? museControls
      : nano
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
  static async load(path: string, deepseek = false, nano = false, muse = false) {
    const { metadata, arrays } = await readGgufMetadataFromFile(path, {
      chunkSize: 16 * 1024 * 1024,
      arrayKeys: new Set(['tokens', 'merges', 'token_type'].map((k) => prefix + k)),
    })
    if (
      (muse &&
        (deepseek ||
          nano ||
          metadata['general.architecture'] !== 'muse-glimmer' ||
          Number(metadata[prefix + 'bos_token_id']) !== 200000 ||
          Number(metadata[prefix + 'eos_token_id']) !== 200001 ||
          Number(metadata[prefix + 'eot_token_id']) !== 200008)) ||
      (nano &&
        (deepseek ||
          metadata['general.architecture'] !== 'nemochonk' ||
          Number(metadata[prefix + 'eos_token_id']) !== 2)) ||
      !(
        muse ? ['llama4'] : nano ? ['tekken-num3'] : deepseek ? ['joyai-llm', 'deepseek3'] : ['qwen4']
      ).includes(metadata[prefix + 'pre'] ?? '') ||
      metadata[prefix + 'model'] !== 'gpt2'
    )
      throw new Error('Unsupported Atomic Engine tokenizer.')
    return new QwenTokenizer(
      arrays?.[prefix + 'tokens'] ?? [],
      arrays?.[prefix + 'merges'] ?? [],
      (arrays?.[prefix + 'token_type'] ?? []).map(Number),
      new Set(
        // Muse's EOM separates assistant recipients within one generation.
        (muse ? ['eos', 'eot'] : ['eos', 'eot', 'eom']).flatMap((k) =>
          metadata[prefix + k + '_token_id'] === undefined ? [] : [Number(metadata[prefix + k + '_token_id'])]
        )
      ),
      deepseek,
      nano,
      muse
    )
  }
  control(text: string) {
    const id = this.ids.get(text)
    if (id === undefined || ((this.nano || this.muse) && this.types[id] === 1))
      throw new Error('Missing template token: ' + text)
    return id
  }
  // Preserve the difference between a Tekken control and the same spelling
  // assembled from ordinary bytes. Older text-only vocabularies need no tool IDs.
  nanoControl(id: number) {
    if (this.nano && this.types[id] !== 1 && !this.end.has(id)) return this.tokens[id]
    return undefined
  }
  // Muse needs real message boundaries, including a terminal token when r16
  // sends it. Spelling a control with ordinary byte tokens is still text.
  museControl(id: number) {
    return this.muse && this.types[id] !== 1 ? this.tokens[id] : undefined
  }
  encode(text: string): number[] {
    const out: number[] = []
    for (const piece of this.muse ? (text.match(llama4) ?? []) : pieces(text, this.deepseek, this.nano)) {
      let parts = Array.from(Buffer.from(piece), (b) => alphabet[b]!)
      const whole = this.deepseek || this.muse ? undefined : this.ids.get(parts.join(''))
      if (whole !== undefined && this.types[whole] === 1) {
        out.push(whole)
        continue
      }
      // Match r16's crossover. Short pieces avoid the queue allocation.
      const queued = this.muse && parts.length > 64
      if (queued) parts = mergeLongPiece(parts, this.ranks)
      while (!queued && parts.length > 1) {
        let rank = Infinity,
          pair = '',
          index = -1
        for (let i = 1; i < parts.length; i++) {
          const key = parts[i - 1] + ' ' + parts[i]
          const r = this.ranks.get(key)
          if (r !== undefined && r < rank) {
            rank = r
            pair = key
            index = i - 1
          }
        }
        if (!pair) break
        if (this.muse) {
          // Re-evaluate ranks after the leftmost best merge, even if the pair repeats.
          parts.splice(index, 2, parts[index]! + parts[index + 1]!)
          continue
        }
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
