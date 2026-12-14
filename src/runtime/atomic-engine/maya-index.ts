// The text and Engram ABI of Project Maya v1.2.16 (tools/ds4/pack_gguf.py).
import layout from './maya-layout.json' with { type: 'json' }
import type { MayaFile, Tensor } from './maya-gguf.js'

type Values = Record<string, string>
function requireValid(value: unknown, what: string): asserts value {
  if (!value) throw new Error('Invalid Maya pack: ' + what)
}
function values(s?: string) {
  return s ? s.split(',') : []
}
function numeric(s?: string) {
  return values(s).map(Number)
}
function engram(meta: Values, vocab: number) {
  const layers = numeric(meta['engram.layers'] || meta['ple.layers'])
  const n = Number(meta['engram.max_ngram_size'] ?? meta['ple.ngram_size'])
  const heads = Number(meta['engram.head_count'] ?? meta['ple.heads_per_ngram'])
  const dim = Number(meta['engram.head_dim'] ?? meta.embedding_length_per_layer_input)
  const map = numeric(meta['engram.token_map'])
  const pad = map[Number(meta['engram.pad_token_id'])]
  const mul = values(meta['engram.multipliers'] ?? meta['ple.layer_multipliers'])
  const primes = values(meta['engram.primes'] ?? meta['ple.head_vocab_sizes'])
  const offsets = values(meta['engram.offsets'] ?? meta['ple.head_offsets'])
  const cols = (n - 1) * heads
  requireValid(
    layers.length &&
      n > 1 &&
      heads > 0 &&
      dim > 0 &&
      pad !== undefined &&
      mul.length === layers.length * n &&
      primes.length === layers.length * cols &&
      offsets.length === primes.length,
    'Engram dimensions'
  )
  let rows = numeric(meta['engram.num_embeddings'])
  if (!meta['engram.layers']) {
    rows = layers.map((_, i) => {
      const start = i * cols,
        last = start + cols - 1,
        base = BigInt(offsets[start]!)
      for (let j = start; j <= last; j++) offsets[j] = String(BigInt(offsets[j]!) - base)
      return Number(offsets[last]) + Number(primes[last])
    })
    meta['engram.layers'] = layers.join(',')
  }
  const bytes = Buffer.alloc(28 + 4 * vocab + 8 * (mul.length + primes.length + offsets.length))
  bytes.write('DSE1')
  let at = 4
  for (const x of [vocab, layers.length, n, heads, dim, pad]) at = bytes.writeInt32LE(x, at)
  for (let i = 0; i < vocab; i++) at = bytes.writeInt32LE(map[i] ?? 0, at)
  for (const x of [...mul, ...primes, ...offsets]) at = bytes.writeBigInt64LE(BigInt(x), at)
  return { bytes, layers, rows }
}

function mapTensor(t: Tensor, draft: boolean, config: Values): Tensor[] {
  const layer = /^blk\.(\d+)\.(.+)$/.exec(t.name)
  const names: Values = draft ? layout.SPECIAL : layout.GLOBAL
  let name = Object.hasOwn(names, t.name) ? names[t.name] : undefined
  if (layer) {
    const key = layer[2]!
    requireValid(
      Number(layer[1]) < (draft ? 3 : Number(config.num_hidden_layers)) &&
        Object.hasOwn(layout.LAYER, key) &&
        (!draft || layout.BLOCK_TENSORS.includes(key)),
      t.name
    )
    name = (draft ? 'mtp.' : 'layers.') + layer[1] + '.' + layout.LAYER[key as keyof typeof layout.LAYER]
  }
  requireValid(name, t.name)
  const groups = name.endsWith('.attn.wo_a.slice'),
    experts = name.includes('.ffn.experts.')
  if (!groups && !experts) return [{ ...t, name }]
  const n = Number(
    groups ? config.o_groups : draft ? config.dspark_n_routed_experts : config.n_routed_experts
  )
  requireValid(
    n > 0 &&
      n <= 4096 &&
      !(t.bytes % n) &&
      ((groups && t.shape.length === 2 && !(t.shape[0]! % n)) ||
        (t.shape.length === 3 && t.shape[0] === n)) &&
      (!draft || !experts || t.dtype === 'MXFP4'),
    t.name + ' geometry'
  )
  const shape = t.shape.length === 2 ? [t.shape[0]! / n, t.shape[1]!] : t.shape.slice(1)
  const bytes = t.bytes / n
  return Array.from({ length: n }, (_, i) => ({
    ...t,
    name: (groups ? name + '.' + i : name.replace(/\.w([123])$/, '.' + i + '.w$1')) + '.weight',
    offset: t.offset + i * bytes,
    bytes,
    shape,
  }))
}

function drafter(file: MayaFile, config: Values) {
  const m = file.meta
  const names = new Set(file.tensors.map((t) => t.name))
  requireValid(
    m['general.architecture'] === 'dflash' &&
      m['dflash.block_count'] === '3' &&
      m['dflash.target_layers'] === '37,38,39' &&
      m['dflash.hyper_connection.single_pass'] === 'true' &&
      file.tensors.every((t) => ['F32', 'BF16', 'MXFP4'].includes(t.dtype)) &&
      Object.keys(layout.SPECIAL).every((k) => names.has(k)) &&
      [0, 1, 2].every((i) => layout.BLOCK_TENSORS.every((k) => names.has('blk.' + i + '.' + k))),
    'DSpark architecture or tensors'
  )
  const rank = file.tensors.find((t) => t.name === 'markov_w1.weight')!.shape.at(-1)
  for (const [key, val] of Object.entries({
    block_size: m['dflash.block_size'],
    noise_token_id: m['tokenizer.ggml.mask_token_id'],
    markov_rank: String(rank),
    n_routed_experts: m['dflash.expert_count'],
    num_experts_per_tok: m['dflash.expert_used_count'],
    target_layer_ids: m['dflash.target_layers'],
  })) {
    const old = config['dspark_' + key]
    requireValid(
      val && numeric(val).every((v) => v > 0) && (!old || old === '0' || old === val),
      'DSpark ' + key
    )
    config['dspark_' + key] = val
  }
  requireValid(
    Number(config.dspark_noise_token_id) < Number(config.vocab_size) &&
      Number(config.dspark_num_experts_per_tok) <= Number(config.dspark_n_routed_experts),
    'DSpark geometry'
  )
}

export function mayaIndex(shards: MayaFile[], side: MayaFile[], draft?: MayaFile) {
  const first = shards[0]?.meta
  requireValid(first?.['general.architecture'] === 'deepseek41', 'architecture')
  const split = Number(first['split.count'] ?? 1)
  requireValid(
    (split === shards.length || split === shards.length + side.length) &&
      shards.every(
        (f, i) => Number(f.meta['split.no'] ?? 0) === i && Number(f.meta['split.count'] ?? 1) === split
      ),
    'shard set'
  )
  const meta: Values = Object.create(null)
  for (const f of [...shards, ...side]) {
    for (const [k, v] of Object.entries(f.meta)) {
      const key = k.replace(/^deepseek41(-engram)?\./, '')
      if (key !== k && (meta[key] === undefined || key.startsWith('engram.') || key.startsWith('ple.')))
        meta[key] = v
    }
  }
  for (const [from, to] of layout.NEWER_KEYS) if (meta[from!] !== undefined) meta[to!] ??= meta[from!]!
  const vocab = shards.flatMap((f) => f.tensors).find((t) => t.name === 'token_embd.weight')?.shape[0]
  requireValid(vocab && vocab <= 1_000_000, 'vocabulary')
  const { bytes, layers, rows } = engram(meta, vocab)
  const clamp = numeric(meta.swiglu_clamp_exp)
  requireValid(
    clamp.every((v) => v === clamp[0]),
    'varying SwiGLU clamp'
  )
  const config: Values = {
    vocab_size: String(vocab),
    num_hidden_layers: meta.block_count!,
    eos_token_id: first['tokenizer.ggml.eos_token_id'] ?? '1',
    swiglu_limit: String(clamp[0] ?? 0),
    compress_ratios: meta['attention.compress_ratios']!,
  }
  for (const [name, key] of Object.entries(layout.geometry)) {
    const value = meta[key] ?? (name.startsWith('dspark_') ? (name.endsWith('_ids') ? '' : '0') : undefined)
    if (value !== undefined) config[name] = value
  }
  if (draft) drafter(draft, config)
  requireValid(
    Object.values(config).every((s) => typeof s === 'string' && numeric(s).every(Number.isFinite)),
    'geometry'
  )
  const files = [...shards, ...side, ...(draft ? [draft] : [])]
  const index = new Map<string, { t: Tensor; file: number }>()
  for (const [file, f] of files.entries()) {
    const accessory = side.includes(f)
    for (const t of f.tensors) {
      let parts = [t]
      if (t.name === 'per_layer_token_embd.weight') {
        requireValid(
          rows.length === layers.length &&
            t.shape.length === 2 &&
            rows.reduce((a, b) => a + b, 0) === t.shape[0],
          'PLE rows'
        )
        let offset = t.offset
        parts = rows.map((n, i) => {
          const bytes = (t.bytes / t.shape[0]!) * n
          const part = {
            ...t,
            name: 'blk.' + layers[i] + '.engram_embd.weight',
            offset,
            bytes,
            shape: [n, t.shape[1]!],
          }
          offset += bytes
          return part
        })
      }
      for (const part of parts) {
        if (accessory && !/^blk\.\d+\.engram_/.test(part.name)) continue
        for (const entry of mapTensor(part, f === draft, config)) {
          const existing = index.get(entry.name)
          if (accessory && existing && !entry.name.endsWith('engram.embed.weight')) continue
          if (
            accessory &&
            entry.name.endsWith('engram.gate.weight') &&
            index.has(entry.name.replace('gate.weight', 'q_weight'))
          )
            continue
          requireValid(
            !existing ||
              (accessory &&
                existing.file < shards.length &&
                String(existing.t.shape) === String(entry.shape)),
            'duplicate ' + entry.name
          )
          index.set(entry.name, { t: entry, file })
        }
      }
    }
  }
  for (const layer of layers) {
    const has = (k: string) => index.has('layers.' + layer + '.engram.' + k)
    requireValid(
      has('embed.weight') &&
        has('wkv.weight') &&
        (has('gate.weight') || (has('q_weight') && has('k_weight'))),
      'Engram layer ' + layer
    )
  }
  return { config, files: files.map((f) => f.path), engram: bytes, tensors: [...index.values()] }
}
