// GGUF indices for Project Maya v1.2.16. Mapping tables derived from tools/ds4 (see MAYA-LICENSE).
import { open } from 'node:fs/promises'
import {
  GgufNeedMoreData,
  readGgufMetadata,
  readGgufTensorSummary,
  type GgufTensorInfo,
} from '../../models/index.js'
import layout from './maya-layout.json' with { type: 'json' }

export interface Tensor {
  name: string
  dtype: string
  offset: number
  bytes: number
  shape: number[]
}
export interface MayaFile {
  path: string
  meta: Record<string, string>
  tensors: Tensor[]
}

const arrays = new Set([
  'dflash.target_layers',
  ...[
    'attention.compress_ratios',
    'swiglu_clamp_exp',
    'ple.layers',
    'ple.head_offsets',
    'ple.head_vocab_sizes',
    'ple.layer_multipliers',
    'engram.num_embeddings',
    ...Object.values(layout.HASH_TENSORS),
    ...layout.NEWER_KEYS.flat(),
    ...Object.values(layout.geometry),
  ].map((k) => 'deepseek41.' + k),
])

export async function readMayaFile(path: string, signal?: AbortSignal): Promise<MayaFile> {
  const file = await open(path, 'r')
  try {
    const size = (await file.stat()).size
    for (let n = 65536; ; n *= 2) {
      signal?.throwIfAborted()
      const buf = Buffer.alloc(Math.min(n, size))
      const { bytesRead } = await file.read(buf, 0, buf.length, 0)
      const prefix = buf.subarray(0, bytesRead)
      const infos: GgufTensorInfo[] = []
      let summary
      try {
        summary = readGgufTensorSummary(prefix, { tensors: infos, fileSize: size })
      } catch (e) {
        if (e instanceof GgufNeedMoreData && n < size && n < 64 * 1024 * 1024) continue
        throw e
      }
      const meta = summary.metadata
      const captured = readGgufMetadata(prefix, arrays).arrays!
      for (const [key, values] of Object.entries(captured)) meta[key] = values.join(',')
      const tensors: Tensor[] = []
      let end = summary.dataOffset
      if (end > size) throw new Error('Truncated Maya GGUF header.')
      for (const t of infos.sort((a, b) => a.offset - b.offset)) {
        const hash = Object.hasOwn(layout.HASH_TENSORS, t.name)
          ? layout.HASH_TENSORS[t.name as keyof typeof layout.HASH_TENSORS]
          : undefined
        const format = hash
          ? t.type === 26
            ? ['I32', 1, 4]
            : t.type === 27
              ? ['I64', 1, 8]
              : undefined
          : layout.TYPES[String(t.type) as keyof typeof layout.TYPES]
        if (!format) throw new Error('Unsupported Maya tensor type ' + t.type + ' for ' + t.name)
        const [dtype, block, width] = format as [string, number, number]
        const offset = summary.dataOffset + t.offset
        const count = t.dimensions.reduce((a, b) => a * b, 1)
        const bytes = (count / block) * width
        if (
          !count ||
          t.dimensions[0]! % block ||
          t.offset % summary.alignment ||
          offset < end ||
          !Number.isSafeInteger(offset + bytes) ||
          offset + bytes > size
        )
          throw new Error('Invalid tensor range for ' + t.name)
        end = offset + bytes
        if (hash) {
          if (count > 1_000_000) throw new Error('Engram table exceeds metadata limit.')
          const data = Buffer.alloc(bytes)
          if ((await file.read(data, 0, bytes, offset)).bytesRead !== bytes)
            throw new Error('Truncated Engram table.')
          meta['deepseek41.' + hash] ??= Array.from({ length: count }, (_, i) =>
            width === 4 ? data.readInt32LE(i * 4) : data.readBigInt64LE(i * 8)
          ).join(',')
        } else tensors.push({ name: t.name, dtype, offset, bytes, shape: t.dimensions.reverse() })
      }
      return { path, meta, tensors }
    }
  } finally {
    await file.close()
  }
}
