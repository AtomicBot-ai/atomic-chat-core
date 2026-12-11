import { open } from 'node:fs/promises'
import { posix } from 'node:path'
import type { SplashFamily, SplashFileInput } from '../../contracts/index.js'
import { readGgufTensorSummaryChunked } from '../../models/index.js'

interface Input {
  entry: SplashFileInput
  path: string
}

// These signatures identify the published 1.8 drafts. Unknown signatures are left to Splash.
const drafts: ReadonlyArray<[SplashFamily, number, number, number, number[]]> = [
  ['Flint', 2048, 32, 150019, [5, 15, 26, 36, 46]],
  ['Inkling-2-Mini', 2304, 32, 200056, [5, 23, 41, 48]],
  ['Qwen3.5-122B-A10B', 3072, 32, 248077, [1, 7, 14, 20, 26, 32, 39, 45]],
  ['Qwen3.6-35B-A3B', 2048, 32, 248077, [1, 6, 11, 16, 22, 27, 32, 37]],
  ['Qwen3.8-27B', 5120, 32, 248070, [5, 19, 33, 47, 61]],
  ['Qwen3.8-Flash-Next', 2560, 32, 248077, [5, 15, 25, 35, 45]],
  ['Qwen4-35B-A3B', 2048, 16, 248077, [19, 23, 27, 31, 35]],
]

async function jsonMetadata(input: Input): Promise<unknown> {
  const maxBytes = 8 * 1024 * 1024
  if (input.entry.size > maxBytes) return
  const file = await open(input.path, 'r').catch(() => undefined)
  if (!file) return
  try {
    const bytes = Buffer.allocUnsafe(input.entry.size + 1)
    const { bytesRead } = await file.read(bytes, 0, bytes.length, 0)
    if (bytesRead === input.entry.size) return JSON.parse(bytes.toString('utf8', 0, bytesRead)) as unknown
  } catch {
    // The pinned loader will diagnose malformed or unrecognized config files.
  } finally {
    await file.close()
  }
}

function draftFamily(value: unknown) {
  const meta = value as
    | {
        hidden_size?: unknown
        num_attention_heads?: unknown
        dflash_config?: { mask_token_id?: unknown; target_layer_ids?: unknown }
      }
    | undefined
  return drafts.find(
    ([, width, heads, mask, layers]) =>
      width === meta?.hidden_size &&
      heads === meta.num_attention_heads &&
      mask === meta.dflash_config?.mask_token_id &&
      JSON.stringify(meta.dflash_config?.target_layer_ids) === JSON.stringify(layers)
  )?.[0]
}

function missingShard(raw: unknown, index: SplashFileInput, declared: SplashFileInput[]) {
  const map = (raw as { weight_map?: unknown } | undefined)?.weight_map
  if (!map || typeof map !== 'object' || Array.isArray(map)) return
  const expected = new Set(
    declared
      .filter(({ group, role }) => group === index.group && (role === 'weight' || role === 'vision_weight'))
      .map(({ relative_path }) => relative_path)
  )
  for (const shard of new Set(Object.values(map))) {
    if (
      typeof shard !== 'string' ||
      /[\\:]/.test(shard) ||
      !shard.endsWith('.safetensors') ||
      shard.split('/').some((part) => !part || part === '.' || part === '..')
    )
      return 'The safetensors index has an invalid shard path.'
    const path = posix.join(posix.dirname(index.relative_path), shard)
    if (!expected.has(path)) return `The selected files omit shard ${path} from the safetensors index.`
  }
}

/** Read bounded local metadata. Unknown layouts still need checks from the engine. */
export async function inspectSplashHeaders(
  inputs: Input[],
  family?: SplashFamily,
  declared = inputs.map(({ entry }) => entry)
): Promise<string[]> {
  const reasons = new Set<string>()
  for (const input of inputs) {
    const { entry, path } = input
    if (family && entry.group === 'draft' && entry.relative_path === 'config.json') {
      const identified = draftFamily(await jsonMetadata(input))
      if (identified && identified !== family) reasons.add(`The selected draft belongs to ${identified}.`)
    }
    if (entry.role === 'index' && entry.relative_path.endsWith('.safetensors.index.json')) {
      const issue = missingShard(await jsonMetadata(input), entry, declared)
      if (issue) reasons.add(issue)
    }
    if (!entry.relative_path.endsWith('.gguf') || !['weight', 'projector'].includes(entry.role)) continue
    const handle = await open(path, 'r').catch(() => undefined)
    if (!handle) continue
    try {
      const header = await readGgufTensorSummaryChunked(
        async (length) => {
          const buffer = Buffer.allocUnsafe(length)
          const { bytesRead } = await handle.read(buffer, 0, length, 0)
          return buffer.subarray(0, bytesRead)
        },
        { fileSize: entry.size, chunkSize: 64 * 1024, maxBytes: 16 * 1024 * 1024, growth: 'doubling' }
      )
      if (header.types.some(({ type }) => type === 143))
        reasons.add('The local GGUF contains unsupported PTQ1_0 tensors.')
      const architecture = header.metadata['general.architecture']
      if (entry.role === 'projector') {
        const projector =
          header.metadata['clip.projector_type'] ?? header.metadata['clip.vision.projector_type']
        const inkling = projector === 'inkling2v' && (family === undefined || family === 'Inkling-2-Mini')
        const qwen =
          projector === 'qwen3vl_merger' &&
          family !== 'Inkling-2-Mini' &&
          family !== 'Flint' &&
          header.metadata['clip.use_gelu'] === 'true'
        if (architecture !== 'clip' || !(inkling || qwen))
          reasons.add('The selected GGUF does not contain a compatible vision projector.')
      }
      if (entry.role === 'weight' && architecture === 'clip')
        reasons.add('A GGUF projector cannot be used as the model weights.')
    } catch {
      // Sparse or large metadata is not evidence that the underlying weights are incompatible.
    } finally {
      await handle.close()
    }
  }
  return [...reasons]
}
