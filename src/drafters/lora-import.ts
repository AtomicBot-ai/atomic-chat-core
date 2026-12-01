import { open } from 'node:fs/promises'
import { basename } from 'node:path'
import type { AtomicModelCatalog } from '../client/index.js'
import { AtomicCoreError } from '../contracts/index.js'
import { readGgufTensorSummaryChunked } from '../models/index.js'
import { repoId } from './catalog.js'
import { hasLoraTensors, type LoraMode } from './lora-catalog.js'

export interface LoraImportModel {
  mode: LoraMode
  model: string
}

interface MediaFile {
  repo: string
  filename: string
  bytes: number
  field?: string
}

/** Use the transformer's quant and the required companions of the default generation workflow. */
export function installedMediaBases(
  catalog: Pick<AtomicModelCatalog, 'models'>,
  files: { relativePath: string; bytes: number }[]
): LoraImportModel[] {
  const sizes = new Map(files.map((file) => [file.relativePath, file.bytes]))
  const models: LoraImportModel[] = []
  for (const { kind, definition } of Object.values(catalog.models)) {
    const { id, modality, vae, audio_vae, text_encoders } = definition
    if (kind !== 'diffusion' || typeof id !== 'string' || (modality !== 'image' && modality !== 'video'))
      continue
    const transformer = definition.transformer as { quants?: (MediaFile & { id: string })[] } | undefined
    const companions = [vae, audio_vae, ...(Array.isArray(text_encoders) ? text_encoders : [])].filter(
      Boolean
    ) as MediaFile[]
    if (
      !companions.every(
        (f) =>
          f.field === 'llm_vision' ||
          sizes.get('shared/' + f.repo.replaceAll('/', '--') + '/' + basename(f.filename)) === f.bytes
      )
    )
      continue
    for (const q of transformer?.quants ?? []) {
      if (sizes.get(id + '/' + basename(q.filename)) === q.bytes)
        models.push({ mode: modality, model: id + ':' + q.id })
    }
  }
  return models
}

function baseRepo(value: unknown) {
  if (typeof value !== 'string') return
  const repo = value.replace(/^https:\/\/huggingface\.co\//i, '').replace(/\/$/, '')
  return repoId(repo) ? repo : undefined
}

const corrupt = () =>
  new AtomicCoreError('MODEL_FILE_CORRUPT', 'The file does not contain complete, supported LoRA weights.')

export async function inspectAdapter(path: string, mode: LoraMode) {
  const handle = await open(path, 'r')
  try {
    const { size } = await handle.stat()
    const prefix = async (count: number) => {
      const buffer = Buffer.alloc(Math.min(size, count))
      const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0)
      return buffer.subarray(0, bytesRead)
    }
    if (mode === 'chat') {
      const info = await readGgufTensorSummaryChunked(prefix, {
        fileSize: size,
        chunkSize: 65536,
        growth: 'doubling',
      })
      if (
        info.metadata['general.type'] !== 'adapter' ||
        info.metadata['adapter.type'] !== 'lora' ||
        !info.tensorCount ||
        info.dataOffset >= size ||
        info.types.some(
          (t) =>
            !t.bytes ||
            t.elements !== t.sizedElements ||
            (t.type === 0 && t.bytes < 4 * t.elements) ||
            (t.type === 1 && t.bytes < 2 * t.elements)
        )
      )
        throw corrupt()
      return baseRepo(info.metadata['general.base_model.0.repo_url'])
    }
    const first = await prefix(8)
    if (first.length !== 8) throw corrupt()
    const length = Number(first.readBigUInt64LE())
    if (length <= 0 || length > 8 * 1024 * 1024 || length + 8 >= size) throw corrupt()
    const header = JSON.parse((await prefix(length + 8)).subarray(8).toString('utf8'))
    if (!hasLoraTensors(header)) throw corrupt()
    const tensors = Object.entries(header).filter(([key]) => key !== '__metadata__')
    const ranges = tensors
      .map(([, value]) => {
        const tensor = value as { data_offsets?: unknown; shape?: unknown; dtype?: unknown }
        const offsets = tensor?.data_offsets
        if (
          !Array.isArray(tensor?.shape) ||
          !tensor.shape.every((dim) => Number.isSafeInteger(dim) && dim >= 0) ||
          typeof tensor.dtype !== 'string' ||
          !Array.isArray(offsets) ||
          offsets.length !== 2 ||
          !offsets.every(Number.isSafeInteger) ||
          offsets[0] < 0 ||
          offsets[1] < offsets[0]
        )
          throw corrupt()
        return offsets as [number, number]
      })
      .sort((a, b) => a[0] - b[0] || a[1] - b[1])
    let end = 0
    for (const [start, next] of ranges) {
      if (start !== end) throw corrupt()
      end = next
    }
    if (end !== size - length - 8) throw corrupt()
    return baseRepo(header.__metadata__?.['modelspec.base_model'] ?? header.__metadata__?.ss_sd_model_name)
  } catch (e) {
    if (e instanceof Error && 'code' in e) throw e
    throw corrupt()
  } finally {
    await handle.close()
  }
}
