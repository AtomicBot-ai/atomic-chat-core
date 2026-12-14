// Pack v1.2.16. Weight files stay in place, only the BF16 projection tower needs rewriting.
import { createHash } from 'node:crypto'
import { execFile } from 'node:child_process'
import { mkdir, mkdtemp, open, rename, rm, stat, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { promisify } from 'node:util'
import { nativeLibraryEnv } from '../shared/index.js'
import { readMayaFile, type MayaFile, type Tensor } from './maya-gguf.js'
import { mayaIndex } from './maya-index.js'

const geometry: Record<string, [string, number]> = {
  num_hidden_layers: ['block_count', 32],
  hidden_size: ['embedding_length', 1024],
  num_attention_heads: ['attention.head_count', 16],
  intermediate_size: ['feed_forward_length', 2816],
  patch_size: ['patch_size', 14],
  downsample_ratio: ['projector.scale_factor', 3],
  min_pixels: ['image_min_pixels', 295936],
}
function visionNames() {
  const names: Record<string, string[]> = {
    'aligner.w1.weight': ['mm.1.weight'],
    'aligner.w1.bias': ['mm.1.bias'],
    'aligner.w2.weight': ['mm.2.weight'],
    'aligner.w2.bias': ['mm.2.bias'],
    'vision.norm.weight': ['v.post_ln.weight'],
    'vision.patch_embed.proj.weight': ['v.patch_embd.weight'],
    'vision.patch_embed.proj.bias': ['v.patch_embd.bias'],
  }
  for (let i = 0; i < 32; i++) {
    const p = 'v.blk.' + i + '.',
      q = 'vision.blocks.' + i + '.'
    for (const [to, from] of Object.entries({ 'attn.wo': 'attn_out', 'attn.wqkv': 'attn_qkv' }))
      for (const field of ['.weight', '.bias']) names[q + to + field] = [p + from + field]
    names[q + 'mlp.w1.weight'] = [p + 'ffn_gate.weight', p + 'ffn_up.weight']
    names[q + 'mlp.w2.weight'] = [p + 'ffn_down.weight']
    names[q + 'norm1.weight'] = [p + 'ln1.weight']
    names[q + 'norm2.weight'] = [p + 'ln2.weight']
  }
  names.image_start = ['v.token_embd.img_start']
  names.image_newline = ['v.image_newline']
  names.image_end = ['v.token_embd.img_end']
  return names
}

async function tower(src: MayaFile, dir: string, index: ReturnType<typeof mayaIndex>, signal: AbortSignal) {
  if (src.meta['general.architecture'] !== 'clip' || src.meta['clip.projector_type'] !== 'deepseek41v')
    throw new Error('Expected DeepSeek V4.1 mmproj.')
  for (const [k, [key, n]] of Object.entries(geometry)) {
    if (Number(src.meta['clip.vision.' + key]) !== n) throw new Error('Invalid mmproj ' + key)
    index.config['vision.' + k] = String(n)
  }
  Object.assign(index.config, {
    'vision.rope_theta': '10000',
    'vision.max_image_tokens': '1024',
    'image_token_id': '129264',
  })
  const file = index.files.push('vision.bin') - 1
  const byName = new Map(src.tensors.map((t) => [t.name, t]))
  const names = visionNames()
  const order = Object.keys(names)
  const input = await open(src.path, 'r')
  try {
    const output = await open(join(dir, 'vision.bin'), 'wx')
    try {
      const data = Buffer.alloc(4 * 1024 * 1024)
      let pos = 0
      for (const name of [...order.slice(0, -3).sort(), ...order.slice(-3)]) {
        const offset = pos
        let shape: number[] = []
        for (const part of names[name]!) {
          const t = byName.get(part)
          if (!t || !['BF16', 'F32'].includes(t.dtype)) throw new Error('Invalid mmproj tensor ' + part)
          if (shape.length) shape[0]! += t.shape[0]!
          else shape = t.shape.slice()
          for (let i = 0; i < t.bytes; i += data.length) {
            signal.throwIfAborted()
            const n = Math.min(data.length, t.bytes - i)
            if ((await input.read(data, 0, n, t.offset + i)).bytesRead !== n)
              throw new Error('Truncated mmproj.')
            if (t.dtype === 'F32') {
              for (let j = 0; j < n; j += 4) {
                if (data.readUInt16LE(j)) throw new Error('Lossy mmproj conversion: ' + part)
                data.writeUInt16LE(data.readUInt16LE(j + 2), j / 2)
              }
            }
            const bytes = t.dtype === 'F32' ? n / 2 : n
            await output.writeFile(data.subarray(0, bytes))
            pos += bytes
          }
        }
        const bytes = pos - offset
        if (name === 'vision.patch_embed.proj.weight') shape = [shape[0]!, bytes / 2 / shape[0]!]
        index.tensors.push({ file, t: { name, dtype: 'BF16', shape, bytes, offset } })
        const padding = (256 - (pos % 256)) % 256
        if (padding) await output.writeFile(Buffer.alloc(padding))
        pos += padding
      }
    } finally {
      await output.close()
    }
  } finally {
    await input.close()
  }
}
export interface MayaInputs {
  weights: string[]
  engram: string[]
  dspark?: string
  mmproj?: string
}

function row({ file, t }: { file: number; t: Tensor }) {
  return ['t', t.name, t.dtype, file, t.offset, t.bytes, ...t.shape].join(' ')
}

export async function prepareMayaPack(
  inputs: MayaInputs,
  root: string,
  exe: string,
  version: string,
  platform: NodeJS.Platform,
  env: NodeJS.ProcessEnv,
  signal: AbortSignal
) {
  const paths = [
    ...inputs.weights,
    ...inputs.engram,
    ...(inputs.dspark ? [inputs.dspark] : []),
    ...(inputs.mmproj ? [inputs.mmproj] : []),
  ]
  const hash = createHash('sha256').update(JSON.stringify([1, version, inputs]))
  for (const p of paths) {
    if (/[\r\n\0]/.test(p) || Buffer.byteLength(resolve(p)) > 4095) throw new Error('Unsupported Maya path.')
    const s = await stat(p, { bigint: true })
    hash.update([s.dev, s.ino, s.ctimeNs, s.mtimeNs, s.size].join(':') + ';')
  }
  const dir = join(root, hash.digest('hex'))
  const check = async (cwd: string) => {
    const libs = await nativeLibraryEnv(exe, platform, env)
    await promisify(execFile)(exe, ['--pack', '.', '--pack-info'], {
      cwd,
      env: libs,
      signal,
      timeout: 60000,
      windowsHide: true,
    })
  }
  if (
    await stat(join(dir, 'tensors.txt')).then(
      (s) => s.isFile(),
      () => false
    )
  ) {
    await check(dir)
    return dir
  }
  await mkdir(root, { recursive: true })
  const tmp = await mkdtemp(join(root, '.prepare-'))
  try {
    const read = async (paths: string[]) => {
      const files: MayaFile[] = []
      for (const p of paths) files.push(await readMayaFile(resolve(p), signal))
      return files
    }
    const index = mayaIndex(
      await read(inputs.weights),
      await read(inputs.engram),
      inputs.dspark ? await readMayaFile(resolve(inputs.dspark), signal) : undefined
    )
    if (inputs.mmproj) await tower(await readMayaFile(inputs.mmproj, signal), tmp, index, signal)
    const config = Object.entries(index.config).map(([k, v]) => k + ' ' + v)
    const files = index.files.map((p, i) => 'file ' + i + ' ' + p)
    await writeFile(join(tmp, 'ds4.txt'), [...config, 'format gguf', 'model_dir .', ''].join('\n'), {
      signal,
    })
    await writeFile(join(tmp, 'tensors.txt'), [...files, ...index.tensors.map(row), ''].join('\n'), {
      signal,
    })
    await writeFile(join(tmp, 'engram.bin'), index.engram, { signal })
    await check(tmp)
    signal.throwIfAborted()
    await rename(tmp, dir)
    return dir
  } catch (e) {
    await rm(tmp, { recursive: true, force: true })
    throw e
  }
}
