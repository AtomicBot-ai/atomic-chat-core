import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { invalidRequest } from '../shared/index.js'

// DeepSeek's 14px patches, 3x3 merge, row separators and two span markers.
function grid(w: number, h: number) {
  const scale = Math.max(1, 544 / Math.sqrt(w * h))
  w = Math.max(1, Math.floor(w * scale))
  h = Math.max(1, Math.floor(h * scale))
  let x = Math.ceil(w / 14) * 14,
    y = Math.ceil(h / 14) * 14
  const tokens = () => Math.ceil(y / 42) * (Math.ceil(x / 42) + 1) + 2
  if (tokens() > 1024) {
    const r = h / w,
      cols = Math.sqrt(1022 / r + 0.25) - 0.5,
      rows = cols * r
    if (cols < 1) {
      x = 42
      y = 511 * 42
    } else if (rows < 1) {
      y = 42
      x = 1021 * 42
    } else {
      const ratio = Math.min((Math.floor(cols) * 42) / w, (Math.floor(rows) * 42) / h)
      x = Math.floor((w * ratio) / 14) * 14
      y = Math.floor((h * ratio) / 14) * 14
    }
  }
  if (!x || !y || tokens() > 1024) throw invalidRequest('Invalid image dimensions.', 'messages')
  return { x, y, tokens: tokens() }
}

function picture(input: Buffer, start: number) {
  const w = input.readUInt32LE(),
    h = input.readUInt32LE(4)
  if (!w || !h || input.length !== 8 + w * h * 3) throw new Error('Invalid RGB data.')
  const { x, y, tokens } = grid(w, h)
  const out = Buffer.alloc(16 + 3 * x * y, 127)
  out.writeBigInt64LE(BigInt(start))
  out.writeUInt32LE(x, 8)
  out.writeUInt32LE(y, 12)
  const scale = Math.min(x / w, y / h),
    width = Math.max(1, Math.round(w * scale)),
    height = Math.max(1, Math.round(h * scale))
  const left = Math.round((x - width) / 2),
    top = Math.round((y - height) / 2)
  for (let j = 0; j < height; j++) {
    const v = Math.max(0, ((j + 0.5) * h) / height - 0.5),
      iy = Math.floor(v),
      fy = v - iy
    for (let i = 0; i < width; i++) {
      const u = Math.max(0, ((i + 0.5) * w) / width - 0.5),
        ix = Math.floor(u),
        fx = u - ix
      const a = 8 + 3 * (iy * w + ix),
        b = ix + 1 < w ? a + 3 : a,
        d = iy + 1 < h ? w * 3 : 0
      for (let k = 0; k < 3; k++) {
        const upper = input[a + k]! * (1 - fx) + input[b + k]! * fx
        const lower = input[a + d + k]! * (1 - fx) + input[b + d + k]! * fx
        out[16 + 3 * ((j + top) * x + i + left) + k] = Math.round(upper * (1 - fy) + lower * fy)
      }
    }
  }
  return { out, tokens }
}

export interface MayaWorker {
  exe: string
  env: NodeJS.ProcessEnv
  cwd: string
  dspark: boolean
  vision: boolean
  log?: (message: string) => void
}
function decode(worker: MayaWorker, data: Buffer, signal: AbortSignal) {
  return new Promise<Buffer>((resolve, reject) => {
    const child = spawn(worker.exe, ['--atomic-decode-image'], {
      cwd: worker.cwd,
      env: worker.env,
      windowsHide: true,
      signal,
      stdio: 'pipe',
    })
    const chunks: Buffer[] = []
    let length = 0
    child.stderr.resume()
    child.once('error', reject)
    child.stdin.on('error', () => child.kill())
    child.stdout.on('data', (b: Buffer) => {
      length += b.length
      if (length > 72000008) child.kill()
      else chunks.push(b)
    })
    child.once('close', (code) =>
      code === 0 && length >= 8
        ? resolve(Buffer.concat(chunks))
        : reject(invalidRequest('Could not decode PNG or JPEG.', 'messages'))
    )
    child.stdin.end(data)
  })
}

export async function mayaPictures(
  worker: MayaWorker,
  ids: number[],
  images: { base64: string; mime: string }[],
  context: number,
  signal: AbortSignal
) {
  if (images.length > 8) throw invalidRequest('At most eight images per request.', 'messages')
  const header = Buffer.alloc(8)
  header.write('DSI1')
  header.writeInt32LE(images.length, 4)
  const parts = [header]
  let from = 0
  for (const image of images) {
    const i = ids.indexOf(129264, from)
    if (i === -1 || !['image/png', 'image/jpeg'].includes(image.mime) || image.base64.length > 22369624)
      throw invalidRequest('Expected a PNG or JPEG up to 16 MiB.', 'messages')
    const { out, tokens } = picture(await decode(worker, Buffer.from(image.base64, 'base64'), signal), i)
    ids.splice(i, 1, ...Array<number>(tokens).fill(129264))
    from = i + tokens
    parts.push(out)
  }
  if (ids.length >= context) return
  const file = randomUUID() + '.dsi'
  const cleanup = () => rm(join(worker.cwd, file), { force: true })
  try {
    await writeFile(join(worker.cwd, file), Buffer.concat(parts), { signal, flag: 'wx', mode: 0o600 })
  } catch (e) {
    await cleanup()
    throw e
  }
  return { file, cleanup }
}
