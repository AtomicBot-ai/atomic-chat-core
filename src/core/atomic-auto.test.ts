import { createHash } from 'node:crypto'
import {
  link,
  lstat,
  mkdir,
  readFile,
  readdir,
  rename,
  stat,
  symlink,
  utimes,
  writeFile,
} from 'node:fs/promises'
import { basename, dirname, join } from 'node:path'
import { expect, it, vi } from 'vitest'
import { makeTmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import { Downloader, sha256File } from '../downloads/index.js'
import { ModelRegistry } from '../models/index.js'
import {
  r2AdditionalWeights,
  r2ModelId,
  r2Uncensored,
  type AtomicFilePin,
  type AtomicQuant,
  type AtomicVariant,
} from '../engine-builds/index.js'
import { prepareAtomicAuto, prepareDeepSeekR2 } from './atomic-auto.js'
import { r2Profile } from './r2-profile.js'

const pin = (s: string) => ({ size: s.length, sha256: createHash('sha256').update(s).digest('hex') })
const nano: AtomicQuant = {
  model_id: 'Lab/Nano',
  model_repo: 'AtomicChat/NemoChonk-Nano-95B-A7B-GGUF',
  runtime: 'nemochonk',
  context_length: 1048576,
  mtp: false,
  reasoning: true,
  tools: false,
  weights: [pin('weights')],
  dflash2: { ...pin('draft'), revision: '2c976a2ae843a4847bb681f62ece2e378c495f6e' },
}

async function setup(muse = false) {
  const data = await makeTmpDataFolder()
  const registry = new ModelRegistry(data.layout, 'atomic-engine')
  const quant: AtomicQuant = muse
    ? {
        ...nano,
        runtime: 'muse-glimmer',
        model_repo: 'AtomicChat/Muse-Glimmer-1.5-30B-GGUF',
        model_id: 'Lab/Muse',
        context_length: 4096,
        reasoning: false,
        dflash2: { ...pin('draft'), revision: '619390072127e77440c743b493326064e7d00146' },
      }
    : nano
  const variant: AtomicVariant = {
    target: 'linux-x86_64-cuda13',
    engine: { ...pin('engine'), name: 'engine' },
    executable: 'engine',
    gpu_architectures: ['sm_89'],
    args: [],
    mtp_args: [],
    quants: [quant],
  }
  if (muse) {
    const files = ['selector.bin', 'muse-rep.bin'].map((name) => ({ ...pin(name), name }))
    variant.muse_assets = {
      repo: quant.model_repo,
      revision: '2c196a1998a5cc4555840d64655386d1014014ea',
      files,
    }
    await mkdir(join(data.root, 'muse-assets'))
    for (const f of files) await writeFile(join(data.root, 'muse-assets', f.name), f.name)
  }
  const dir = await data.writeModel(quant.model_id, {}, { ggufBytes: Buffer.from('weights') })
  const entry = await registry.get(quant.model_id)
  const modelPath = registry.resolvePaths(entry.yml).modelPath
  const file = muse ? 'dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf' : 'dflash2/model.safetensors'
  const destination = join(dir, file)
  const cache = join(
    data.layout.provider('atomic-engine').cacheDir!,
    'dflash2',
    pin('draft').sha256,
    muse ? file : 'model.safetensors'
  )
  const url = `https://huggingface.co/${quant.model_repo}/resolve/${quant.dflash2!.revision}/${file}`
  const controller = new AbortController()
  const warn = vi.fn()
  const download = vi.fn<Downloader['download']>()
  const cancel = vi.fn<Downloader['cancel']>()
  const options: Parameters<typeof prepareAtomicAuto>[0] = {
    entry,
    device: {
      id: 'gpu0',
      vendor: 'nvidia',
      name: 'NVIDIA GeForce RTX 4090',
      memoryBytes: 24 * 2 ** 30,
      unified: false,
    },
    quant,
    variant,
    layout: data.layout,
    modelPath,
    buildDir: data.root,
    signal: controller.signal,
    downloader: { download, cancel },
    warn,
    matches: async (path, p) => (await stat(path)).size === p.size && (await sha256File(path)) === p.sha256,
  }
  return { data, registry, dir, cache, destination, url, controller, warn, download, cancel, options }
}

it('v5 resumes a pinned Nano transfer and reuses one verified file across managed quants', async () => {
  const { data, cache, url, registry, options, destination } = await setup()
  try {
    await mkdir(dirname(cache), { recursive: true })
    await writeFile(cache + '.tmp', 'dr')
    await writeFile(cache + '.url', url)
    const fetch = vi.fn<typeof globalThis.fetch>(
      async () => new Response('aft', { status: 206, headers: { 'content-range': 'bytes 2-4/5' } })
    )
    options.downloader = new Downloader({
      dataFolder: data.root,
      platform: 'darwin',
      fetch,
      emit: () => {},
      availableSpace: async () => undefined,
    })
    expect((await prepareAtomicAuto(options)).disableDraft).toBe(false)
    expect(fetch).toHaveBeenCalledWith(url, expect.objectContaining({ headers: { Range: 'bytes=2-' } }))
    expect(await readFile(destination, 'utf8')).toBe('draft')
    const id = 'Lab/Other'
    const dir = await data.writeModel(id)
    const entry = await registry.get(id)
    await prepareAtomicAuto({ ...options, entry, modelPath: registry.resolvePaths(entry.yml).modelPath })
    expect((await stat(join(dir, 'dflash2/model.safetensors'))).ino).toBe((await stat(destination)).ino)
    expect(fetch).toHaveBeenCalledOnce()
  } finally {
    await data.cleanup()
  }
})

function draftDownloader(dataFolder: string, fetch: typeof globalThis.fetch) {
  const sleep = vi.fn(async () => {})
  const downloader = new Downloader({
    dataFolder,
    platform: 'linux',
    fetch,
    sleep,
    emit: () => {},
    availableSpace: async () => undefined,
  })
  return { downloader, sleep }
}

it.each([200, 206, 416])(
  'cancels a rejected draft Range body before restarting on HTTP %i',
  async (status) => {
    const { data, options, cache, destination, url } = await setup()
    try {
      await mkdir(dirname(cache), { recursive: true })
      await writeFile(cache + '.tmp', 'dr')
      await writeFile(cache + '.url', url)
      const cancel = vi.fn()
      const rejected = new Response(new ReadableStream<Uint8Array>({ cancel }), {
        status,
        headers: { 'content-range': 'bytes 0-4/5' },
      })
      const restart = vi.fn(async () => new Response('draft'))
      const fetch = vi
        .fn<typeof globalThis.fetch>()
        .mockResolvedValueOnce(rejected)
        .mockImplementationOnce(restart)
      const { downloader } = draftDownloader(data.root, fetch)
      await prepareAtomicAuto({ ...options, downloader })
      expect(fetch.mock.calls.map(([, init]) => init?.headers)).toEqual([{ Range: 'bytes=2-' }, {}])
      expect(cancel).toHaveBeenCalledOnce()
      expect(cancel).toHaveBeenCalledBefore(restart)
      expect(await readFile(destination, 'utf8')).toBe('draft')
    } finally {
      await data.cleanup()
    }
  }
)

it('falls back immediately offline without the normal download retry ladder', async () => {
  const { data, options, warn, destination } = await setup()
  try {
    const fetch = vi.fn<typeof globalThis.fetch>().mockRejectedValue(new Error('offline'))
    const { downloader, sleep } = draftDownloader(data.root, fetch)
    expect((await prepareAtomicAuto({ ...options, downloader })).disableDraft).toBe(false)
    expect(fetch).toHaveBeenCalledOnce()
    expect(sleep).not.toHaveBeenCalled()
    expect(warn).toHaveBeenCalledOnce()
    await expect(stat(destination)).rejects.toMatchObject({ code: 'ENOENT' })
  } finally {
    await data.cleanup()
  }
})

it('bounds the draft connection wait without aborting the model load', async () => {
  const { data, options, warn } = await setup()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  try {
    const fetch = vi.fn<typeof globalThis.fetch>(async () => new Promise<Response>(() => {}))
    const { downloader, sleep } = draftDownloader(data.root, fetch)
    const load = prepareAtomicAuto({ ...options, downloader })
    await vi.waitFor(() => expect(fetch).toHaveBeenCalledOnce())
    await vi.advanceTimersByTimeAsync(3000)
    expect((await load).disableDraft).toBe(false)
    expect(fetch.mock.calls[0]![1]!.signal!.aborted).toBe(true)
    expect(sleep).not.toHaveBeenCalled()
    expect(warn).toHaveBeenCalledOnce()
    expect(options.signal.aborted).toBe(false)
  } finally {
    vi.useRealTimers()
    await data.cleanup()
  }
})

it('resets the draft idle timeout on data, keeps the partial on a stall and resumes next load', async () => {
  const { data, options, cache, destination, url } = await setup()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  try {
    let stream!: ReadableStreamDefaultController<Uint8Array>
    const cancel = vi.fn()
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        stream = c
      },
      cancel,
    })
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValueOnce(new Response(body))
      .mockResolvedValueOnce(new Response('ft', { status: 206, headers: { 'content-range': 'bytes 3-4/5' } }))
    const { downloader, sleep } = draftDownloader(data.root, fetch)
    const load = prepareAtomicAuto({ ...options, downloader })
    for (const [index, byte] of [...'dra'].entries()) {
      stream.enqueue(Buffer.from(byte))
      await vi.waitFor(async () => {
        expect((await stat(cache + '.tmp')).size).toBe(index + 1)
        expect(vi.getTimerCount()).toBeGreaterThan(0)
      })
      await vi.advanceTimersByTimeAsync(5000)
      expect(cancel).not.toHaveBeenCalled()
    }
    await vi.advanceTimersByTimeAsync(3000)
    expect((await load).disableDraft).toBe(false)
    expect(cancel).toHaveBeenCalledOnce()
    expect(fetch).toHaveBeenCalledOnce()
    expect(sleep).not.toHaveBeenCalled()
    expect(await readFile(cache + '.tmp', 'utf8')).toBe('dra')
    expect(await readFile(cache + '.url', 'utf8')).toBe(url)
    await prepareAtomicAuto({ ...options, downloader })
    expect(fetch).toHaveBeenLastCalledWith(url, expect.objectContaining({ headers: { Range: 'bytes=3-' } }))
    expect(await readFile(destination, 'utf8')).toBe('draft')
  } finally {
    vi.useRealTimers()
    await data.cleanup()
  }
})

it('keeps a draft replacement during failed validation and quarantines it only after rechecking', async () => {
  const { data, options, cache, destination } = await setup()
  try {
    const downloader = new Downloader({
      dataFolder: data.root,
      platform: 'linux',
      fetch: async () => new Response('wrong'),
      availableSpace: async () => undefined,
      emit: () => {},
      verify: {
        fileSize: async (path) => (await stat(path)).size,
        sha256: async (path) => {
          const digest = await sha256File(path)
          await rename(path, path + '.original')
          await writeFile(path, 'other')
          return digest
        },
      },
    })
    await prepareAtomicAuto({ ...options, downloader })
    expect(await readFile(cache, 'utf8')).toBe('other')
    await expect(stat(destination)).rejects.toMatchObject({ code: 'ENOENT' })

    const retry = draftDownloader(data.root, async () => new Response('draft'))
    await prepareAtomicAuto({ ...options, downloader: retry.downloader })
    expect(await readFile(destination, 'utf8')).toBe('draft')
    const saved = (await readdir(dirname(cache))).find((name) => name.startsWith('.invalid-'))
    expect(await readFile(join(dirname(cache), saved!, basename(cache)), 'utf8')).toBe('other')
  } finally {
    await data.cleanup()
  }
})

it.each([false, true])('keeps a matching draft marker intact on retry with partial=%s', async (partial) => {
  const { data, options, cache, url } = await setup()
  try {
    await mkdir(dirname(cache), { recursive: true })
    const marker = cache + '.url'
    await writeFile(marker, url)
    await utimes(marker, 1000000000, 1000000000)
    const before = await stat(marker, { bigint: true })
    if (partial) await writeFile(cache + '.tmp', 'dr')
    const fetch = vi.fn<typeof globalThis.fetch>().mockRejectedValue(new Error('offline'))
    const { downloader } = draftDownloader(data.root, fetch)
    await prepareAtomicAuto({ ...options, downloader })
    expect(fetch).toHaveBeenCalledWith(
      url,
      expect.objectContaining({ headers: partial ? { Range: 'bytes=2-' } : {} })
    )
    expect((await stat(marker, { bigint: true })).mtimeNs).toBe(before.mtimeNs)
  } finally {
    await data.cleanup()
  }
})

it.each([
  { marker: '', partial: false },
  { marker: 'https://huggingface.co/', partial: true },
  { marker: undefined, partial: true },
])('recovers a torn draft marker without resuming unbound bytes (%j)', async ({ marker, partial }) => {
  const { data, options, cache, destination, url } = await setup()
  try {
    await mkdir(dirname(cache), { recursive: true })
    if (marker !== undefined) await writeFile(cache + '.url', marker)
    if (partial) await writeFile(cache + '.tmp', 'old')
    const fetch = vi.fn<typeof globalThis.fetch>(async () => new Response('draft'))
    const { downloader } = draftDownloader(data.root, fetch)
    await prepareAtomicAuto({ ...options, downloader })
    expect(fetch).toHaveBeenCalledWith(url, expect.objectContaining({ headers: {} }))
    expect(await readFile(destination, 'utf8')).toBe('draft')
    const saved = (await readdir(dirname(cache))).find((name) => name.startsWith('.invalid-'))
    const original = join(dirname(cache), saved!, basename(cache))
    if (marker !== undefined) expect(await readFile(original + '.url', 'utf8')).toBe(marker)
    if (partial) expect(await readFile(original + '.tmp', 'utf8')).toBe('old')
  } finally {
    await data.cleanup()
  }
})

it('leaves both draft sidecars untouched when the torn marker is shared', async () => {
  const { data, options, cache, download } = await setup()
  try {
    await mkdir(dirname(cache), { recursive: true })
    await writeFile(cache + '.tmp', 'dr')
    await writeFile(cache + '.url', '')
    await link(cache + '.url', join(data.root, 'other'))
    await prepareAtomicAuto(options)
    expect(download).not.toHaveBeenCalled()
    expect(await readFile(cache + '.tmp', 'utf8')).toBe('dr')
    expect((await lstat(cache + '.url')).nlink).toBe(2)
  } finally {
    await data.cleanup()
  }
})

it('recovers a corrupt final draft after verification was cancelled and preserves the old bytes', async () => {
  const { data, options, cache, destination, controller } = await setup()
  try {
    const interrupted = new Downloader({
      dataFolder: data.root,
      platform: 'linux',
      fetch: async () => new Response('wrong'),
      availableSpace: async () => undefined,
      emit: (name) => {
        if (name === 'model:validation-started') controller.abort(new Error('stop validation'))
      },
    })
    await expect(prepareAtomicAuto({ ...options, downloader: interrupted })).rejects.toThrow(
      'stop validation'
    )
    expect(await readFile(cache, 'utf8')).toBe('wrong')
    await expect(stat(destination)).rejects.toMatchObject({ code: 'ENOENT' })
    const fetch = vi.fn<typeof globalThis.fetch>(async () => new Response('draft'))
    const { downloader } = draftDownloader(data.root, fetch)
    await prepareAtomicAuto({ ...options, signal: new AbortController().signal, downloader })
    expect(fetch).toHaveBeenCalledOnce()
    expect(await readFile(destination, 'utf8')).toBe('draft')
    expect(await readFile(cache, 'utf8')).toBe('draft')
    const saved = (await readdir(dirname(cache))).find((name) => name.startsWith('.invalid-'))
    expect(await readFile(join(dirname(cache), saved!, basename(cache)), 'utf8')).toBe('wrong')
  } finally {
    await data.cleanup()
  }
})

it.each(['hard link', 'symlink'])('refuses to replace an invalid cache %s', async (kind) => {
  const { data, options, cache, destination, download } = await setup()
  try {
    await mkdir(dirname(cache), { recursive: true })
    const other = join(data.root, 'other')
    await writeFile(other, 'wrong')
    if (kind === 'hard link') await link(other, cache)
    else if (process.platform !== 'win32') await symlink(other, cache)
    else await symlink(dirname(other), cache, 'junction')
    const original = await lstat(cache)
    await prepareAtomicAuto(options)
    expect(download).not.toHaveBeenCalled()
    expect((await lstat(cache)).ino).toBe(original.ino)
    expect(await readFile(other, 'utf8')).toBe('wrong')
    await expect(stat(destination)).rejects.toMatchObject({ code: 'ENOENT' })
  } finally {
    await data.cleanup()
  }
})

it.each(['', '.tmp'])('does not replace a cache file created during a draft request (%s)', async (suffix) => {
  const { data, options, cache, destination } = await setup()
  try {
    const { downloader } = draftDownloader(data.root, async () => {
      await writeFile(cache + suffix, 'other')
      return new Response('draft')
    })
    await prepareAtomicAuto({ ...options, downloader })
    expect(await readFile(cache + suffix, 'utf8')).toBe('other')
    await expect(stat(destination)).rejects.toMatchObject({ code: 'ENOENT' })
  } finally {
    await data.cleanup()
  }
})

it.each([
  ['NVIDIA GeForce RTX 3060', 11, false],
  ['NVIDIA GeForce RTX 3060', 12, true],
  ['NVIDIA GeForce RTX 3090', 24, true],
  ['NVIDIA GeForce RTX 4090', 24, true],
  ['NVIDIA GeForce RTX 5090', 32, true],
  ['NVIDIA GeForce RTX 5060 Ti', 14, false],
  ['NVIDIA GeForce RTX 5060 Ti', 16, true],
  ['NVIDIA GB10', 128, true],
  ['NVIDIA GeForce RTX 4090 Laptop GPU', 16, false],
  ['NVIDIA GeForce RTX 3070', 8, false],
  ['NVIDIA GeForce RTX 4080', 16, false],
] as const)('Linux Muse gates DFlash2 for %s with %i GiB', async (name, gib, eligible) => {
  const { data, options, download, destination } = await setup(true)
  try {
    options.device = { ...options.device, name, memoryBytes: gib * 2 ** 30 }
    download.mockImplementationOnce(async (_task, [item]) => {
      await writeFile(item!.save_path, 'draft')
    })
    const result = await prepareAtomicAuto(options)
    expect(result.disableDraft).toBe(false)
    expect(download).toHaveBeenCalledTimes(eligible ? 1 : 0)
    if (eligible) expect(await readFile(destination, 'utf8')).toBe('draft')
    else await expect(stat(destination)).rejects.toMatchObject({ code: 'ENOENT' })
  } finally {
    await data.cleanup()
  }
})

it('keeps Windows Muse repeat active after moving a managed Linux download with a sibling', async () => {
  const { data, options, destination, download, dir } = await setup(true)
  try {
    options.variant.target = 'windows-x86_64-cuda13'
    options.variant.muse_assets!.files = options.variant.muse_assets!.files.filter(
      (f) => f.name === 'muse-rep.bin'
    )
    delete options.quant.dflash2
    await writeFile(destination, 'draft')
    const result = await prepareAtomicAuto(options)
    expect(dirname(result.path)).toBe(join(dir, '.atomic-muse-repeat'))
    expect(result.disableDraft).toBe(false)
    expect(await readFile(destination, 'utf8')).toBe('draft')
    expect(download).not.toHaveBeenCalled()
  } finally {
    await data.cleanup()
  }
})

it('Linux Muse isolates an existing sibling for RTX 3070 staged repeat without changing either file', async () => {
  const { data, options, download, destination, dir } = await setup(true)
  try {
    options.device = { ...options.device, name: 'NVIDIA GeForce RTX 3070', memoryBytes: 8 * 2 ** 30 }
    await writeFile(destination, 'draft')
    const name = 'Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf'
    const isolated = join(dir, '.atomic-muse-repeat')
    const alias = join(isolated, name)
    const sibling = join(isolated, 'dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf')
    const result = await prepareAtomicAuto(options)
    expect(result).toEqual({ path: alias, assets: join(data.root, 'muse-assets'), disableDraft: false })
    expect((await stat(alias)).ino).toBe((await stat(options.modelPath)).ino)
    await expect(stat(sibling)).rejects.toMatchObject({ code: 'ENOENT' })
    expect(await prepareAtomicAuto(options)).toEqual(result)
    await writeFile(sibling, 'unexpected')
    await expect(prepareAtomicAuto(options)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    expect(await readFile(sibling, 'utf8')).toBe('unexpected')
    expect(await readFile(destination, 'utf8')).toBe('draft')
    expect(download).not.toHaveBeenCalled()
  } finally {
    await data.cleanup()
  }
})

it.skipIf(process.platform === 'win32')(
  'Linux Muse refuses a linked repeat directory and leaves imports alone',
  async () => {
    const { data, options, dir, destination, download } = await setup(true)
    try {
      delete options.device.name
      await writeFile(destination, 'draft')
      await symlink(data.root, join(dir, '.atomic-muse-repeat'), 'dir')
      await expect(prepareAtomicAuto(options)).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
      options.entry.yml.source = 'local'
      expect(await prepareAtomicAuto(options)).toMatchObject({ path: options.modelPath, disableDraft: true })
      await expect(
        stat(join(data.root, 'Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf'))
      ).rejects.toMatchObject({ code: 'ENOENT' })
      expect(download).not.toHaveBeenCalled()
    } finally {
      await data.cleanup()
    }
  }
)

it('v5 keeps Muse repeat available on download failure and refuses a conflicting target alias', async () => {
  const { data, options, dir, download, url, warn, destination } = await setup(true)
  try {
    const alias = join(dir, 'Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf')
    download.mockRejectedValueOnce(new Error('offline'))
    expect(await prepareAtomicAuto(options)).toMatchObject({ path: alias, disableDraft: false })
    expect(download).toHaveBeenCalledWith(
      expect.any(String),
      [expect.objectContaining({ ...pin('draft'), url })],
      { resume: true, opportunistic: { connectTimeoutMs: 3000, idleTimeoutMs: 8000 } }
    )
    expect(warn).toHaveBeenCalledOnce()
    await expect(stat(destination)).rejects.toMatchObject({ code: 'ENOENT' })
    const other = await data.writeModel('Lab/Other')
    const collision = join(other, 'Muse-Glimmer-1.5-30B-GSQ-RCO-7460M-IQ2_XXS_XS.gguf')
    await writeFile(collision, 'unrelated')
    await expect(
      prepareAtomicAuto({
        ...options,
        entry: { ...options.entry, dir: other },
        modelPath: join(other, 'model.gguf'),
      })
    ).rejects.toMatchObject({ code: 'MODEL_INCOMPATIBLE' })
    expect(await readFile(collision, 'utf8')).toBe('unrelated')
  } finally {
    await data.cleanup()
  }
})

it('v5 reads verified siblings for external Muse imports without creating aliases or downloading', async () => {
  const { data, options, download } = await setup(true)
  try {
    const modelPath = join(data.root, 'model.gguf')
    await writeFile(modelPath, 'weights')
    options.modelPath = modelPath
    options.entry.yml.model_path = modelPath
    options.entry.yml.source = 'local'
    expect(await prepareAtomicAuto(options)).toMatchObject({ path: modelPath, disableDraft: false })
    const sibling = join(data.root, 'dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf')
    await writeFile(sibling, 'draft')
    expect((await prepareAtomicAuto(options)).disableDraft).toBe(false)
    delete options.quant.dflash2
    expect((await prepareAtomicAuto(options)).disableDraft).toBe(true)
    expect(download).not.toHaveBeenCalled()
  } finally {
    await data.cleanup()
  }
})

it('v5 rejects corrupt downloads and never replaces an unexpected sibling created during transfer', async () => {
  const { data, options, download, destination, cache } = await setup()
  try {
    download.mockImplementationOnce(async () => {
      await writeFile(cache, 'wrong')
    })
    expect((await prepareAtomicAuto(options)).disableDraft).toBe(false)
    await expect(stat(destination)).rejects.toMatchObject({ code: 'ENOENT' })
    await writeFile(cache, 'draft')
    const matches = options.matches
    options.matches = async (path, pin) => {
      if (path === cache) await writeFile(destination, 'other')
      return matches(path, pin)
    }
    expect((await prepareAtomicAuto(options)).disableDraft).toBe(true)
    expect(await readFile(destination, 'utf8')).toBe('other')
    expect(download).toHaveBeenCalledOnce()
  } finally {
    await data.cleanup()
  }
})

it.skipIf(process.platform === 'win32')(
  'v5 skips symlinked draft directories and unsafe resume files',
  async () => {
    const { data, dir, cache, download, options, url } = await setup()
    try {
      await mkdir(dirname(cache), { recursive: true })
      await writeFile(cache + '.url', url)
      await symlink(options.modelPath, cache + '.tmp')
      await prepareAtomicAuto(options)
      expect(download).not.toHaveBeenCalled()
      await writeFile(cache, 'draft')
      const other = await data.writeModel('Lab/Other')
      await symlink(dir, join(other, 'dflash2'), 'dir')
      await prepareAtomicAuto({
        ...options,
        entry: { ...options.entry, dir: other },
        modelPath: join(other, 'model.gguf'),
      })
      await expect(stat(join(dir, 'model.safetensors'))).rejects.toMatchObject({ code: 'ENOENT' })
      expect(await readFile(options.modelPath, 'utf8')).toBe('weights')
    } finally {
      await data.cleanup()
    }
  }
)

it('v5 cancels the shared transfer and propagates load abort instead of launching', async () => {
  const { data, options, download, cancel, controller } = await setup()
  try {
    download.mockImplementationOnce(async () => {
      controller.abort(new Error('cancelled load'))
      throw new Error('cancelled transfer')
    })
    await expect(prepareAtomicAuto(options)).rejects.toThrow('cancelled load')
    expect(cancel).toHaveBeenCalledWith(download.mock.calls[0]![0])
    expect(options.warn).not.toHaveBeenCalled()
  } finally {
    await data.cleanup()
  }
})

const draftUrl =
  'https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/9186e7a54f02a25b8853b21ce8af438806eaf36f/DeepSeek-V4.1-Flash-1214-DSpark.gguf'

async function r2Fixture(splitDirs = false) {
  const setupResult = await setup()
  const { data, options, download } = setupResult
  const draft = { name: r2Profile.draftName, size: r2Profile.draftSize, sha256: r2Profile.draft }
  const micro = { name: basename(r2Profile.microPath), size: r2Profile.microSize, sha256: r2Profile.micro }
  const shards = Array.from({ length: 7 }, (_, i) => {
    const stem = 'DeepSeek 1214-0000' + (i + 1) + '-of-00007'
    return join(data.root, stem) + (splitDirs ? '/model.gguf' : '.gguf')
  })
  for (const file of shards) {
    await mkdir(dirname(file), { recursive: true })
    await writeFile(file, file)
  }
  options.modelPath = shards[0]!
  options.quant = {
    ...nano,
    runtime: 'maya-ds4',
    model_repo: r2Profile.repo,
    model_id: r2ModelId,
    dspark: [draft],
    weights: shards.map(pin),
  }
  options.variant.deepseek_r2 = {
    worker: 'DS41_POLY 1 B40 VERIFY_SWAP',
    micro_revision: r2Profile.microRevision,
    model_id: options.quant.model_id,
    draft_revision: r2Profile.draftRevision,
    micro,
  }
  const cache = join(data.layout.provider('atomic-engine').cacheDir!, 'r2')
  const localDraft = join(data.root, draft.name)
  const draftCache = join(cache, draft.sha256, draft.name)
  const microCache = join(cache, micro.sha256, micro.name)
  const binary = join(options.buildDir, options.variant.executable)

  // Map production pins to small fixture bodies. Use real hashing and filesystem checks.
  const bodies = new Map<string, AtomicFilePin>([
    [draft.sha256, pin('draft')],
    [micro.sha256, pin('micro')],
  ])
  const matches = options.matches
  options.matches = vi.fn<typeof matches>((path, p) => matches(path, bodies.get(p.sha256) ?? p))
  download.mockImplementation(async (_, items) => {
    const file = items[0]!
    await writeFile(file.save_path, file.sha256 === draft.sha256 ? 'draft' : 'micro')
  })
  const inherited = {
    LD_LIBRARY_PATH: '/active/cuda',
    STRATA_POLY_DS41_FULL_SIX: '1',
    STRATA_POLY_DS41_DSPARK: 'inherited',
    strata_poly_ds41_micro_head: 'inherited',
    STRATA_POLY_DS41_MICRO_CAP: '40',
    MICRO_V2_CUTOFF: '1',
    strata_route_tail_skip: '1',
    STRATA_ROUTE_TAIL_SKIP: '1',
    STRATA_B6_MMVQ_ROWS: '4',
  }
  const prepare = (optIn = false, local?: string) =>
    prepareDeepSeekR2(options, shards, local, optIn, inherited)
  return { ...setupResult, shards, localDraft, draftCache, microCache, binary, prepare, inherited }
}

it.each([r2Uncensored.model_id, ...Object.keys(r2AdditionalWeights)])(
  'R2 verifies all shards, shares DSpark and verifies cached MICRO for %s',
  async (id) => {
    const { options, prepare, download, data, microCache, shards, draftCache } = await r2Fixture()
    try {
      const profile = options.variant.deepseek_r2!
      profile.uncensored = r2Uncensored
      // Exercise the original two-checkpoint catalog without additional_weights too.
      if (id !== r2Uncensored.model_id) profile.additional_weights = r2AdditionalWeights
      const uncensored = id.includes('-Uncensored-')
      options.quant.model_id = id
      options.quant.model_repo = uncensored ? r2Uncensored.model_repo : r2Profile.repo
      await mkdir(dirname(microCache), { recursive: true })
      await writeFile(microCache, 'micro')
      const plan = await prepare(true)
      expect(plan?.args).toEqual([
        '--serve',
        '--auto',
        '--model',
        shards[0],
        '--ds41-draft',
        draftCache,
        '--ds41-micro',
        microCache,
      ])
      expect(download.mock.calls.map(([, items]) => items[0]!.url)).toEqual([draftUrl])
      expect(Object.keys(plan!.env).some((key) => /micro/i.test(key))).toBe(false)
      expect(options.matches).toHaveBeenCalledWith(microCache, profile.micro)
      for (const [i, shard] of shards.entries())
        expect(options.matches).toHaveBeenCalledWith(shard, options.quant.weights[i])
      // Uncensored shares the first three shards and all sizes with the original pack.
      await writeFile(shards[3]!, 'x'.repeat(shards[3]!.length))
      await expect(prepare(false)).rejects.toThrow('Unverified R2')
    } finally {
      await data.cleanup()
    }
  }
)

it('R2 downloads the shared MICRO for Uncensored, reuses it offline and respects a legacy opt-out', async () => {
  const { options, prepare, data, download, localDraft, microCache, shards } = await r2Fixture()
  try {
    const profile = options.variant.deepseek_r2!
    profile.uncensored = r2Uncensored
    options.quant.model_id = r2Uncensored.model_id
    options.quant.model_repo = r2Uncensored.model_repo
    await writeFile(localDraft, 'draft')
    const args = ['--serve', '--auto', '--model', shards[0], '--ds41-draft', localDraft]
    const plan = await prepare(false, localDraft)
    expect(plan?.args).toEqual([...args, '--ds41-micro', microCache])
    expect(download).toHaveBeenCalledTimes(1)
    expect(download.mock.calls[0]![1][0]).toMatchObject({
      url:
        'https://huggingface.co/' +
        r2Profile.repo +
        '/resolve/' +
        r2Profile.microRevision +
        '/' +
        r2Profile.microPath,
      sha256: r2Profile.micro,
      size: r2Profile.microSize,
    })
    options.downloader = undefined
    expect(await prepare(false, localDraft)).toEqual(plan)
    profile.uncensored = { ...r2Uncensored, micro: false }
    expect((await prepare(false, localDraft))?.args).toEqual([...args, '--ds41-mode', 'full'])
    profile.uncensored = r2Uncensored
    await writeFile(microCache, 'wrong')
    expect((await prepare(false, localDraft))?.args).toEqual(args)
  } finally {
    await data.cleanup()
  }
})

it('R2 rejects missing layouts, mismatched repositories and retired Uncensored IDs before file access', async () => {
  const { data, options, prepare, download } = await r2Fixture()
  try {
    const profile = options.variant.deepseek_r2!
    profile.uncensored = r2Uncensored
    const current = Object.keys(r2AdditionalWeights).filter((key) => key.includes('-v2-'))
    expect(current).toHaveLength(2)
    options.quant.model_id = current[0]!
    options.quant.model_repo = r2Uncensored.model_repo
    await expect(prepare(true)).rejects.toThrow('Unexpected R2')
    profile.additional_weights = r2AdditionalWeights
    options.quant.model_repo = r2Profile.repo
    await expect(prepare(true)).rejects.toThrow('Unexpected R2')
    options.quant.model_repo = r2Uncensored.model_repo
    for (const id of current) {
      options.quant.model_id = id.replace('-v2-', '-')
      await expect(prepare(true)).rejects.toThrow('Unexpected R2')
    }
    expect(options.matches).not.toHaveBeenCalled()
    expect(download).not.toHaveBeenCalled()
  } finally {
    await data.cleanup()
  }
})

it('R2 skips absent DSpark before reading shards and never downloads without opt-in', async () => {
  const { data, prepare, options, download, draftCache } = await r2Fixture()
  try {
    expect(await prepare()).toBeUndefined()
    expect(options.matches).not.toHaveBeenCalled()
    await writeFile(draftCache, 'wrong')
    expect(await prepare()).toBeUndefined()
    options.downloader = undefined
    expect(await prepare(true)).toBeUndefined()
    expect(download).not.toHaveBeenCalled()
  } finally {
    await data.cleanup()
  }
})

it('R2 downloads the pinned draft only on opt-in, prepares the native B40 plan and reuses it offline', async () => {
  const { data, prepare, options, download, shards, binary, draftCache, microCache, inherited } =
    await r2Fixture()
  try {
    const plan = await prepare(true)
    expect(download.mock.calls.map(([, items]) => items[0]!.url)).toEqual([
      draftUrl,
      'https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/931c0558b3d0e441276e4f3b8ae09a1ed9370cf8/MICRO/micro1214-59d18299467d.bin',
    ])
    expect(plan?.binary).toBe(binary)
    expect(plan?.args).toEqual([
      '--serve',
      '--auto',
      '--model',
      shards[0],
      '--ds41-draft',
      draftCache,
      '--ds41-micro',
      microCache,
    ])
    expect(plan?.env).toEqual({
      LD_LIBRARY_PATH: '/active/cuda',
      STRATA_B6_MMVQ_ROWS: '4',
      STRATA_ROUTE_TAIL_SKIP: '0',
    })
    expect(plan?.env).not.toHaveProperty('STRATA_POLY_DS41_FULL_SIX')
    expect(plan?.env).not.toHaveProperty('MICRO_V2_CUTOFF')
    expect(inherited.STRATA_POLY_DS41_DSPARK).toBe('inherited')
    options.downloader = undefined
    expect(await prepare()).toEqual(plan)
  } finally {
    await data.cleanup()
  }
})

it('R2 uses the installed Windows worker and all six experts offline without MICRO', async () => {
  const { data, options, prepare, localDraft, shards, download } = await r2Fixture(true)
  try {
    options.downloader = undefined
    options.variant.executable = 'strata-poly.exe'
    await writeFile(localDraft, 'draft')
    const plan = await prepare(false, localDraft)
    expect(plan?.binary).toBe(join(options.buildDir, 'strata-poly.exe'))
    expect(plan?.args).toEqual(['--serve', '--auto', '--model', shards[0], '--ds41-draft', localDraft])
    expect(download).not.toHaveBeenCalled()
  } finally {
    await data.cleanup()
  }
})

it('R2 rejects an unexpected revision, duplicate paths, invalid local draft and corrupt final shard before downloading', async () => {
  const { data, prepare, localDraft, options, shards, download } = await r2Fixture()
  try {
    const r2 = options.variant.deepseek_r2!
    r2.micro_revision = 'main'
    await expect(prepare(true)).rejects.toThrow('Unexpected R2')
    r2.micro_revision = r2Profile.microRevision
    const last = shards[6]!
    shards[6] = shards[0]!
    await expect(prepare(true)).rejects.toThrow('seven ordered')
    shards[6] = last
    await writeFile(localDraft, 'wrong')
    await expect(prepare(true, localDraft)).rejects.toThrow('Unverified R2')
    await writeFile(last, 'x'.repeat(last.length))
    await expect(prepare(true)).rejects.toThrow('Unverified R2')
    expect(download).not.toHaveBeenCalled()
  } finally {
    await data.cleanup()
  }
})

it('R2 detects a shard replaced while downloading the draft', async () => {
  const { data, prepare, download, shards } = await r2Fixture()
  try {
    download.mockImplementationOnce(async (_, items) => {
      await writeFile(items[0]!.save_path, 'draft')
      await writeFile(shards[0]!, 'changed')
    })
    await expect(prepare(true)).rejects.toThrow('changed during verification')
  } finally {
    await data.cleanup()
  }
})
