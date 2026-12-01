import { it, expect, vi } from 'vitest'
import { createHash } from 'node:crypto'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { buildGguf } from '../../test/helpers/gguf-builder.js'
import { Downloader } from '../downloads/index.js'
import { LoraService } from './lora-service.js'
import type { LoraArtifact } from './lora-catalog.js'
it('restores a failed reload, persists one binding per installation and clears it on removal', async () => {
  const root = await mkdtemp(join(tmpdir(), 'atomic-chat-lora-'))
  try {
    const bytes = buildGguf({
      metadata: { 'general.type': 'adapter', 'adapter.type': 'lora' },
      tensors: [{ name: 'q.weight.lora_a', dims: [4, 4], type: 1, bitsPerWeight: 16 }],
    })
    const row: LoraArtifact = {
      mode: 'chat',
      repo: 'author/adapter',
      target: 'author/base',
      revision: 'b'.repeat(40),
      file: 'adapter.gguf',
      sha256: createHash('sha256').update(bytes).digest('hex'),
      size: bytes.length,
    }
    const catalog = {
      files: [row],
      families: new Map<string, string>(),
      familyRepos: new Map<string, string>(),
      sources: new Map([['quant/base-gguf', row.target]]),
    }
    const fetcher = vi.fn(
      async () => new Response(new Uint8Array(bytes), { headers: { 'content-length': String(bytes.length) } })
    )
    const downloader = new Downloader({
      dataFolder: root,
      platform: 'darwin',
      fetch: fetcher,
      sleep: async () => {},
      emit: () => {},
    })
    const restart = vi.fn(async (_model: string, _rollback: () => Promise<void>) => {})
    const service = () =>
      new LoraService(
        root,
        downloader,
        fetcher,
        catalog,
        async (model) => ({ target: model === 'B' ? 'other/base' : row.target, signature: model }),
        restart,
        async () => catalog,
        async () => undefined,
        async () => []
      )
    const first = service()
    expect(await first.search('', undefined, false, 'Quant/Base-GGUF')).toMatchObject({
      target: row.target,
      results: [row],
    })
    expect(await first.search('', undefined, false, 'other/model')).toMatchObject({
      target: 'other/model',
      results: [],
    })
    await first.install(row.sha256)
    expect(await first.choices('chat', 'A')).toMatchObject({ adapterId: null, files: [row] })
    await expect(first.select('chat', 'B', row.sha256)).rejects.toThrow('installed adapter')
    restart.mockRejectedValueOnce(new Error('load failed'))
    await expect(first.select('chat', 'A', row.sha256)).rejects.toThrow('load failed')
    expect(await service().resolve('chat', 'A')).toBeUndefined()
    await first.select('chat', 'A', row.sha256)
    const path = await service().resolve('chat', 'A')
    expect(path).toBeTruthy()
    await writeFile(path!, Buffer.alloc(bytes.length))
    await expect(first.resolve('chat', 'A')).rejects.toThrow('corrupt')
    await first.remove(row.sha256)
    expect(await service().choices('chat', 'A')).toMatchObject({ adapterId: null, files: [] })
    fetcher.mockRejectedValue(new Error('offline'))
    await expect(first.install(row.sha256)).rejects.toThrow()
    expect((await first.list()).files).toEqual([])
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})

it.each(['chat', 'image', 'video'] as const)(
  'imports %s weights without activating them and preserves the source',
  async (mode) => {
    const root = await mkdtemp(join(tmpdir(), 'atomic-import-'))
    try {
      const target = 'author/base'
      const catalog = {
        files: [],
        families: new Map<string, string>(),
        familyRepos: new Map<string, string>(),
        sources: new Map<string, string>(),
      }
      const downloader = new Downloader({
        dataFolder: root,
        platform: 'darwin',
        emit: () => {},
        fetch,
        sleep: async () => {},
      })
      const restart = vi.fn()
      const base = (model: string) => (model === 'one' ? target : 'author/other')
      const make = () =>
        new LoraService(
          root,
          downloader,
          fetch,
          catalog,
          async (model) => ({ signature: model, target: base(model) }),
          restart,
          async () => catalog,
          async (_, model) => base(model),
          async () => ['one', 'two'].map((model) => ({ model, mode }))
        )
      const service = make()
      const path = join(root, mode === 'chat' ? 'patch.gguf' : 'patch.safetensors')
      const gguf = buildGguf({
        metadata: {
          'general.type': 'adapter',
          'adapter.type': 'lora',
          'general.base_model.0.repo_url': 'https://huggingface.co/' + target,
        },
        tensors: [{ name: 'q.weight.lora_a', dims: [4, 4], type: 1, bitsPerWeight: 16 }],
      })
      const header = Buffer.from(
        JSON.stringify({ 'blk.lora_A.weight': { shape: [1, 1], dtype: 'F32', data_offsets: [0, 4] } })
      )
      const prefix = Buffer.alloc(8)
      prefix.writeBigUInt64LE(BigInt(header.length))
      const bytes = mode === 'chat' ? gguf : Buffer.concat([prefix, header, Buffer.alloc(4)])
      await writeFile(path, bytes)
      await expect(service.importFile(path, mode, 'missing')).rejects.toThrow('installed')
      if (mode === 'chat')
        await expect(service.importFile(path, mode, 'two')).rejects.toThrow('different base')
      const [row, duplicate] = await Promise.all([
        service.importFile(path, mode, 'one'),
        service.importFile(path, mode, 'one'),
      ])
      expect(duplicate).toEqual(row)
      expect(row).toMatchObject({
        source: 'local',
        mode,
        target,
        sha256: createHash('sha256').update(bytes).digest('hex'),
      })
      expect(await make().choices(mode, 'one')).toMatchObject({ adapterId: null, files: [row] })
      expect(restart).not.toHaveBeenCalled()
      await expect(service.importFile(path, mode, 'two')).rejects.toThrow('different base')
      await make().select(mode, 'one', row.sha256)
      expect(await make().resolve(mode, 'one')).toContain(row.sha256)
      await service.remove(row.sha256)
      expect((await service.search('patch')).results).toEqual([])
      expect(await readFile(path)).toEqual(bytes)
      await writeFile(path, bytes.subarray(0, bytes.length - 1))
      await expect(service.importFile(path, mode, 'one')).rejects.toThrow()
      if (mode === 'chat') {
        await writeFile(path, buildGguf({ metadata: { 'general.type': 'model' }, tensors: [] }))
        await expect(service.importFile(path, mode, 'one')).rejects.toThrow()
      }
      await expect(service.importFile(join(root, 'missing.gguf'), mode, 'one')).rejects.toThrow()
      expect((await service.list()).files).toEqual([])
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  }
)
