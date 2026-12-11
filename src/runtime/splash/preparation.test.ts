import { createHash } from 'node:crypto'
import { mkdir, readFile, realpath, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'
import fixture from '../../../test/fixtures/splash/manifest.json' with { type: 'json' }
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import type { SplashFileInput, SplashVariantDescriptor } from '../../contracts/index.js'
import { parseSplashManifest, type Build } from '../../engine-builds/index.js'
import { SplashPreparation } from './preparation.js'

it('stages only hash-verified files, isolates Python, and rejects same-size source substitution', async () => {
  const data = await makeTmpDataFolder('atomic-splash-prepare-')
  try {
    const folder = await realpath(data.root)
    const release = parseSplashManifest(fixture, '0.25.0').releases[0]!
    const build: Build = {
      dir: join(folder, 'build'),
      tag: release.release_id,
      backend_id: 'macos-arm64',
      origin: 'downloaded',
      installed_at_ms: 0,
      published_at: null,
      splashRelease: release,
    }
    const root = join(build.dir, release.bundle.root)
    await mkdir(root, { recursive: true })
    let activeBuild = build
    const model = join(folder, 'original.gguf')
    const ple = join(folder, 'separate-table.gguf')
    const draftConfig = join(folder, 'draft-config.json')
    const draft = join(folder, 'draft.safetensors')
    async function file(
      group: SplashFileInput['group'],
      role: SplashFileInput['role'],
      relative_path: string,
      local_path: string,
      bytes: string
    ) {
      await writeFile(local_path, bytes)
      return {
        group,
        role,
        relative_path,
        local_path,
        size: Buffer.byteLength(bytes),
        sha256: createHash('sha256').update(bytes).digest('hex'),
      }
    }
    const descriptor: SplashVariantDescriptor = {
      owner: { provider: 'external', model_id: 'raw', variant_id: 'q4' },
      model_id: 'test',
      variant_id: 'q4',
      format: 'gguf',
      family: 'Qwen4-35B-A3B',
      quant: 'Q4_K_M',
      language_only: true,
      files: [
        await file('target', 'weight', 'model-00001-of-00002.gguf', model, 'GGUF'),
        await file('target', 'ple', 'model-00002-of-00002.gguf', ple, 'PLE'),
        await file('draft', 'config', 'config.json', draftConfig, '{}'),
        await file('draft', 'weight', 'model.safetensors', draft, 'weights'),
      ],
    }
    const execute = vi.fn(async (_exe: string, args: string[], options: { env: Record<string, string> }) => {
      expect(options.env).toMatchObject({ PYTHONPATH: root, PYTHONNOUSERSITE: '1', HF_HUB_OFFLINE: '1' })
      expect(options.env).not.toHaveProperty('HF_TOKEN')
      const plan = JSON.parse(args.at(-1)!) as { target: string; draft: string; models: string }
      expect(await readFile(plan.target, 'utf8')).toBe('GGUF')
      expect(await readFile(join(plan.target, '..', 'model-00002-of-00002.gguf'), 'utf8')).toBe('PLE')
      expect(await readFile(join(plan.draft, 'config.json'), 'utf8')).toBe('{}')
      const prepared = join(plan.models, 'bundle')
      await mkdir(prepared)
      await writeFile(join(prepared, 'model.json'), JSON.stringify({ family: descriptor.family }))
      return JSON.stringify(prepared)
    })
    let free = 1_000_000
    const service = new SplashPreparation(join(folder, 'cache'), {
      build: async () => activeBuild,
      execute,
      destination: () => join(folder, 'models'),
      previousFiles: () => [descriptor.files[0]!],
      availableSpace: async () => free,
      memoryFacts: async () => ({
        host_unified_bytes: 48 * 1024 ** 3,
        requested_context_tokens: 8192,
        requested_concurrent_requests: 2,
      }),
    })
    const check = await service.check(descriptor)
    expect(check).toMatchObject({
      compatibility: 'needs-local-check',
      missing_roles: [],
      disk: { transfer_bytes: 0 },
      memory: {
        source: 'unknown',
        host_unified_bytes: 48 * 1024 ** 3,
        requested_context_tokens: 8192,
        requested_concurrent_requests: 2,
        warning: expect.any(String),
      },
    })
    const run = () =>
      service.prepare(
        { request_id: 'p', descriptor, expected_fingerprint: check.fingerprint! },
        async () => {},
        new AbortController().signal
      )
    free = 0
    const lowDisk = await service.check(descriptor)
    expect(lowDisk.disk.volumes).toEqual([
      expect.objectContaining({ retained_bytes: 16, staging_bytes: 278528, shortfall_bytes: 278528 }),
    ])
    await expect(run()).rejects.toMatchObject({ code: 'BACKEND_INSUFFICIENT_DISK_SPACE' })
    expect(execute).not.toHaveBeenCalled()
    free = 1_000_000
    const binding = await run()
    expect(binding).toMatchObject({ release_id: release.release_id, fingerprint: check.fingerprint })
    expect((await service.checkBinding(binding)).compatibility).toBe('local-compatible')
    await writeFile(model, 'SWAP')
    await expect(run()).rejects.toMatchObject({ code: 'MODEL_FILE_CORRUPT' })
    await writeFile(model, 'GGUF')
    activeBuild = { ...build, tag: 'splash-1.8.0-r2' }
    await expect(run()).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
    activeBuild = build
    await expect(
      service.prepare(
        {
          request_id: 'partial',
          descriptor: { ...descriptor, files: descriptor.files.slice(0, -1) },
          expected_fingerprint: check.fingerprint!,
        },
        async () => {},
        new AbortController().signal
      )
    ).rejects.toMatchObject({ code: 'MODEL_FILE_NOT_FOUND' })
    expect(await readFile(ple, 'utf8')).toBe('PLE')
    expect(execute).toHaveBeenCalledOnce()
  } finally {
    await data.cleanup()
  }
})

it('stages an MLX checkpoint with its tokenizer compatibility files and draft as separate folders', async () => {
  const temp = await makeTmpDataFolder('atomic-splash-mlx-')
  try {
    const folder = await realpath(temp.root)
    const release = parseSplashManifest(fixture, '0.25.0').releases[0]!
    const build: Build = {
      dir: join(folder, 'build'),
      tag: release.release_id,
      backend_id: 'macos-arm64',
      origin: 'downloaded',
      installed_at_ms: 0,
      published_at: null,
      splashRelease: release,
    }
    const files: SplashFileInput[] = []
    for (const [group, role, relative_path] of [
      ['target', 'config', 'config.json'],
      ['target', 'weight', 'model.safetensors'],
      ['target', 'tokenizer', 'tokenizer-compat/tokenizer.json'],
      ['target', 'tokenizer', 'tokenizer-compat/tokenizer_config.json'],
      ['draft', 'config', 'config.json'],
      ['draft', 'weight', 'model.safetensors'],
    ] as const) {
      const body = 'fixture'
      const local_path = join(folder, 'source-' + files.length)
      await writeFile(local_path, body)
      files.push({
        group,
        role,
        relative_path,
        size: body.length,
        local_path,
        sha256: createHash('sha256').update(body).digest('hex'),
      })
    }
    const descriptor: SplashVariantDescriptor = {
      owner: { provider: 'external', model_id: 'source', variant_id: '4bit' },
      model_id: 'mlx',
      variant_id: '4bit',
      family: 'Qwen3.8-27B',
      format: 'mlx',
      quant: '4bit',
      language_only: true,
      files,
    }
    const preparation = new SplashPreparation(join(folder, 'cache'), {
      build: async () => build,
      execute: async (_exe, args) => {
        const { target, draft, models } = JSON.parse(args.at(-1)!) as {
          target: string
          draft: string
          models: string
        }
        expect(draft).not.toBe(target)
        expect(await readFile(join(target, 'tokenizer-compat/tokenizer.json'), 'utf8')).toBe('fixture')
        const prepared = join(models, 'verified')
        await mkdir(prepared)
        await writeFile(join(prepared, 'model.json'), JSON.stringify({ family: descriptor.family }))
        return JSON.stringify(prepared)
      },
    })
    const check = await preparation.check(descriptor)
    expect(check.missing_roles).toEqual([])
    const unfinished = {
      ...descriptor,
      files: descriptor.files.map(({ local_path, ...file }) => {
        if (file.group === 'target' && file.role === 'weight') return { ...file, staged_bytes: 3 }
        return local_path ? { ...file, local_path } : file
      }),
    }
    const estimate = await preparation.check(unfinished)
    expect(estimate.disk.transfer_bytes).toBe(4)
    expect(estimate.missing_roles).toContain('weight')
    expect(estimate.fingerprint).toBeNull()

    await expect(
      preparation.prepare(
        { request_id: 'mlx', descriptor, expected_fingerprint: check.fingerprint! },
        async () => {},
        new AbortController().signal
      )
    ).resolves.toMatchObject({ model_id: 'mlx' })
  } finally {
    await temp.cleanup()
  }
})
