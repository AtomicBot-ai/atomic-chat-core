import { chmod, mkdir, mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { c as tarCreate } from 'tar'
import { describe, expect, it } from 'vitest'
import { makeZip } from '../../test/helpers/make-zip.js'
import { extractArchive, normalizeBackendLayout, UNSUPPORTED_ARCHIVE_MESSAGE } from './archive.js'

const exists = (p: string) =>
  stat(p).then(
    () => true,
    () => false
  )

describe('extractArchive', () => {
  it('refuses rooted bundles with an unrelated member, oversized contents or a non-tar format', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-rooted-tar-'))
    try {
      await mkdir(join(dir, 'bundle'))
      await writeFile(join(dir, 'bundle/model.json'), '{}')
      await writeFile(join(dir, 'unrelated'), 'x')
      const archive = join(dir, 'engine.tar.gz')
      await tarCreate({ cwd: dir, file: archive, gzip: true }, ['bundle', 'unrelated'])
      await expect(
        extractArchive(archive, join(dir, 'bad-root'), { root: 'bundle', unpackedBytes: 2 })
      ).rejects.toThrow('Unsafe engine archive entry: unrelated')
      expect(await exists(join(dir, 'bad-root/unrelated'))).toBe(false)
      await expect(
        extractArchive(archive, join(dir, 'bad-size'), { root: 'bundle', unpackedBytes: 1 })
      ).rejects.toThrow('Unsafe engine archive entry: bundle/model.json')
      await expect(
        extractArchive(join(dir, 'engine.zip'), join(dir, 'bad-format'), {
          root: 'bundle',
          unpackedBytes: 2,
        })
      ).rejects.toThrow('Expected a rooted tar archive.')
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })

  it('installs a native package archived from . and keeps its nested resources', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-native-tar-'))
    try {
      const source = join(dir, 'package')
      await mkdir(join(source, 'metal'), { recursive: true })
      await writeFile(join(source, 'strata-poly'), 'native')
      await writeFile(join(source, 'metal', 'qwen4.metal'), 'kernel')
      const archive = join(dir, 'metal.tar.gz')
      await tarCreate({ cwd: source, file: archive, gzip: true }, ['.'])
      const out = join(dir, 'installed')
      await extractArchive(archive, out, 'sibling-symlinks')
      expect(await readFile(join(out, 'strata-poly'), 'utf8')).toBe('native')
      expect(await readFile(join(out, 'metal', 'qwen4.metal'), 'utf8')).toBe('kernel')
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })

  it('extracts zip entries, directories and unix modes, and refuses zip-slip', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-zip-'))
    const zip = makeZip([
      { name: 'llama-b1/', mode: 0o755 },
      { name: 'llama-b1/llama-server', data: Buffer.from('#!bin'), mode: 0o755 },
      { name: 'llama-b1/lib.so', data: Buffer.from('lib') },
    ])
    await writeFile(join(dir, 'a.zip'), zip)
    const out = join(dir, 'out')
    await extractArchive(join(dir, 'a.zip'), out)
    expect(await readFile(join(out, 'llama-b1/llama-server'), 'utf8')).toBe('#!bin')
    if (process.platform !== 'win32')
      expect((await stat(join(out, 'llama-b1/llama-server'))).mode & 0o111).not.toBe(0)
    await writeFile(join(dir, 'slip.zip'), makeZip([{ name: '../evil', data: Buffer.from('x') }]))
    await expect(extractArchive(join(dir, 'slip.zip'), join(dir, 'out2'))).rejects.toThrow(
      'Invalid zip entry path'
    )
  })

  it('extracts tar.gz and rejects other formats', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-tar-'))
    await mkdir(join(dir, 'src', 'build', 'bin'), { recursive: true })
    await writeFile(join(dir, 'src', 'build', 'bin', 'llama-server'), 'bin')
    await tarCreate({ gzip: true, file: join(dir, 'a.tar.gz'), cwd: join(dir, 'src') }, ['build'])
    await extractArchive(join(dir, 'a.tar.gz'), join(dir, 'out'))
    expect(await readFile(join(dir, 'out/build/bin/llama-server'), 'utf8')).toBe('bin')
    await writeFile(join(dir, 'a.tar.xz'), 'x')
    await expect(extractArchive(join(dir, 'a.tar.xz'), join(dir, 'out3'))).rejects.toThrow(
      UNSUPPORTED_ARCHIVE_MESSAGE
    )
  })

  it('extracts a .whl as the zip it is, zip-slip refused as for any zip', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-whl-'))
    await writeFile(
      join(dir, 'litert_lm_api-0.18.1-py3-none-manylinux_2_27_x86_64.whl'),
      makeZip([{ name: 'litert_lm/liblitert-lm.so', data: Buffer.from('so') }])
    )
    await extractArchive(
      join(dir, 'litert_lm_api-0.18.1-py3-none-manylinux_2_27_x86_64.whl'),
      join(dir, 'out')
    )
    expect(await readFile(join(dir, 'out/litert_lm/liblitert-lm.so'), 'utf8')).toBe('so')
    await writeFile(join(dir, 'slip.whl'), makeZip([{ name: '../evil', data: Buffer.from('x') }]))
    await expect(extractArchive(join(dir, 'slip.whl'), join(dir, 'out2'))).rejects.toThrow(
      'Invalid zip entry path'
    )
  })

  it('extracts .tgz, the name Microsoft gives its gzipped tarballs', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-tgz-'))
    await mkdir(join(dir, 'src', 'lib'), { recursive: true })
    await writeFile(join(dir, 'src', 'lib', 'libfoundry_local.so'), 'so')
    await tarCreate({ gzip: true, file: join(dir, 'foundry-local-linux-x64.tgz'), cwd: join(dir, 'src') }, [
      'lib',
    ])
    await extractArchive(join(dir, 'foundry-local-linux-x64.tgz'), join(dir, 'out'))
    expect(await readFile(join(dir, 'out/lib/libfoundry_local.so'), 'utf8')).toBe('so')
  })
})

describe('normalizeBackendLayout', () => {
  it('is a no-op when build/bin/<exe> exists and rejects empty arguments', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-norm-'))
    await mkdir(join(dir, 'build/bin'), { recursive: true })
    await writeFile(join(dir, 'build/bin/llama-server'), 'x')
    await expect(normalizeBackendLayout(dir, 'llama-server')).resolves.toBeUndefined()
    await expect(normalizeBackendLayout('', 'llama-server')).rejects.toThrow('Invalid argument')
  })
  it('moves a flat layout into build/bin, keeping build/version.txt/backend.txt', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-flat-'))
    await writeFile(join(dir, 'llama-server'), 'x')
    await writeFile(join(dir, 'lib.so'), 'l')
    await writeFile(join(dir, 'version.txt'), 'b1')
    await normalizeBackendLayout(dir, 'llama-server')
    expect(await exists(join(dir, 'build/bin/llama-server'))).toBe(true)
    expect(await exists(join(dir, 'build/bin/lib.so'))).toBe(true)
    expect(await exists(join(dir, 'version.txt'))).toBe(true)
    expect(await exists(join(dir, 'llama-server'))).toBe(false)
  })
  it('relocates a nested llama-* directory and fails when the exe is nowhere', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-nested-'))
    await mkdir(join(dir, 'llama-b10405-bin'), { recursive: true })
    await writeFile(join(dir, 'llama-b10405-bin/llama-server'), 'x')
    await normalizeBackendLayout(dir, 'llama-server')
    expect(await exists(join(dir, 'build/bin/llama-server'))).toBe(true)
    expect(await exists(join(dir, 'llama-b10405-bin'))).toBe(false)
    const empty = await mkdtemp(join(tmpdir(), 'atomic-empty-'))
    await expect(normalizeBackendLayout(empty, 'llama-server')).rejects.toThrow(
      /was not found at expected path/
    )
  })
  // A read-only build/bin refuses the move as a held directory would on Windows (where it is retried).
  it.skipIf(process.platform === 'win32' || process.getuid?.() === 0)(
    'tags a move that fails with the disk cause',
    async () => {
      const dir = await mkdtemp(join(tmpdir(), 'atomic-held-'))
      await writeFile(join(dir, 'llama-server'), 'x')
      await mkdir(join(dir, 'build/bin'), { recursive: true })
      await chmod(join(dir, 'build/bin'), 0o555)
      try {
        await expect(normalizeBackendLayout(dir, 'llama-server')).rejects.toThrow(
          /^Error: \[disk_permission\] Failed to move backend entry .*llama-server -> /
        )
      } finally {
        await chmod(join(dir, 'build/bin'), 0o755)
      }
    }
  )
})

it.skipIf(process.platform === 'win32')('refuses tar links before executing an FLM archive', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atomic-flm-archive-'))
  try {
    await symlink('/bin/sh', join(dir, 'flm'))
    const archive = join(dir, 'flm.tar.gz')
    await tarCreate({ cwd: dir, file: archive, gzip: true }, ['flm'])
    await expect(extractArchive(archive, join(dir, 'out'), true)).rejects.toThrow(
      'Unsafe engine archive entry'
    )
    expect(await exists(join(dir, 'out', 'flm'))).toBe(false)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

it('rejects a Windows device path in engine zips and extracts ordinary library names', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atomic-flm-zip-'))
  try {
    const archive = join(dir, 'build.zip')
    await writeFile(archive, makeZip([{ name: 'lib/qwen3_npu.dll', data: Buffer.from('lib') }]))
    await extractArchive(archive, join(dir, 'out'), true)
    expect(await readFile(join(dir, 'out/lib/qwen3_npu.dll'), 'utf8')).toBe('lib')
    await writeFile(archive, makeZip([{ name: 'lib/con.dll', data: Buffer.from('bad') }]))
    await expect(extractArchive(archive, join(dir, 'out'), true)).rejects.toThrow(
      'Unsafe engine archive entry'
    )
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

it.skipIf(process.platform === 'win32')(
  'extracts Strata sibling links but refuses external links before execution',
  async () => {
    const dir = await mkdtemp(join(tmpdir(), 'atomic-strata-archive-'))
    try {
      await writeFile(join(dir, 'python3.12'), 'packaged Python')
      await symlink('python3.12', join(dir, 'python3'))
      const archive = join(dir, 'bundle.tar.gz')
      await tarCreate({ cwd: dir, file: archive, gzip: true }, ['python3.12', 'python3'])
      await extractArchive(archive, join(dir, 'good'), 'sibling-symlinks')
      expect(await readFile(join(dir, 'good/python3'), 'utf8')).toBe('packaged Python')
      await rm(join(dir, 'python3'))
      await symlink('../outside', join(dir, 'python3'))
      await tarCreate({ cwd: dir, file: archive, gzip: true }, ['python3.12', 'python3'])
      await expect(extractArchive(archive, join(dir, 'bad'), 'sibling-symlinks')).rejects.toThrow(
        'Unsafe engine archive entry'
      )
      expect(await exists(join(dir, 'bad/python3'))).toBe(false)
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  }
)

it.skipIf(process.platform === 'win32')('omits only the requested terminal database tree', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atomic-linux-strata-archive-'))
  const source = join(dir, 'source')
  const omitted = 'python/share/terminfo'
  try {
    await mkdir(join(source, omitted, 'a'), { recursive: true })
    await writeFile(join(source, omitted, 'a', 'ansi'), 'terminal data')
    await mkdir(join(source, omitted + '-keep'))
    await writeFile(join(source, omitted + '-keep', 'data'), 'keep')
    await symlink('../a/ansi', join(source, omitted, 'ansi'))
    const archive = join(dir, 'control.tar.gz')
    await tarCreate({ cwd: source, file: archive, gzip: true }, ['.'])

    const output = join(dir, 'output')
    await extractArchive(archive, output, 'sibling-symlinks', omitted)
    expect(await exists(join(output, omitted))).toBe(false)
    expect(await readFile(join(output, omitted + '-keep', 'data'), 'utf8')).toBe('keep')
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})
