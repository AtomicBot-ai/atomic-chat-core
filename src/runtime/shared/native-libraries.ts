import { lstat, readFile, realpath } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative } from 'node:path'

export async function nativeLibraryDirs(exe: string): Promise<string[]> {
  const root = await realpath(dirname(exe))
  const manifest = await readFile(join(root, 'BUILD.json'), 'utf8').catch((error: NodeJS.ErrnoException) => {
    if (error.code === 'ENOENT') return '{}'
    throw error
  })
  const names: unknown = JSON.parse(manifest).lib_dirs
  const dirs = [root]
  if (!Array.isArray(names)) return dirs
  for (const name of names) {
    if (typeof name !== 'string' || isAbsolute(name) || name.split(/[\\/]/).includes('..')) continue
    const dir = join(root, name)
    if (
      (await lstat(dir).then(
        (s) => s.isDirectory(),
        () => false
      )) &&
      relative(root, await realpath(dir)) === relative(root, dir)
    )
      dirs.push(dir)
  }
  return [...new Set(dirs)]
}

export async function nativeLibraryEnv(exe: string, platform: NodeJS.Platform, env: NodeJS.ProcessEnv = {}) {
  const dirs = await nativeLibraryDirs(exe)
  const windows = platform === 'win32'
  const variable = windows
    ? (Object.keys(env).find((k) => k.toLowerCase() === 'path') ?? 'PATH')
    : platform === 'darwin'
      ? 'DYLD_LIBRARY_PATH'
      : 'LD_LIBRARY_PATH'
  const entries = env[variable] ? [...dirs, env[variable]] : dirs
  return { ...env, [variable]: entries.join(windows ? ';' : ':') }
}
