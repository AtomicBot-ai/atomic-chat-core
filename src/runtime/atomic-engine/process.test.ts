import { setTimeout as delay } from 'node:timers/promises'
import { mkdir, writeFile, readFile, lstat } from 'node:fs/promises'
import { makeTmpDataFolder } from '../../../test/helpers/tmp-data-folder.js'
import { resolve } from 'node:path'
import { it, expect } from 'vitest'
import { AtomicProcess, probeDeepSeek, probeDeepSeekQuants } from './process.js'
it.each(['cancel', 'crash'])('ends pending stdio generation on %s and reaps the child', async (mode) => {
  const native = new AtomicProcess(
    process.execPath,
    [resolve('test/fixtures/atomic-engine/native.cjs'), '--serve', '--max-context', '64'],
    64,
    process.platform,
    { ...process.env, ...(mode === 'crash' ? { FIXTURE_CRASH: '1' } : { FIXTURE_HANG: '1' }) }
  )
  try {
    await native.start(2000)
    const deadline = AbortSignal.timeout(3000)
    while ((await native.status()).state === 'starting') await delay(10, undefined, { signal: deadline })
    expect((await native.status()).state).toBe('ready')
    const abort = new AbortController()
    const result = native.generate([1, 2], 5, {}, abort.signal, () => {})
    if (mode === 'crash') await expect(result).rejects.toThrow('exited')
    else {
      await delay(20)
      abort.abort()
      await expect(result).resolves.toEqual({ count: 0, reason: 'cancel' })
    }
  } finally {
    expect(await native.stop()).toBe(true)
  }
})

it.each([1, 262145])('refuses Nano READY outside its negotiated bounds (%i)', async (ready) => {
  const native = new AtomicProcess(
    process.execPath,
    [resolve('test/fixtures/atomic-engine/native.cjs'), '--serve', '--context-cap', '262144'],
    { cap: 262144 },
    process.platform,
    { ...process.env, FIXTURE_NANO_CONTEXT: String(ready) }
  )
  try {
    await native.start(2000)
    const deadline = AbortSignal.timeout(3000)
    while ((await native.status()).state === 'starting') await delay(10, undefined, { signal: deadline })
    expect(['failed', 'stopped']).toContain((await native.status()).state)
    expect(() => native.contextLength).toThrow('not ready')
  } finally {
    await native.stop()
  }
})

function r2Process(info: string, ready: string, context: number | { cap: number } = 8192) {
  const script = `
    console.log(process.argv[1])
    console.log(process.argv[2])
    const lines=require('node:readline').createInterface({input:process.stdin})
    lines.on('line', line=>{
      if(line==='QUIT') process.exit(0)
      if(line==='STOP') return console.log('DONE 2 3 1 2 cancel 0 0 0')
      if(line==='GEN 2 temperature=0 seed=7 0,128804,128822') {
        console.log('T 10')
        console.log('T 11')
      } else if(line==='GEN 1 temperature=0 0,128804,128822') {
        console.log('T 1')
        console.log('DONE 1 3 0 1 stop 0 0 0')
      } else console.log('ERR unexpected command')
    })
  `
  return new AtomicProcess(
    process.execPath,
    ['-e', script, '--', info, ready, '--auto', '--ds41-draft', 'draft.gguf'],
    context,
    process.platform,
    process.env
  )
}

async function r2Ready(native: AtomicProcess) {
  await native.start(2000)
  const deadline = AbortSignal.timeout(3000)
  while ((await native.status()).state === 'starting') await delay(10, undefined, { signal: deadline })
  return (await native.status()).state
}

it.each([
  ['INFO batch_slots=1', 'READY 8192 stop'],
  ['INFO batch_slots=0', 'READY 8192'],
  ['INFO batch_slots=0', 'READY 16384 stop'],
])('rejects incompatible R2 %s and %s', async (info, ready) => {
  const native = r2Process(info, ready)
  try {
    expect(['stopped', 'failed']).toContain(await r2Ready(native))
    expect((await native.status()).error).toBe('Invalid R2 readiness frame.')
  } finally {
    await native.stop()
  }
})

it.each([16, 4096, 8192, 32768, 1048576])('accepts R2 Auto READY at %i positions', async (size) => {
  const native = r2Process('INFO batch_slots=0', 'READY ' + size + ' stop', { cap: 1048576 })
  try {
    expect(await r2Ready(native)).toBe('ready')
    expect(native.contextLength).toBe(size)
  } finally {
    await native.stop()
  }
})

it.each(['15', '1048577', '0008192', '8192.5', '65537'])('refuses invalid R2 Auto READY %s', async (size) => {
  const native = r2Process('INFO batch_slots=0', 'READY ' + size + ' stop', {
    cap: size === '65537' ? 65536 : 2000000,
  })
  try {
    expect(['stopped', 'failed']).toContain(await r2Ready(native))
    expect(() => native.contextLength).toThrow('not ready')
  } finally {
    await native.stop()
  }
})

it('drains R2 tokens after STOP before accepting the next greedy GEN', async () => {
  const native = r2Process('INFO batch_slots=0 bin_tok=1', 'READY 8192 stop')
  try {
    expect(await r2Ready(native)).toBe('ready')
    const ids = [0, 128804, 128822]
    const output: number[] = []
    const cancel = new AbortController()
    const result = await native.generate(ids, 2, { temperature: 0, seed: 7 }, cancel.signal, (id) => {
      output.push(id)
      cancel.abort()
    })
    expect(result).toEqual({ count: 2, reason: 'cancel' })
    expect(
      await native.generate(ids, 1, { temperature: 0 }, new AbortController().signal, (id) => output.push(id))
    ).toEqual({ count: 1, reason: 'stop' })
    expect(output).toEqual([10, 1])
  } finally {
    expect(await native.stop()).toBe(true)
  }
})

it.skipIf(process.platform === 'win32')(
  'R2 supplies a temporary sibling view of directory splits and removes it on exit',
  async () => {
    const data = await makeTmpDataFolder()
    const path = (n: number) => resolve(data.root, 'part-0000' + n + '-of-00007', 'model.gguf')
    const receipt = resolve(data.root, 'receipt')
    const script = `
   const fs=require('node:fs')
   const first=process.argv[process.argv.indexOf('--model')+1]
   for(let i=1;i<=7;i++) if(fs.readFileSync(first.replace('00001-of','0000'+i+'-of'),'utf8')!==String(i)) process.exit(1)
   fs.writeFileSync(process.argv[1],first)
   console.log('READY 8192 stop')
   process.stdin.on('data',()=>process.exit(0))
 `
    const native = new AtomicProcess(
      process.execPath,
      ['-e', script, '--', receipt, '--serve', '--auto', '--model', path(1), '--ds41-draft', 'draft.gguf'],
      8192,
      process.platform,
      process.env
    )
    try {
      for (let i = 1; i <= 7; i++) {
        await mkdir(resolve(path(i), '..'), { recursive: true })
        await writeFile(path(i), String(i))
      }
      expect(await r2Ready(native)).toBe('ready')
      const first = await readFile(receipt, 'utf8')
      expect((await lstat(first)).isSymbolicLink()).toBe(true)
      await native.stop()
      await expect(lstat(first)).rejects.toMatchObject({ code: 'ENOENT' })
      expect(await readFile(path(7), 'utf8')).toBe('7')
    } finally {
      await native.stop()
      await data.cleanup()
    }
  }
)

it.skipIf(process.platform === 'win32')(
  'probes the DeepSeek marker and a single R2 quant line, distinguishing r21 from invalid replies',
  async () => {
    const data = await makeTmpDataFolder()
    const exe = resolve(data.root, 'worker')
    try {
      await writeFile(
        exe,
        `#!/bin/sh
case "$1" in
  --ds41-r2-info) echo 'DS41_POLY 1 B40 VERIFY_SWAP';;
  --ds41-r2-quants)
    if test "$REPLY" = r21; then
      echo "strata-poly: unknown option $1 (run with --help to list supported options)" >&2
      exit 2
    fi
    if test "$REPLY" = broken; then exit 2; fi
    printf '%s\\r\\n' "$REPLY";;
  *) exit 1;;
esac
`,
        { mode: 0o755 }
      )
      expect(await probeDeepSeek(exe, process.platform, {})).toBe('DS41_POLY 1 B40 VERIFY_SWAP')
      const probe = (REPLY: string, signal?: AbortSignal) =>
        probeDeepSeekQuants(exe, process.platform, { REPLY }, signal)
      expect(await probe('IQ2_XXS IQ1_M IQ2_XS Q2_K-Fast')).toEqual([
        'IQ2_XXS',
        'IQ1_M',
        'IQ2_XS',
        'Q2_K-Fast',
      ])
      expect(await probe('IQ2_XXS IQ1_M')).toEqual(['IQ2_XXS', 'IQ1_M'])
      expect(await probe('r21')).toEqual([])
      for (const malformed of ['', 'IQ1_M IQ1_M', 'IQ1_M Q3', 'IQ2_XXS\nIQ2_XS', 'IQ2_XS\n'])
        await expect(probe(malformed)).rejects.toThrow('Invalid R2')
      await expect(probe('broken')).rejects.toThrow()
      await expect(probe('r21', AbortSignal.abort())).rejects.toMatchObject({ name: 'AbortError' })
    } finally {
      await data.cleanup()
    }
  }
)
