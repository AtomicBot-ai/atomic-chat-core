import { createHash } from 'node:crypto'
import { spawn, type ChildProcess } from 'node:child_process'
import { once } from 'node:events'
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rename, rm, symlink, writeFile } from 'node:fs/promises'
import { get as httpGet, request as httpRequest } from 'node:http'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { c as tarCreate } from 'tar'
import { expect, it, vi } from 'vitest'
import fixture from '../fixtures/splash/manifest.json' with { type: 'json' }
import { APP_BIN, BIN, CORE_VERSION, control, startDaemon } from '../helpers/compiled-core.js'
import { nodeLauncher, startReleaseMirror } from '../helpers/engine-builds-mirror.js'

const hash = (value: string | Buffer) => createHash('sha256').update(value).digest('hex')

const fakeSplash = `
import fs from 'node:fs'
import http from 'node:http'
import path from 'node:path'
const args = process.argv.slice(2)
const opt = (key) => args[args.indexOf(key) + 1]
if (!args.includes('-m')) {
  const raw = args.at(-1)
  if (raw.startsWith('{')) {
    const plan = JSON.parse(raw)
    const prepared = path.join(plan.models, 'verified')
    fs.mkdirSync(prepared)
    fs.writeFileSync(path.join(prepared, 'model.json'), JSON.stringify({family: 'Qwen4-35B-A3B'}))
    console.log(JSON.stringify(prepared))
  }
  process.exit(0)
}
if (process.env.PYTHONNOUSERSITE !== '1' || process.env.HF_HUB_OFFLINE !== '1'
  || process.env.HF_TOKEN || !args.includes('--no-webui')) process.exit(2)
const adapter = opt('--loop-adapter')
if (!adapter.endsWith('/adapter/mlx/default_t2')
  || fs.readFileSync(path.join(adapter, 'loop_adapter_mlx.json'), 'utf8') !== '{}'
  || fs.readFileSync(path.join(adapter, 'loop_adapter_mlx.safetensors'), 'utf8') !== 'fixture adapter') {
  process.exit(3)
}
const key = process.env.SPLASH_API_KEY
const model = opt('--model')
const port = Number(opt('--port'))
const disconnect = path.join(path.dirname(opt('--serve-record')), 'disconnect')
const phase = (p) => fs.writeFileSync(opt('--serve-record'), JSON.stringify({ pid: process.pid, phase: p }))
phase('warming')
const server = http.createServer((req, res) => {
  const reply = (status, data) => res.writeHead(status, {'content-type':'application/json'}).end(JSON.stringify(data))
  if (req.headers.authorization !== 'Bearer ' + key) return reply(401, {})
  if (req.url === '/ready') return reply(200, {ready: true})
  if (req.url === '/status') return reply(200, {
    instance: {id:'1234567890abcdefabcdef12', pid:process.pid, model, host:'127.0.0.1', port},
    capabilities:{max_context_tokens:4096}, vision:true, reasoning_switch:true, tool_calls:{}, structured_output:{},
  })
  if (req.url === '/v1/chat/completions') {
    let body = ''
    req.on('data', (chunk) => { body += chunk })
    return req.on('end', () => {
      const request = JSON.parse(body)
      const cancelled = fs.existsSync(disconnect)
      res.writeHead(200, {'content-type':'text/event-stream'})
      const frame = (value) => res.write('data: ' + JSON.stringify(value) + '\\n\\n')
      frame({choices:[{delta:{content:'splash',reasoning_content:'planning',
        tool_calls:[{index:0,function:{name:'lookup',arguments:'{}'}}]}}], fixture:request, cancelled})
      if (request.messages[0]?.content === 'hold') {
        return res.on('close', () => fs.writeFileSync(disconnect, 'cancelled'))
      }
      frame({choices:[],usage:{prompt_tokens:4,completion_tokens:3,total_tokens:7}})
      res.end('data: [DONE]\\n\\n')
    })
  }
  return reply(404, {})
})
server.listen(port, '127.0.0.1', () => phase('ready'))
process.on('SIGTERM', () => server.close(() => process.exit(0)))
setInterval(() => {
  try { process.kill(Number(process.env.SPLASH_APP_PID), 0) }
  catch { process.exit(0) }
}, 100).unref()
`

it.skipIf(
  process.platform !== 'darwin' || process.arch !== 'arm64' || !existsSync(BIN) || !existsSync(APP_BIN)
)(
  'runs Splash chat and recovers its owned process without deleting Strata sources or a shared draft',
  async ({ skip }) => {
    const data = await mkdtemp(join(tmpdir(), 'atomic-splash-e2e-'))
    const daemons: ChildProcess[] = []
    const mirror = await startReleaseMirror()
    try {
      const fixtureScript = join(data, 'fake-splash-server.mjs')
      await writeFile(fixtureScript, fakeSplash)
      const release = structuredClone(fixture.releases[0]!)
      const work = join(data, 'archive-src')
      const root = join(work, release.bundle.root)
      const files: Record<string, string> = {
        'release.json': JSON.stringify({ version: '1.8.0' }),
        'engine/splash': '#!/bin/sh\nexit 0\n',
        'python/bin/python3.13': '#!/bin/sh\n' + nodeLauncher(fixtureScript, {}),
      }
      for (const notice of Object.values(release.notices)) {
        files[notice.path] = notice.license
        notice.sha256 = hash(notice.license)
      }
      for (const [path, content] of Object.entries(files)) {
        await mkdir(dirname(join(root, path)), { recursive: true })
        await writeFile(join(root, path), content, { mode: 0o755 })
      }
      await symlink('python3.13', join(root, release.entrypoints.python))
      const archive = join(data, 'splash.tar.gz')
      await tarCreate({ gzip: true, cwd: work, file: archive }, [release.bundle.root])
      const payload = await readFile(archive)
      release.bundle = {
        ...release.bundle,
        url: 'https://mirror.atomic.invalid/splash.tar.gz',
        sha256: hash(payload),
        size: payload.length,
        unpacked_bytes: Object.values(files).reduce((sum, content) => sum + Buffer.byteLength(content), 0),
      }
      mirror.serve('/splash.tar.gz', payload)
      const manifestPath = join(data, 'splash-manifest.json')
      await writeFile(manifestPath, JSON.stringify({ schema_version: 1, releases: [release] }))
      const { ready, child } = await startDaemon(
        data,
        daemons,
        [],
        {
          ATOMIC_SPLASH_MANIFEST_URL: pathToFileURL(manifestPath).href,
          HF_TOKEN: 'fixture-isolation',
        },
        APP_BIN
      )
      expect(ready.version).toBe(CORE_VERSION)
      const daemonEnv = { ATOMIC_SPLASH_MANIFEST_URL: pathToFileURL(manifestPath).href }
      const post = (path: string, value: unknown) =>
        control(data, ready, path, { method: 'POST', body: JSON.stringify(value) })
      const catalog = (await (await post('/engine-builds/splash/catalog', {})).json()) as {
        host_backend_id: string | null
      }
      if (catalog.host_backend_id === null) return skip()
      expect(catalog).toMatchObject({ host_backend_id: 'macos-arm64', manifest: { tag: release.release_id } })
      const install = await post('/engine-builds/splash/install', { task_id: 'install', proxy: mirror.proxy })
      expect(await install.json()).toMatchObject({ installed: true, build: { tag: release.release_id } })

      async function source(group: string, role: string, name: string, body: string) {
        const path = join(data, group, name)
        await mkdir(dirname(path), { recursive: true })
        await writeFile(path, body)
        return {
          group,
          role,
          relative_path: name,
          local_path: path,
          size: Buffer.byteLength(body),
          sha256: hash(body),
        }
      }
      const descriptor = {
        model_id: 'fixture-qwen',
        variant_id: 'q4',
        owner: {
          provider: 'external',
          model_id: 'original-qwen',
          variant_id: 'q4',
        },
        family: 'Qwen4-35B-A3B',
        format: 'gguf',
        quant: 'Q4_K_M',
        language_only: true,
        files: [
          await source('target', 'weight', 'model.gguf', 'GGUF'),
          await source('draft', 'config', 'config.json', '{}'),
          await source('draft', 'weight', 'model.safetensors', 'fixture weight'),
          await source('adapter', 'config', 'mlx/default_t2/loop_adapter_mlx.json', '{}'),
          await source('adapter', 'weight', 'mlx/default_t2/loop_adapter_mlx.safetensors', 'fixture adapter'),
        ],
      }
      const separatedAdapter = {
        ...descriptor,
        files: descriptor.files.map((file) =>
          file.group === 'adapter' && file.role === 'weight'
            ? { ...file, relative_path: 'mlx/other/loop_adapter_mlx.safetensors' }
            : file
        ),
      }
      const invalidAdapter = await post('/models/splash/check', { descriptor: separatedAdapter })
      expect(await invalidAdapter.json()).toMatchObject({
        compatibility: 'incompatible',
        reasons: [expect.stringContaining('in the same folder')],
      })
      const check = (await (await post('/models/splash/check', { descriptor })).json()) as {
        fingerprint: string | null
        draft_key: string
      }
      expect(check.fingerprint).toMatch(/^[a-f0-9]{64}$/)
      const operation = (await (
        await post('/models/splash/prepare', {
          request_id: 'prepare',
          descriptor,
          expected_fingerprint: check.fingerprint,
        })
      ).json()) as { operation_id: string }
      await vi.waitFor(
        async () => {
          const state = await (
            await control(data, ready, '/models/splash/operations/' + operation.operation_id)
          ).json()
          expect(state).toMatchObject({ phase: 'installed' })
        },
        { timeout: 5000 }
      )
      const inherited = await source('legacy', 'weight', 'old-q8.gguf', 'GGUF')
      const legacyModel = join(data, 'strata', 'models', 'legacy-qwen')
      await mkdir(legacyModel, { recursive: true })
      await writeFile(
        join(legacyModel, 'model.yml'),
        `name: Legacy Qwen\nmodel_path: ${JSON.stringify(inherited.local_path)}\nsize_bytes: 4\n`
      )
      const reused = {
        ...descriptor,
        variant_id: descriptor.variant_id,
        quant: 'Q8_0',
        owner: { provider: 'strata', model_id: 'legacy-qwen', variant_id: 'q8' },
        files: [{ ...inherited, group: 'target' }, ...descriptor.files.slice(1)],
      }
      const checkReused = (await (await post('/models/splash/check', { descriptor: reused })).json()) as {
        fingerprint: string | null
        draft_key: string
        owner_version: string
      }
      expect(checkReused.fingerprint).toMatch(/^[a-f0-9]{64}$/)
      expect(checkReused.fingerprint).not.toBe(check.fingerprint)
      expect(checkReused.draft_key).toBe(check.draft_key)
      expect(checkReused.owner_version).toMatch(/^[a-f0-9]{64}$/)
      const second = (await (
        await post('/models/splash/prepare', {
          request_id: 'reuse-strata',
          descriptor: reused,
          expected_fingerprint: checkReused.fingerprint,
        })
      ).json()) as { operation_id: string }
      await vi.waitFor(async () => {
        expect(
          await (await control(data, ready, '/models/splash/operations/' + second.operation_id)).json()
        ).toMatchObject({ phase: 'installed' })
      })
      type ListedBinding = { owner: { provider: string }; launch_id: string }
      const bindings = async (daemon: typeof ready) =>
        ((await (await control(data, daemon, '/snapshot')).json()) as { splash_bindings: ListedBinding[] })
          .splash_bindings
      const installed = await bindings(ready)
      const firstId = installed.find(({ owner }) => owner.provider === 'external')!.launch_id
      const secondId = installed.find(({ owner }) => owner.provider === 'strata')!.launch_id
      expect(firstId).not.toBe(secondId)
      type Load = {
        session: { port: number; api_key: string; model_path: string; pid: number; generation: string }
      }
      const load = async (id: string) => {
        const response = await post(`/models/splash/${encodeURIComponent(id)}/load`, {})
        expect(response.status, await response.clone().text()).toBe(200)
        return (await response.json()) as Load
      }
      const invalid = await post(`/models/splash/${encodeURIComponent(firstId)}/load`, {
        overrides: { context_length: -1 },
      })
      expect(invalid.status).toBe(400)
      expect(await invalid.json()).toMatchObject({ error: { code: 'INVALID_ARGUMENT' } })
      const loaded = await load(firstId)
      const status = (await (
        await post('/models/splash/check', {
          model_id: descriptor.model_id,
          variant_id: 'q4',
          owner: descriptor.owner,
        })
      ).json()) as { memory: unknown }
      expect(status.memory).toMatchObject({ source: 'splash-status', max_context_tokens: 4096 })
      expect(loaded).toMatchObject({ session: { model_id: firstId } })
      const target = `http://127.0.0.1:${loaded.session.port}`
      const headers = {
        'content-type': 'application/json',
        'authorization': 'Bearer ' + loaded.session.api_key,
      }
      expect((await fetch(target + '/status', { headers })).status).toBe(404)
      const send = (request: unknown, extraHeaders?: Record<string, string>) =>
        fetch(target + '/v1/chat/completions', {
          method: 'POST',
          headers: { ...headers, ...extraHeaders },
          body: JSON.stringify(request),
        })
      const request = {
        model: 'fixture-qwen',
        stream: true,
        messages: [
          {
            role: 'user',
            content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AA==' } }],
          },
        ],
        tools: [{ type: 'function', function: { name: 'lookup', parameters: { type: 'object' } } }],
        reasoning_effort: 'high',
        response_format: { type: 'json_schema', json_schema: { name: 'result', schema: { type: 'object' } } },
      }
      expect((await send(request, { authorization: 'Bearer wrong-key' })).status).toBe(401)
      const hostRefusal = await new Promise<number | undefined>((resolve, reject) => {
        httpGet(target + '/v1/models', { headers: { ...headers, host: 'outside.example' } }, (response) => {
          response.resume()
          resolve(response.statusCode)
        }).on('error', reject)
      })
      expect(hostRefusal).toBe(403)
      const chat = await send(request)
      expect(chat.status).toBe(200)
      const stream = await chat.text()
      const frames = stream.split('\n').filter((line) => line.startsWith('data: '))
      expect(JSON.parse(frames[0]!.slice(6))).toMatchObject({
        fixture: request,
        choices: [
          { delta: { reasoning_content: 'planning', tool_calls: [{ function: { name: 'lookup' } }] } },
        ],
      })
      expect(JSON.parse(frames[1]!.slice(6))).toMatchObject({ usage: { total_tokens: 7 } })
      expect(frames.at(-1)).toBe('data: [DONE]')
      await new Promise<void>((resolve, reject) => {
        const heldChat = httpRequest(
          target + '/v1/chat/completions',
          { method: 'POST', headers },
          (response) => {
            response.once('data', () => {
              heldChat.destroy()
              resolve()
            })
            response.once('error', reject)
          }
        )
        heldChat.on('error', reject)
        heldChat.end(
          JSON.stringify({
            model: 'fixture-qwen',
            stream: true,
            messages: [{ role: 'user', content: 'hold' }],
          })
        )
      })
      await vi.waitFor(
        async () => {
          expect(await (await send(request)).text()).toContain('"cancelled":true')
        },
        { timeout: 2500 }
      )
      const selected = await load(secondId)
      expect(selected).toMatchObject({ session: { model_id: secondId } })
      const server = await post('/server/start', { port: 0 })
      expect(server.status, await server.clone().text()).toBe(200)
      const { port } = (await server.json()) as { port: number }
      for (const model of [secondId, descriptor.model_id]) {
        const reply = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ ...request, model }),
        })
        expect(reply.status, await reply.clone().text()).toBe(200)
        const firstFrame = (await reply.text()).split('\n').find((line) => line.startsWith('data: '))
        expect(JSON.parse(firstFrame!.slice(6))).toMatchObject({ fixture: { model: descriptor.model_id } })
      }
      expect(selected.session.generation).not.toBe(loaded.session.generation)
      expect(selected.session.model_path).not.toBe(loaded.session.model_path)
      const foreign = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' })
      daemons.push(foreign)
      const lost = once(child, 'exit')
      expect(child.kill('SIGKILL')).toBe(true)
      await lost
      await vi.waitFor(
        () => {
          expect(() => process.kill(-selected.session.pid, 0)).toThrow(/ESRCH/)
        },
        { timeout: 5000 }
      )
      expect(() => process.kill(foreign.pid!, 0)).not.toThrow()
      const resumed = await startDaemon(data, daemons, [], daemonEnv, APP_BIN)
      const recoveredPost = (path: string, value: unknown) =>
        control(data, resumed.ready, path, { method: 'POST', body: JSON.stringify(value) })
      expect(await bindings(resumed.ready)).toEqual(installed)
      const moved = join(data, 'moved-external-qwen')
      await mkdir(moved)
      await writeFile(join(moved, 'model.gguf'), 'BAD!')
      const externalSource = descriptor.files.find(({ group }) => group === 'target')!.local_path
      await rename(externalSource, join(moved, 'previous.gguf'))
      const rebindLookup = { launch_id: firstId, fingerprint: check.fingerprint, folder: moved }
      const missing = await recoveredPost('/models/splash/check', {
        model_id: descriptor.model_id,
        variant_id: descriptor.variant_id,
        owner: descriptor.owner,
      })
      expect(await missing.json()).toMatchObject({ missing_roles: ['weight'], fingerprint: null })
      const plannedRecovery = await recoveredPost('/models/splash/rebind-plan', rebindLookup)
      expect(plannedRecovery.status, await plannedRecovery.clone().text()).toBe(200)
      const rebind = (await plannedRecovery.json()) as { descriptor: typeof descriptor; rebind_from: string }
      const replacementCheck = await recoveredPost('/models/splash/check', { descriptor: rebind.descriptor })
      const { fingerprint: restoredFingerprint } = (await replacementCheck.json()) as { fingerprint: string }
      expect(restoredFingerprint).not.toBe(check.fingerprint)
      const corrupt = await recoveredPost('/models/splash/prepare', {
        request_id: 'repair-external-corrupt',
        ...rebind,
        expected_fingerprint: restoredFingerprint,
      })
      expect(corrupt.status, await corrupt.clone().text()).toBe(202)
      const { operation_id: corruptId } = (await corrupt.json()) as { operation_id: string }
      await vi.waitFor(async () => {
        expect(
          await (await control(data, resumed.ready, '/models/splash/operations/' + corruptId)).json()
        ).toMatchObject({ phase: 'failed', error: { code: 'MODEL_FILE_CORRUPT' } })
      })
      expect(await bindings(resumed.ready)).toEqual(installed)
      await writeFile(join(moved, 'model.gguf'), 'GGUF')
      const repair = await recoveredPost('/models/splash/prepare', {
        request_id: 'repair-external',
        ...rebind,
        expected_fingerprint: restoredFingerprint,
      })
      expect(repair.status, await repair.clone().text()).toBe(202)
      const { operation_id: repairId } = (await repair.json()) as { operation_id: string }
      await vi.waitFor(async () => {
        expect(
          await (await control(data, resumed.ready, '/models/splash/operations/' + repairId)).json()
        ).toMatchObject({ phase: 'installed', result: { fingerprint: restoredFingerprint } })
      })
      expect(
        (await bindings(resumed.ready)).find(({ owner }) => owner.provider === 'external')?.launch_id
      ).toBe(firstId)
      const restored = await recoveredPost('/models/splash/' + encodeURIComponent(firstId) + '/load', {})
      expect(restored.status, await restored.clone().text()).toBe(200)
      const restoredSession = ((await restored.json()) as Load).session
      const preview = (await (
        await recoveredPost('/models/splash/maintenance', {
          request_id: 'detach',
          action: 'detach',
          owner: descriptor.owner,
          binding: { model_id: descriptor.model_id, variant_id: descriptor.variant_id },
          expected_version: restoredFingerprint,
        })
      ).json()) as { operation_id: string; revision: number; dependencies: unknown[] }
      expect(preview.dependencies).toHaveLength(1)
      const maintenance = '/models/splash/maintenance/' + preview.operation_id
      const permit = (await (
        await recoveredPost(maintenance + '/confirm', {
          revision: preview.revision,
          dependencies: preview.dependencies,
        })
      ).json()) as { permit: string }
      const decision = await recoveredPost(maintenance + '/decide', { permit: permit.permit, ready: true })
      expect(await decision.json()).toMatchObject({ decision: 'commit' })
      const finish = await recoveredPost(maintenance + '/finish', { permit: permit.permit })
      expect(await finish.json()).toMatchObject({ phase: 'finished' })
      expect(existsSync(restoredSession.model_path)).toBe(false)
      expect(existsSync(selected.session.model_path)).toBe(true)
      expect(await readFile(join(moved, 'model.gguf'), 'utf8')).toBe('GGUF')
      expect(await readFile(inherited.local_path, 'utf8')).toBe('GGUF')
      expect(await readFile(join(data, 'draft', 'model.safetensors'), 'utf8')).toBe('fixture weight')
      const removed = await control(
        data,
        resumed.ready,
        '/engine-builds/splash/' + release.release_id + '/macos-arm64',
        { method: 'DELETE' }
      )
      expect(await removed.json()).toEqual({ removed: true })
    } finally {
      for (const daemon of daemons) {
        if (daemon.exitCode !== null || daemon.signalCode !== null) continue
        daemon.kill('SIGTERM')
        await new Promise<void>((done) => {
          daemon.once('exit', () => done())
          setTimeout(() => {
            daemon.kill('SIGKILL')
            done()
          }, 5000).unref()
        })
      }
      await mirror.close()
      await rm(data, { force: true, recursive: true })
    }
  }
)
