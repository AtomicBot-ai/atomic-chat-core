import { mayaLaunchOptions, parseMayaSettings } from '../settings/index.js'
import { stat } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { freemem } from 'node:os'
import { contextLengthExceededError } from '../server/public/index.js'
import { AtomicCoreError } from '../contracts/index.js'
import { sha256File } from '../downloads/index.js'
import type { DataLayout } from '../config/index.js'
import {
  atomicDevice,
  type AtomicFilePin,
  type AtomicQuant,
  type AtomicVariant,
  type Build,
} from '../engine-builds/index.js'
import { ModelRegistry, ggufShardSetPaths } from '../models/index.js'
import type { ModelEntry } from '../models/index.js'
import { nativeLibraryEnv, type EmitFn, type GpuClaimHook } from '../runtime/shared/index.js'
import { StrataRuntime, type StrataHostFacts } from '../runtime/strata/index.js'
import { planContextWindow } from '../runtime/llamacpp/index.js'
import {
  AtomicProcess,
  QwenTokenizer,
  exposeAtomicEngine,
  prepareMayaPack,
  type MayaInputs,
  type MayaWorker,
} from '../runtime/atomic-engine/index.js'

interface Options {
  native?: (...args: ConstructorParameters<typeof AtomicProcess>) => AtomicProcess
  layout: DataLayout
  build(): Promise<Build | undefined>
  facts(): Promise<StrataHostFacts>
  settings(): Record<string, unknown>
  platform: NodeJS.Platform
  env: NodeJS.ProcessEnv
  claimGpu: GpuClaimHook
  emit: EmitFn
  trustedHosts: string[]
  log?: (level: 'info' | 'warn', message: string) => void
}
const incompatible = (message: string): never => {
  throw new AtomicCoreError('MODEL_INCOMPATIBLE', message)
}
function weightSets(q: AtomicQuant) {
  return [q.weights, ...(q.alternativeWeights ?? [])]
}

function quantFor(v: AtomicVariant, entry: ModelEntry) {
  // Different expert quantizations can share a tokenizer-only first shard.
  const exact = v.quants.find((q) => q.model_id === entry.id)
  if (exact) return exact
  const byName = entry.id.includes('/') ? [] : v.quants.filter((q) => q.model_id.endsWith('/' + entry.id))
  if (byName.length === 1) return byName[0]
  if (!entry.yml.model_sha256) return
  const digest = entry.yml.model_sha256.toLowerCase()
  const byDigest = v.quants.filter((q) => weightSets(q).some((set) => set[0]?.sha256 === digest))
  return byDigest.length === 1 ? byDigest[0] : undefined
}

function contextPlan(
  device: StrataHostFacts['devices'][number],
  quant: AtomicVariant['quants'][number],
  mtp: boolean
) {
  if (quant.runtime === 'maya-ds4') {
    // Most experts and Engram are file-backed. The worker validates larger explicit windows.
    const recommendedCtx = Math.min(
      quant.context_length,
      device.memoryBytes >= 24 * 2 ** 30 && freemem() >= 8 * 2 ** 30 ? 8192 : 4096
    )
    return {
      recommendedCtx,
      maxCtx: quant.context_length,
      trainedCtx: quant.context_length,
      basis: 'gpu' as const,
    }
  }
  // Qwen4's FP16 trunk uses 30 KiB per token, the embedded draft adds 3 KiB.
  // The prompt selection buffer can add one float per four tokens for each of 2048 rows.
  const kvBytesPerToken = (mtp ? 33 : 30) * 1024
  return planContextWindow({
    device: device.unified
      ? { kind: 'unified', totalMemoryBytes: device.memoryBytes, budgetBytes: device.memoryBytes * 0.75 }
      : { kind: 'gpu', freeVramBytes: device.memoryBytes, freeSystemBytes: freemem() },
    weightsBytes: quant.resident_weight_bytes ?? quant.weights.reduce((sum, weight) => sum + weight.size, 0),
    trainedCtx: quant.context_length,
    kvBytesAt: (ctx) => ctx * (kvBytesPerToken + 2048),
    kvBytesPerToken,
    floorCtx: 16384,
  })!
}

export function wireAtomicEngine(o: Options) {
  const registry = new ModelRegistry(o.layout, 'atomic-engine')
  const verified = new Map<string, string>()
  async function matchingPins(
    path: string,
    pins: AtomicFilePin[],
    verify: boolean,
    signal?: AbortSignal,
    large = false
  ) {
    const s = await stat(path, { bigint: true }).catch(() => undefined)
    if (!s?.isFile()) return []
    const candidates = pins.filter((p) => BigInt(p.size) === s.size)
    if (!candidates.length || !verify) return candidates
    const key = [s.dev, s.ino, s.ctimeNs, s.mtimeNs, s.size].join(':')
    const cached = verified.get(path)
    if (!cached?.startsWith(key + ':')) {
      const digest = await sha256File(path, signal, large ? 4 * 1024 * 1024 : undefined)
      verified.set(path, key + ':' + digest)
    }
    return candidates.filter((p) => verified.get(path) === key + ':' + p.sha256)
  }
  async function checkFile(...args: Parameters<typeof matchingPins>) {
    return (await matchingPins(...args)).length > 0
  }
  async function describe(
    v: AtomicVariant,
    entry: ModelEntry,
    device: StrataHostFacts['devices'][number],
    mtp: boolean,
    verify = false,
    signal?: AbortSignal,
    options: Record<string, unknown> = {}
  ) {
    const q = quantFor(v, entry)
    if (!q || entry.yml.embedding) return
    const { modelPath, mmprojPath } = registry.resolvePaths(entry.yml)
    const shards = ggufShardSetPaths(modelPath)
    const maya = q.runtime === 'maya-ds4'
    const inputs: MayaInputs = { weights: shards, engram: [] }
    if (maya) {
      if (!v.maya_executable) return
      const dir = dirname(modelPath)
      for (const pin of q.engram ?? []) {
        const path = join(dir, pin.name)
        if (!(await checkFile(path, [pin], verify, signal, true))) return
        inputs.engram.push(path)
      }
      // A shared Engram can replace the trailing shard(s) omitted by some quantizers.
      if (inputs.engram.length && shards.length === q.weights.length + inputs.engram.length)
        shards.splice(q.weights.length)
      const projector = q.projectors?.[0],
        draft = q.dspark?.[0]
      if (projector) {
        const path = mmprojPath ?? join(dir, projector.name)
        if (await checkFile(path, [projector], false)) {
          if (verify && options.vision !== false && !(await checkFile(path, [projector], true, signal, true)))
            return incompatible('Maya projector checksum mismatch.')
          inputs.mmproj = path
        }
      }
      if (draft) {
        const path = join(dir, draft.name)
        if (await checkFile(path, [draft], false)) {
          if (verify && options.dspark === true && !(await checkFile(path, [draft], true, signal, true)))
            return incompatible('DSpark checksum mismatch.')
          inputs.dspark = path
        }
      }
    }
    const recorded = entry.yml.model_sha256?.toLowerCase()
    let sets = weightSets(q).filter(
      (set) =>
        set.length === shards.length && (!q.alternativeWeights || !recorded || set[0]?.sha256 === recorded)
    )
    if (!sets.length) return
    if (verify && maya) {
      if (options.dspark === true && !inputs.dspark)
        return incompatible('Missing or incompatible DSpark GGUF.')
      if (options.vision === true && !inputs.mmproj)
        return incompatible('Missing or incompatible DeepSeek projector.')
    }
    for (const [i, path] of shards.entries()) {
      if (verify && maya) o.log?.('info', 'Checking Maya GGUF ' + (i + 1) + '/' + shards.length)
      // Each surviving set must match the entire prefix, even when revisions share a shard.
      const matches = await matchingPins(
        path,
        sets.map((set) => set[i]!),
        verify,
        signal,
        maya || !!q.alternativeWeights
      )
      sets = sets.filter((set) => matches.includes(set[i]!))
      if (!sets.length) return
    }
    const weights = sets[0]!
    return {
      ...(maya ? { runtime: q.runtime, inputs } : {}),
      id: entry.id,
      name: entry.yml.name,
      path: shards[0]!,
      sizeBytes: [...weights, ...(q.engram ?? [])].reduce((sum, p) => sum + p.size, 0),
      contextLength: q.context_length,
      contextPlan: contextPlan(device, { ...q, weights }, mtp && q.mtp),
      capabilities: {
        chat: true as const,
        tools: q.tools,
        reasoning: q.reasoning,
        vision: !!inputs.mmproj,
        ...(maya ? { dspark: !!inputs.dspark } : {}),
        structured_output: false,
        mtp: q.mtp,
      },
    }
  }
  async function check(raw: unknown) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw))
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Expected an Atomic Engine model check.')
    const { model_id: id } = raw as { model_id?: unknown }
    if (id !== undefined && typeof id !== 'string')
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid model ID.')
    const [b, h] = await Promise.all([o.build(), o.facts()])
    const supported_host =
      (h.os === 'macos' && h.arch === 'arm64' && h.devices.some((d) => d.vendor === 'apple')) ||
      (['linux', 'windows'].includes(h.os) &&
        h.arch === 'x64' &&
        h.devices.some((d) => d.vendor === 'nvidia'))
    const v = b?.atomicVariant
    const device = v && atomicDevice(v, h)
    if (!v || !device) return { supported_host, models: [], quants: [] }
    const entries = id
      ? [await registry.find(id as string)].filter((e) => e !== undefined)
      : await registry.listChatModels()
    const mtp = o.settings().mtp !== false
    const rows = await Promise.all(entries.map((e) => describe(v, e, device, mtp)))
    return {
      supported_host,
      quants: v.quants.map((q) => q.model_id),
      models: rows
        .filter((m) => m !== undefined)
        .map((model) => {
          const { inputs: _, ...visible } = model
          const activeContextLength = runtime.routePolicy(model.id)?.contextLength
          return activeContextLength ? { ...visible, activeContextLength } : visible
        }),
    }
  }
  const runtime = new StrataRuntime({
    provider: 'atomic-engine',
    claimGpu: o.claimGpu,
    emit: o.emit,
    prepare: async (modelId, _generation, opts, signal) => {
      const build = await o.build(),
        v = build?.atomicVariant
      if (!build || !v)
        throw new AtomicCoreError(
          'BINARY_NOT_FOUND',
          'Install a compatible Atomic Engine release before loading the model.'
        )
      const device = atomicDevice(v, await o.facts())
      if (!device) return incompatible('The installed Atomic Engine build does not support this device.')
      const settings = { ...o.settings(), ...opts.overrides }
      for (const key of ['dspark', 'vision'])
        if (settings[key] !== undefined && typeof settings[key] !== 'boolean')
          throw new AtomicCoreError('INVALID_ARGUMENT', 'Expected a boolean for ' + key + '.')
      const requested = parseMayaSettings(opts.overrides ?? {}, true)
      if (!settings.dspark && (requested.dspark_conf !== undefined || requested.dspark_vram !== undefined))
        throw new AtomicCoreError('INVALID_ARGUMENT', 'DSpark tuning requires DSpark to be enabled.')
      const model = await describe(
        v,
        await registry.get(modelId),
        device,
        settings.mtp !== false,
        true,
        signal,
        settings
      )
      if (!model) return incompatible('The GGUF files do not match a supported Atomic Engine quantization.')
      const configured = Number(settings.context_length ?? 0)
      const context = configured === 0 ? model.contextPlan.recommendedCtx : configured
      const timeout = Number(opts.timeoutSecs ?? settings.timeout ?? 300)
      if (
        !Number.isSafeInteger(context) ||
        context < 1 ||
        context > model.contextLength ||
        !Number.isSafeInteger(timeout) ||
        timeout < 1 ||
        timeout > 86400
      )
        throw new AtomicCoreError('INVALID_ARGUMENT', 'Invalid Atomic Engine context or timeout.')
      if (opts.overrides?.mtp === true && !model.capabilities.mtp)
        return incompatible('This quantization does not support MTP on the selected build.')
      if (settings.dspark === true && !model.inputs?.dspark)
        return incompatible('A pinned DSpark GGUF is required.')
      if (settings.vision === true && !model.inputs?.mmproj)
        return incompatible('A pinned DeepSeek projector is required.')
      const maya = model.inputs
      let launchEnv = o.env
      let args: string[]
      let exe = join(build.dir, v.executable)
      let worker: MayaWorker | undefined
      if (maya) {
        const tuning = mayaLaunchOptions(parseMayaSettings(settings), settings.dspark === true)
        launchEnv = { ...o.env, ...tuning.env }
        exe = join(build.dir, v.maya_executable!)
        if (settings.dspark !== true) delete maya.dspark
        if (settings.vision === false) delete maya.mmproj
        model.capabilities.vision = !!maya.mmproj
        const root = join(o.layout.provider('atomic-engine').cacheDir!, 'maya-ds4')
        const cwd = await prepareMayaPack(maya, root, exe, v.engine.sha256, o.platform, o.env, signal).catch(
          (cause: unknown) => {
            signal.throwIfAborted()
            throw new AtomicCoreError(
              'MODEL_LOAD_FAILED',
              'Maya pack preparation failed.',
              cause instanceof Error ? cause.message : String(cause),
              { cause }
            )
          }
        )
        worker = {
          exe,
          cwd,
          dspark: !!maya.dspark,
          vision: !!maya.mmproj,
          env: await nativeLibraryEnv(exe, o.platform, o.env),
          log: (message: string) => o.log?.('info', message),
        }
        args = [
          '--pack',
          '.',
          '--serve',
          '--eos',
          '1',
          '--profile-readonly',
          '--mmap-experts',
          'on',
          '--max-context',
          String(context),
          '--dspark',
          worker.dspark ? 'on' : 'none',
          '--vision',
          worker.vision ? 'on' : 'off',
          ...tuning.args,
        ]
      } else {
        if (Object.keys(requested).length)
          throw new AtomicCoreError('INVALID_ARGUMENT', 'Maya tuning requires a DeepSeek model.')
        const draftArgs =
          settings.mtp !== false && model.capabilities.mtp ? v.mtp_args : (v.mtp_off_args ?? [])
        args = ['--serve', ...v.args, ...draftArgs].map((arg) =>
          arg === '{weights}' ? model.path : arg === '{context}' ? String(context) : arg
        )
      }
      const native = (o.native ?? ((...args) => new AtomicProcess(...args)))(
        exe,
        args,
        context,
        o.platform,
        launchEnv,
        device.ordinal,
        ...(worker ? ([worker] as const) : ([] as const))
      )
      const tokenizer = await QwenTokenizer.load(model.path, !!maya)
      return {
        build: build.dir,
        gpuId: device.id,
        modelPath: model.path,
        timeoutMs: timeout * 1000,
        owner: native,
        policy: {
          routes: [
            { method: 'GET', path: '/v1/models' },
            { method: 'POST', path: '/v1/chat/completions' },
          ],
          tools: model.capabilities.tools,
          structuredOutput: false,
          contextLength: context,
          mapError: contextLengthExceededError,
        },
        expose: () =>
          exposeAtomicEngine(native, tokenizer, modelId, context, model.capabilities, o.trustedHosts, worker),
      }
    },
  })
  return { runtime, registry, check }
}
