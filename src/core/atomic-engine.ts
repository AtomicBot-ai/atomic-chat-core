import { stat } from 'node:fs/promises'
import { join } from 'node:path'
import { freemem } from 'node:os'
import { contextLengthExceededError } from '../server/public/index.js'
import { AtomicCoreError } from '../contracts/index.js'
import { sha256File } from '../downloads/index.js'
import type { DataLayout } from '../config/index.js'
import { atomicDevice, type AtomicFilePin, type AtomicVariant, type Build } from '../engine-builds/index.js'
import { ModelRegistry, ggufShardSetPaths } from '../models/index.js'
import type { ModelEntry } from '../models/index.js'
import { type EmitFn, type GpuClaimHook } from '../runtime/shared/index.js'
import { StrataRuntime, type StrataHostFacts } from '../runtime/strata/index.js'
import { planContextWindow } from '../runtime/llamacpp/index.js'
import { AtomicProcess, QwenTokenizer, exposeAtomicEngine } from '../runtime/atomic-engine/index.js'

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
}
const incompatible = (message: string): never => {
  throw new AtomicCoreError('MODEL_INCOMPATIBLE', message)
}
function quantFor(v: AtomicVariant, entry: ModelEntry) {
  return v.quants.find(
    (q) =>
      q.model_id === entry.id ||
      (!entry.id.includes('/') && q.model_id.endsWith('/' + entry.id)) ||
      (entry.yml.model_sha256 && q.weights[0]?.sha256 === entry.yml.model_sha256)
  )
}

function contextPlan(
  device: StrataHostFacts['devices'][number],
  quant: AtomicVariant['quants'][number],
  mtp: boolean
) {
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
  async function checkFile(path: string, pins: AtomicFilePin[], verify: boolean, signal?: AbortSignal) {
    const s = await stat(path, { bigint: true }).catch(() => undefined)
    if (!s?.isFile()) return false
    const candidates = pins.filter((p) => BigInt(p.size) === s.size)
    if (!candidates.length || !verify) return candidates.length > 0
    const key = [s.dev, s.ino, s.ctimeNs, s.mtimeNs, s.size].join(':')
    if (!candidates.some((p) => verified.get(path) === key + ':' + p.sha256)) {
      const digest = await sha256File(path, signal)
      if (!candidates.some((p) => p.sha256 === digest)) return false
      verified.set(path, key + ':' + digest)
    }
    return true
  }
  async function describe(
    v: AtomicVariant,
    entry: ModelEntry,
    device: StrataHostFacts['devices'][number],
    mtp: boolean,
    verify = false,
    signal?: AbortSignal
  ) {
    const q = quantFor(v, entry)
    if (!q || entry.yml.embedding) return
    const { modelPath } = registry.resolvePaths(entry.yml)
    const shards = ggufShardSetPaths(modelPath)
    if (shards.length !== q.weights.length) return
    for (const [i, path] of shards.entries())
      if (!(await checkFile(path, [q.weights[i]!], verify, signal))) return
    return {
      id: entry.id,
      name: entry.yml.name,
      path: shards[0]!,
      sizeBytes: q.weights.reduce((sum, p) => sum + p.size, 0),
      contextLength: q.context_length,
      contextPlan: contextPlan(device, q, mtp && q.mtp),
      capabilities: {
        chat: true as const,
        tools: q.tools,
        reasoning: q.reasoning,
        vision: false,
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
          const activeContextLength = runtime.routePolicy(model.id)?.contextLength
          return activeContextLength ? { ...model, activeContextLength } : model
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
          'Install a compatible Atomic Engine release before loading Qwen4.'
        )
      const device = atomicDevice(v, await o.facts())
      if (!device) return incompatible('The installed Atomic Engine build does not support this device.')
      const settings = { ...o.settings(), ...opts.overrides }
      const model = await describe(
        v,
        await registry.get(modelId),
        device,
        settings.mtp !== false,
        true,
        signal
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
      const draftArgs = settings.mtp !== false && model.capabilities.mtp ? v.mtp_args : (v.mtp_off_args ?? [])
      const args = ['--serve', ...v.args, ...draftArgs].map((arg) =>
        arg === '{weights}' ? model.path : arg === '{context}' ? String(context) : arg
      )
      const native = (o.native ?? ((...args) => new AtomicProcess(...args)))(
        join(build.dir, v.executable),
        args,
        context,
        o.platform,
        o.env,
        device.ordinal
      )
      const tokenizer = await QwenTokenizer.load(model.path)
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
          exposeAtomicEngine(native, tokenizer, modelId, context, model.capabilities, o.trustedHosts),
      }
    },
  })
  return { runtime, registry, check }
}
