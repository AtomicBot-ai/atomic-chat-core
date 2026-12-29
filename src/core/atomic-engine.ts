import { mayaLaunchOptions, parseMayaSettings } from '../settings/index.js'
import { stat } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { freemem } from 'node:os'
import { contextLengthExceededError } from '../server/public/index.js'
import { AtomicCoreError } from '../contracts/index.js'
import { sha256File, type Downloader } from '../downloads/index.js'
import { prepareAtomicAuto } from './atomic-auto.js'
import type { DataLayout } from '../config/index.js'
import {
  atomicDevice,
  QWEN_DRAFT_FILES,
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
  downloader?: Pick<Downloader, 'download' | 'cancel'>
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
  // The discovery feed sanitized dots and HF imports kept Nano's parent
  // directory. Resolve only the qualified aliases, retaining the registry id
  // and the ordered weight verification in describe().
  if (/^AtomicChat\/Muse-Glimmer-1_5-30B-(?:IQ4_XS|GSQ-RCO-7460M-IQ2_XXS_XS)$/.test(entry.id)) {
    const canonical = entry.id.replace('1_5', '1.5')
    const muse = v.quants.find((q) => q.runtime === 'muse-glimmer' && q.model_id === canonical)
    if (muse) return muse
  }
  const nano = /^AtomicChat\/(NemoChonk-Nano-95B-A7B-Preview-(?:IQ2_M|Q4_K_M|MXFP4_MOE))\/\1$/.exec(entry.id)
  if (nano) {
    const canonical = 'AtomicChat/' + nano[1]
    const match = v.quants.find((q) => q.runtime === 'nemochonk' && q.model_id === canonical)
    if (match) return match
  }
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
  if (quant.runtime === 'nemochonk' || quant.runtime === 'muse-glimmer') {
    // Nano negotiates at READY. Muse allocates the requested window at launch.
    // Reserve the Agent default for the 48 GB unified and 24 GB GPU tiers.
    // Drivers can report slightly less than the nominal capacity in GiB.
    const ctx = quant.context_length
    const smallMuse =
      quant.runtime === 'muse-glimmer' && !(device.memoryBytes >= (device.unified ? 48e9 : 24e9))
    return {
      recommendedCtx: smallMuse ? Math.min(4096, ctx) : ctx,
      maxCtx: ctx,
      trainedCtx: ctx,
      basis: device.unified ? ('unified' as const) : ('gpu' as const),
    }
  }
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

// The downloader verifies companion files.
async function matchesFile(path: string, pin: AtomicFilePin, recordedSha256?: string) {
  if (recordedSha256 && recordedSha256.toLowerCase() !== pin.sha256) return false
  const info = await stat(path).catch(() => undefined)
  return info?.isFile() && info.size === pin.size
}

export function wireAtomicEngine(o: Options) {
  const registry = new ModelRegistry(o.layout, 'atomic-engine')
  // Multiple revisions can have identical file sizes. Hash once per unchanged file on load,
  // never during Hub discovery. Keep whole layouts together even when revisions share a shard.
  const verified = new Map<string, { identity: string; digest: string }>()
  async function matchFiles(sets: AtomicFilePin[][], paths: string[], verifyOnLoad?: AbortSignal) {
    sets = sets.filter((set) => set.length === paths.length)
    if (!sets.length) return
    // A rapid same-size rewrite can share both timestamps on Windows. Do not
    // retain digests for files in the current filesystem tick (up to 2s on FAT).
    const stableBefore = BigInt(Date.now() - 2000)
    const identities: (string | undefined)[] = []
    for (const [i, path] of paths.entries()) {
      const info = await stat(path, { bigint: true }).catch(() => undefined)
      if (!info?.isFile()) return
      sets = sets.filter((set) => set[i]!.size === Number(info.size))
      if (!sets.length) return
      identities.push(
        info.mtimeMs < stableBefore && info.ctimeMs < stableBefore
          ? [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(':')
          : undefined
      )
    }
    if (!verifyOnLoad) return sets[0]
    for (const [i, path] of paths.entries()) {
      verifyOnLoad.throwIfAborted()
      const identity = identities[i]
      const cached = verified.get(path)
      const digest =
        identity && cached?.identity === identity
          ? cached.digest
          : await sha256File(path, verifyOnLoad, 4 * 1024 * 1024)
      sets = sets.filter((set) => set[i]!.sha256 === digest)
      if (!sets.length) return
      if (identity) verified.set(path, { identity, digest })
    }
    return sets[0]
  }

  async function describe(
    v: AtomicVariant,
    entry: ModelEntry,
    device: StrataHostFacts['devices'][number],
    mtp: boolean,
    signal?: AbortSignal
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
        if (!(await matchesFile(path, pin))) return
        inputs.engram.push(path)
      }
      // A shared Engram can replace the trailing shard(s) omitted by some quantizers.
      if (inputs.engram.length && shards.length === q.weights.length + inputs.engram.length)
        shards.splice(q.weights.length)
      const projector = q.projectors?.[0],
        draft = q.dspark?.[0]
      if (projector) {
        const path = mmprojPath ?? join(dir, projector.name)
        if (await matchesFile(path, projector, entry.yml.mmproj_sha256)) inputs.mmproj = path
      }
      if (draft) {
        const path = join(dir, draft.name)
        if (await matchesFile(path, draft)) inputs.dspark = path
      }
    }
    const recorded = entry.yml.model_sha256?.toLowerCase()
    const layouts = weightSets(q).filter((set) => !recorded || set[0]?.sha256 === recorded)
    // Auto presets depend on the exact weights, including for imported files.
    const verify = q.alternativeWeights || q.runtime === 'nemochonk' || q.runtime === 'muse-glimmer'
    const weights = await matchFiles(layouts, shards, verify ? signal : undefined)
    if (!weights) return
    return {
      ...(q.runtime ? { runtime: q.runtime } : {}),
      ...(maya ? { inputs } : {}),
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
      for (const key of ['dspark', 'vision', 'download_dflash2'])
        if (settings[key] !== undefined && typeof settings[key] !== 'boolean')
          throw new AtomicCoreError('INVALID_ARGUMENT', 'Expected a boolean for ' + key + '.')
      const requested = parseMayaSettings(opts.overrides ?? {}, true)
      if (!settings.dspark && (requested.dspark_conf !== undefined || requested.dspark_vram !== undefined))
        throw new AtomicCoreError('INVALID_ARGUMENT', 'DSpark tuning requires DSpark to be enabled.')
      const entry = await registry.get(modelId)
      const model = await describe(v, entry, device, settings.mtp !== false, signal)
      signal.throwIfAborted()
      if (!model) return incompatible('The GGUF files do not match a supported Atomic Engine quantization.')
      const nano = model.runtime === 'nemochonk'
      const muse = model.runtime === 'muse-glimmer'
      const configured = Number(settings.context_length ?? 0)
      // Legacy Nano builds accept only exact windows up to 32K.
      const negotiate =
        nano &&
        configured === 0 &&
        (build.atomicRelease?.adapter_version === 5 || model.contextLength > 32768)
      const context =
        configured === 0 ? (negotiate ? model.contextLength : model.contextPlan.recommendedCtx) : configured
      const timeout = Number(opts.timeoutSecs ?? settings.timeout ?? 300)
      if (
        !Number.isSafeInteger(context) ||
        context < (nano || muse ? 2 : 1) ||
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
        if (nano || muse) {
          const auto = await prepareAtomicAuto({
            layout: o.layout,
            device,
            entry,
            modelPath: model.path,
            variant: v,
            quant: quantFor(v, entry)!,
            buildDir: build.dir,
            signal,
            ...(opts.proxy ? { proxy: opts.proxy } : {}),
            ...(settings.download_dflash2 !== false && o.downloader ? { downloader: o.downloader } : {}),
            matches: async (path, pin) => !!(await matchFiles([[pin]], [path], signal)),
            warn: (message) => o.log?.('warn', message),
          })
          if (muse) {
            // The worker otherwise lets inherited paths override its verified selectors.
            launchEnv = { ...o.env }
            for (const key of Object.keys(launchEnv))
              if (/^STRATA_MUSE_(TREE_WEIGHTS|DRAFT_IDS|REPEAT_NET)$/i.test(key)) delete launchEnv[key]
          }
          args = muse
            ? [
                '--serve',
                '--auto',
                '--model',
                auto.path,
                '--max-context',
                String(context),
                '--eos-ids',
                '200008,200001',
                '--muse-assets',
                auto.assets!,
              ]
            : [
                '--serve',
                '--model',
                auto.path,
                '--auto',
                negotiate ? '--context-cap' : '--max-context',
                String(context),
              ]
          if (auto.disableDraft) args.push('--no-draft')
        } else {
          const drafting = settings.mtp !== false && model.capabilities.mtp
          const draftArgs = drafting ? v.mtp_args : (v.mtp_off_args ?? [])
          args = ['--serve', ...v.args, ...draftArgs].map((arg) =>
            arg === '{weights}' ? model.path : arg === '{context}' ? String(context) : arg
          )
          const draft = v.dflash2
          if (drafting && draft && draftArgs.includes('--spec-auto')) {
            // Older installers can have the same build without its optional draft.
            const dir = join(build.dir, 'dflash2')
            const pins = QWEN_DRAFT_FILES.map((name) => draft[name])
            const paths = QWEN_DRAFT_FILES.map((name) => join(dir, name))
            const valid = await matchFiles([pins], paths, signal).catch(() => undefined)
            signal.throwIfAborted()
            if (valid) args.push('--qwen4-dflash2', dir)
            else o.log?.('warn', 'DFlash2 missing or invalid. Auto 3 will use native decoding or MTP.')
          }
        }
      }
      const native = (o.native ?? ((...args) => new AtomicProcess(...args)))(
        exe,
        args,
        negotiate ? { cap: context } : context,
        o.platform,
        launchEnv,
        device.ordinal,
        ...(worker ? ([worker] as const) : ([] as const))
      )
      const tokenizer = await QwenTokenizer.load(model.path, !!maya, nano, muse)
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
          get contextLength() {
            return negotiate ? native.contextLength : context
          },
          mapError: contextLengthExceededError,
        },
        expose: () =>
          exposeAtomicEngine(
            native,
            tokenizer,
            modelId,
            negotiate ? native.contextLength : context,
            model.capabilities,
            o.trustedHosts,
            worker
          ),
      }
    },
  })
  return { runtime, registry, check }
}
