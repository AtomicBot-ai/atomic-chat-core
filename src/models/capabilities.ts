/**
 * What the app asks about a model without loading it (PLAN.md §4, stage 3d).
 *
 * These are the extension's remaining "off-contract" methods — the ones that are not part of the
 * provider interface but that the app calls anyway: is this file a usable GGUF, does this model
 * have a projector, how large a context was it trained for, can it use speculative decoding. Every
 * one of them is a question about files inside the data folder, which is why they move with the
 * folder's owner rather than staying in a process that may no longer own it.
 *
 * All of them answer rather than throw. "This file is not a model" is the answer to a question the
 * user asked by pointing at a file, not a failure of the core; the caller renders it.
 */

import { stat } from 'node:fs/promises'
import { join } from 'node:path'
import type { DataLayout } from '../config/index.js'
import type { ContextPlan, LocalProviderId } from '../contracts/index.js'
import { checkDflashSupport, checkGemmaMtpSupport, listDflashDrafts } from '../speculative/index.js'
import { classifyProjector, ggufContextLength, isDecisionGguf, isEmbeddingGguf } from './gguf/index.js'
import { readGgufMetadataFromFile } from './gguf/read-file.js'
import { isDecisionCheckpointDir } from './decision-checkpoint.js'
import type { ModelYmlDocument } from './model-yml.js'
import type { ModelRegistry } from './registry.js'
import { ggufShardSetPaths, parseGgufShard } from './shards.js'

export interface GgufValidation {
  isValid: boolean
  error?: string
  metadata?: Record<string, string>
}

export interface ModelCapabilities {
  rtxSparkRecipe?: string
  modelId: string
  /** `{general.architecture}.context_length` — the ceiling for the context ladder. */
  maxCtxTrain?: number
  /** The window a load gets on this device when nobody chose one, and the largest it can hold. */
  contextPlan?: ContextPlan
  /** A projector file exists, so this model can be given images. */
  mmprojExists: boolean
  isEmbedding: boolean
  /**
   * A decision model (`isDecisionGguf`): it runs in the decision module, never as a chat or embedding
   * session, and `isEmbedding` is then `false`.
   */
  isDecision: boolean
  vision: boolean
  audio: boolean
  /** Speculative decoding this model id is known to support. */
  gemmaMtp: boolean
  dflash: boolean
  dflashDrafts: string[]
}

export interface CapabilitiesDeps {
  sparkContext?: (id: string, recipe: string) => Promise<number | undefined>
  layout: DataLayout
  registry: (provider: LocalProviderId) => ModelRegistry
  /**
   * The window a load of this GGUF gets on this device by default, and the largest it holds there
   * (the provider's context plan, e.g. llama.cpp's `planUnloadedGgufContext`); `undefined` for a
   * provider that plans none. Absent: GGUF models get no `contextPlan`.
   */
  planContext?: (
    provider: LocalProviderId,
    model: { metadata: Record<string, string>; weightsBytes: number }
  ) => Promise<ContextPlan | undefined>
  /** Test seam; production reads the file. */
  readMetadata?: (path: string) => Promise<Record<string, string>>
  exists?: (path: string) => Promise<boolean>
  /** Test seam; production stats the file. `undefined` when it cannot be read. */
  fileSize?: (path: string) => Promise<number | undefined>
  isCheckpointDir?: (path: string) => Promise<boolean>
}

/**
 * The window a model's own `model.yml` block fixes (Foundry Local, LiteRT-LM, GenieX, FastFlowLM):
 * the engine runs the model at the window it declares, so the plan is that window (`basis: 'model'`).
 */
export function modelYmlContextPlan(
  yml: Pick<ModelYmlDocument, 'foundry_local' | 'litert_lm' | 'geniex' | 'fastflowlm'>
): ContextPlan | undefined {
  const declared = [
    yml.foundry_local?.context_length,
    yml.litert_lm?.context_length,
    yml.geniex?.context_length,
    yml.fastflowlm?.context_length,
  ]
  const window = declared.find((value): value is number => typeof value === 'number' && value > 0)
  if (window === undefined) return undefined
  return { recommendedCtx: window, maxCtx: window, trainedCtx: window, basis: 'model' }
}

const DECISION_IMPORT_ERROR =
  'This is a decision model (a router or classifier) and cannot be imported as a text generation model. ' +
  'Decision models run in the decision module (settings: decision.model_path).'

const defaultExists = (path: string) =>
  stat(path).then(
    () => true,
    () => false
  )

const defaultFileSize = (path: string) =>
  stat(path).then(
    (info) => info.size,
    () => undefined
  )

export class ModelCapabilityService {
  constructor(private readonly deps: CapabilitiesDeps) {}

  /**
   * Whether a file can be imported as a text-generation model.
   *
   * The one rejection that matters is a CLIP architecture: those files are projectors, they parse
   * as perfectly good GGUF, and importing one as a model produces a session that answers every
   * prompt with nothing. The app has always named this case specifically, so the core does too.
   */
  async validateGguf(filePath: string): Promise<GgufValidation> {
    if (await this.isCheckpointDir(filePath)) return { isValid: false, error: DECISION_IMPORT_ERROR }
    let metadata: Record<string, string>
    try {
      metadata = await this.readMetadata(filePath)
    } catch (e) {
      return { isValid: false, error: (e as Error).message }
    }
    const architecture = metadata['general.architecture']
    // Checked first: a decision GGUF parses as a perfectly good model (a stamped Arbiter is even a
    // `qwen35`), but it answers probabilities, not text, and runs only in the decision module.
    if (isDecisionGguf(metadata)) return { isValid: false, error: DECISION_IMPORT_ERROR, metadata }
    if (architecture === 'clip') {
      return {
        isValid: false,
        error:
          'This model has CLIP architecture and cannot be imported as a text generation model. ' +
          'CLIP models are designed for vision tasks and require different handling.',
        metadata,
      }
    }
    return { isValid: true, metadata }
  }

  /**
   * Everything the app wants to know about an installed model.
   *
   * Answered from `model.yml` and the GGUF header together: the yml says where the files are and
   * may name a projector explicitly, and the header says what the model is. A model whose files
   * cannot be read still gets an answer — every capability false — because the caller is deciding
   * what to show in a list, not whether to load it.
   */
  async capabilities(provider: LocalProviderId, modelId: string): Promise<ModelCapabilities> {
    const base: ModelCapabilities = {
      modelId,
      mmprojExists: false,
      isEmbedding: false,
      isDecision: false,
      vision: false,
      audio: false,
      gemmaMtp: checkGemmaMtpSupport(modelId),
      dflash: checkDflashSupport(modelId),
      dflashDrafts: listDflashDrafts(modelId).map((draft) => draft.quant),
    }

    const registry = this.deps.registry(provider)
    const yml = await registry.read(modelId).catch(() => undefined)
    if (!yml) return base

    if (provider === 'llamacpp-upstream' && yml.rtx_spark_recipe) {
      const ctx = await this.deps.sparkContext?.(modelId, yml.rtx_spark_recipe)
      if (ctx) {
        base.rtxSparkRecipe = yml.rtx_spark_recipe
        base.contextPlan = { recommendedCtx: ctx, maxCtx: ctx, trainedCtx: ctx, basis: 'model' }
      }
    }
    const declaredPlan = modelYmlContextPlan(yml)
    if (declaredPlan) base.contextPlan = declaredPlan
    const paths = registry.resolvePaths(yml)
    const projectorPath = await this.projectorPath(provider, modelId, paths.mmprojPath)
    base.mmprojExists = projectorPath !== undefined

    // What a model can be given comes from the *projector's* header, not the model's:
    // `classifyProjector` answers "vision" for metadata with no clip keys at all, because a file
    // that is a projector and says nothing else is a vision projector. Asked about a text model it
    // would therefore claim every one of them takes images.
    if (projectorPath) {
      const projectorMeta = await this.readMetadata(projectorPath).catch(() => undefined)
      if (projectorMeta) {
        const projector = classifyProjector(projectorMeta)
        base.vision = projector.vision
        base.audio = projector.audio
      }
    }

    if (await this.isCheckpointDir(paths.modelPath)) return { ...base, isDecision: true }
    const metadata = await this.readMetadata(paths.modelPath).catch(() => undefined)
    if (!metadata) return base

    const maxCtxTrain = ggufContextLength(metadata)
    const isEmbedding = isEmbeddingGguf(metadata)
    const isDecision = isDecisionGguf(metadata)
    const contextPlan =
      base.contextPlan ??
      (isEmbedding || isDecision
        ? undefined
        : await this.ggufContextPlan(provider, paths.modelPath, metadata))
    return {
      ...base,
      ...(maxCtxTrain !== undefined ? { maxCtxTrain } : {}),
      ...(contextPlan !== undefined ? { contextPlan } : {}),
      isEmbedding,
      isDecision,
    }
  }

  /** The provider's plan for a GGUF chat model: its weights are every shard of it. */
  private async ggufContextPlan(
    provider: LocalProviderId,
    modelPath: string,
    metadata: Record<string, string>
  ): Promise<ContextPlan | undefined> {
    if (!this.deps.planContext) return undefined
    const fileSize = this.deps.fileSize ?? defaultFileSize
    const files = parseGgufShard(modelPath) ? ggufShardSetPaths(modelPath) : [modelPath]
    let weightsBytes = 0
    for (const file of files) weightsBytes += (await fileSize(file).catch(() => undefined)) ?? 0
    return this.deps.planContext(provider, { metadata, weightsBytes }).catch(() => undefined)
  }

  /**
   * A projector for this model.
   *
   * `model.yml` may name one; when it does not, the conventional `mmproj.gguf` beside the model is
   * still a projector — the app has always looked for both, and a model imported before the yml
   * carried the field would otherwise lose its vision.
   */
  async mmprojExists(provider: LocalProviderId, modelId: string, declared?: string): Promise<boolean> {
    return (await this.projectorPath(provider, modelId, declared)) !== undefined
  }

  /** Where this model's projector is, if it has one. */
  private async projectorPath(
    provider: LocalProviderId,
    modelId: string,
    declared?: string
  ): Promise<string | undefined> {
    const exists = this.deps.exists ?? defaultExists
    // An absolute path already: `resolvePaths` resolved it against the data folder.
    if (declared && (await exists(declared))) return declared
    const conventional = join(this.deps.layout.provider(provider).modelsDir, modelId, 'mmproj.gguf')
    return (await exists(conventional)) ? conventional : undefined
  }

  private isCheckpointDir(path: string): Promise<boolean> {
    return (this.deps.isCheckpointDir ?? isDecisionCheckpointDir)(path).catch(() => false)
  }

  private async readMetadata(path: string): Promise<Record<string, string>> {
    if (this.deps.readMetadata) return this.deps.readMetadata(path)
    return (await readGgufMetadataFromFile(path)).metadata
  }
}
