import { atomicBuildKey } from './atomic-engine.js'
import { splashBuildKey } from './splash-manifest.js'
import { strataBuildKey } from './strata-manifest.js'
/**
 * Which of two builds of one engine is newer (design D4). An "update" is only ever a strictly newer
 * build, so a conf manifest rolled back to an older tag is never offered and never installed over a
 * newer one.
 *
 *   - sd.cpp: the build number `<n>` of `master-<n>-<sha>[-a<sha>]` (what `buildOf` in
 *     `diffusion/compat.ts` reads); at an equal number the Atomic rebuild (`-a<sha>`) is newer. Two
 *     rebuilds of one tag are equal: their shas carry no order.
 *   - MLX: `published_at` of the GitHub release. The tags are commit hashes.
 *   - Foundry Local: `published_at` of the `microsoft/foundry-local` release, like MLX.
 *   - LiteRT-LM: `published_at` of the PyPI release (change `add-litert-lm-runtime`, task 4.4).
 *   - GenieX: `published_at` of the SDK release on Qualcomm's mirror (change `add-geniex-runtime`, task 4.4).
 *   - audio.cpp: the semver `X.Y.Z` of `vX.Y.Z[-a<rev>]`; at an equal version the Atomic fork's build
 *     (`-a<rev>`) is newer than the bare upstream tag, and two fork builds of one version are equal,
 *     as for sd.cpp.
 *
 * A build whose order cannot be read (a dev stub, an installer without `mlx-server.json`) is older
 * than every build whose order can, so any verified build replaces it.
 */

import type { EngineBuildId } from '../contracts/index.js'
import { fastFlowLmBuildKey } from './fastflowlm-manifest.js'
import { isDateTime } from './manifest.js'

export interface OrderedBuild {
  tag: string
  /** MLX, Foundry Local, LiteRT-LM and GenieX. */
  published_at?: string | null
}

/** `[build number, 1 for an Atomic rebuild]`, or `null` for a tag without a build number. */
export function sdcppBuildKey(tag: string): [number, number] | null {
  const match = /^master-(\d+)-[0-9a-z]+(-a[0-9a-f]+)?$/.exec(tag)
  if (!match) return null
  return [Number(match[1]), match[2] ? 1 : 0]
}

/** `[major, minor, patch, 1 for an Atomic build]`, or `null` for a tag that is not an audio.cpp release. */
export function audiocppBuildKey(tag: string): [number, number, number, number] | null {
  const match = /^v(\d+)\.(\d+)\.(\d+)(-a[0-9a-f]+)?$/.exec(tag)
  if (!match) return null
  return [Number(match[1]), Number(match[2]), Number(match[3]), match[4] ? 1 : 0]
}

/** MLX, Foundry Local and LiteRT-LM: the release date. */
function publishedKey(build: OrderedBuild): [number] | null {
  return isDateTime(build.published_at) ? [Date.parse(build.published_at)] : null
}

function compareKeys(a: readonly number[] | null, b: readonly number[] | null): number {
  if (a === null || b === null) return (a === null ? 0 : 1) - (b === null ? 0 : 1)
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const diff = (a[i] ?? 0) - (b[i] ?? 0)
    if (diff !== 0) return diff
  }
  return 0
}

/** Each engine's order key; `null` for a build whose order cannot be read. */
const ORDER_KEYS: Record<EngineBuildId, (build: OrderedBuild) => readonly number[] | null> = {
  'sd-cpp': (build) => sdcppBuildKey(build.tag),
  'mlx': publishedKey,
  'foundry-local': publishedKey,
  'litert-lm': publishedKey,
  'atomic-engine': (build) => atomicBuildKey(build.tag),
  'strata': (build) => strataBuildKey(build.tag),
  'splash': (build) => splashBuildKey(build.tag),
  'fastflowlm': (build) => fastFlowLmBuildKey(build.tag),
  'geniex': publishedKey,
  'audio-cpp': (build) => audiocppBuildKey(build.tag),
}

/** Negative when `a` is older, positive when newer, zero when neither is. */
export function compareBuilds(engine: EngineBuildId, a: OrderedBuild, b: OrderedBuild): number {
  const key = ORDER_KEYS[engine]
  return compareKeys(key(a), key(b))
}

export function isNewerBuild(engine: EngineBuildId, candidate: OrderedBuild, than: OrderedBuild): boolean {
  return compareBuilds(engine, candidate, than) > 0
}
