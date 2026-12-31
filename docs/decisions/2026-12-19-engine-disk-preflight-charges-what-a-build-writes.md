---
date: 2026-12-19
title: "The engine disk preflight charges what a build writes"
---

# 2026-12-19 — The engine disk preflight charges what a build writes

- **Context:** `installStaged` refuses an install when the free bytes on the data folder are below a
  per-archive requirement. That requirement was `size × DISK_SPACE_FACTOR` (3) whenever the manifest
  did not supply `unpackedBytes`, and the factor exists only because extraction grows a tree — the
  CUDA build of sd.cpp unpacks to roughly three times its archive. A payload marked
  `singleExecutable` is never extracted: it is downloaded to `<staging>.download/<name>`, renamed into
  `<staging>/<name>` on the same volume, and chmodded, so its peak footprint is exactly its own size.
  Atomic Engine publishes its Windows CUDA build as one native executable
  (`src/engine-builds/atomic-engine.ts` sets `singleExecutable` for any name that is not `.zip` or
  `.tar.gz`), and such an install was therefore refused while only a third of the demanded room was
  genuinely missing.
- **Decision:** the preflight charges each archive's real peak use — `size` for a
  `singleExecutable` payload, `size + unpackedBytes` when the manifest declares the expanded size, and
  `size × DISK_SPACE_FACTOR` only for a payload that is actually extracted. The code, message,
  threshold and reporting behaviour of `BACKEND_INSUFFICIENT_DISK_SPACE` stay unchanged.
- **Consequences:** a single-executable engine build installs whenever the room for its own file is
  there, which is what the install then needs. Extracted archives keep the conservative 3× estimate.
  How a refusal is classified in telemetry (`unknown` today, level `error`, HTTP 500) is untouched
  and still needs a telemetry-owner decision. A manifest that marks an extracted archive
  `singleExecutable` would understate its footprint; `atomic-engine.ts` derives the flag from the
  asset name, and the install path branches on the same flag, so the two cannot disagree.
- **Owner:** team
- **Links:** `src/engine-builds/install.ts`, `src/engine-builds/atomic-engine.ts`,
  `src/engine-builds/single-executable-disk-preflight.test.ts`
