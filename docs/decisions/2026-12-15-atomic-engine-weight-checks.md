---
date: 2026-12-15
title: "Skip repeat weight hashing on Atomic Engine loads"
---

# 2026-12-15 — Skip repeat weight hashing on Atomic Engine loads

The desktop downloader verifies model data. Atomic Engine repeated the full SHA-256 read on the first load in each Core process. That added about 15 minutes on a seven-shard DeepSeek installation before Maya could start.

Use the same catalog selection, regular file and size checks for discovery and load. Compare recorded model and projector digests to the manifest when present. Keep the existing tokenizer, pack and native layout checks. Model downloads and engine archive verification are unchanged. A manual installation must be verified by its supplier or operator. A same-size replacement after installation can escape detection.

After cancellation the native worker may exit after its shutdown timeout. A new Atomic Engine load for the same model retries the existing stop confirmation before reporting GPU_BUSY. Only confirmed exit releases occupancy. Strata retains its separate reconciliation rules.

Owner is the Atomic Chat team.

Updates the weight check in [Maya integration](2026-12-14-maya-ds4.md). See the [load policy](../../src/core/atomic-engine.ts) and [tuning guide](../atomic-maya.md).
