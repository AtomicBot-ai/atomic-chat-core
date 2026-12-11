---
date: 2026-12-09
title: "Keep the Splash barrier around desktop filesystem writes"
---

# 2026-12-09 — Keep the Splash barrier around desktop filesystem writes

Older providers perform native filesystem actions outside the core model
registry. A check followed by a separate write leaves time for another
operation to reserve, open or prepare the same files.

Core grants the native host a durable writer lease under the same lock used
to inspect Splash sources. The lease records the paths, resolved aliases,
file identities and executor identity. Core checks both directions of overlap.
A writer cannot acquire files in use by Splash, and new preparation and
maintenance cannot overlap a writer already underway. Reopening the core
keeps the exclusion while the executor is alive.

The control route grants exclusion and never performs a filesystem action.
Published bindings use the owner maintenance protocol. The shared draft and
transfer directories are reserved for the native Splash downloader so generic
cleanup cannot remove a paused or interrupted job's inputs.

- **Owner** — atomic-chat-core
- **Contract** — [Splash additive control contract](../contracts.md#splash-additive-control-contract)
