---
date: 2026-12-29
title: "Select the upstream DFlash2 mode for Muse"
---

# 2026-12-29 — Select the upstream DFlash2 mode for Muse

**Context** Muse Glimmer 1.5 30B and its Uncensored edition share a selector. The previous probe accepted a substring, so an executable offering only `draft-dflash2` could appear to implement the older mode as well.

**Decision** Derive the probe token and the launch argument from the same upstream target registry. Match complete tokens. Verify the pinned name, size and digest of the selected Muse GGUF before passing its path to llama-server. Preserve the existing DFlash block size setting and the separate DSpark selection.

**Consequences** The desktop can reuse existing files without changing their bytes. Verification adds a sequential read per load and can be cancelled. Changes to selector pins require a coordinated catalog and Core update.

**Owner** team

[Registry](../../src/speculative/dflash-registry.ts) · [Load plan](../../src/runtime/llamacpp/load-plan.ts) · [Model card](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF#optional-dflash-2-drafter)
