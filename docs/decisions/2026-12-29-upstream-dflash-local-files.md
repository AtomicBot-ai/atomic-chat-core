---
date: 2026-12-29
title: "Verify upstream DFlash siblings on model switches"
---

# 2026-12-29 — Verify upstream DFlash siblings on model switches

**Context** The upstream DFlash setting survives a model switch. When the next model had no saved draft, Core previously requested a download even if its registration folder contained a compatible file.

**Decision** Preserve an explicit selection. Otherwise, when DFlash is enabled and the backend supports the target's mode, search only registered names and older managed aliases. Check Q8_0 first. Validate size and SHA-256. For Qwen3.5-9B and Qwen3.6-27B, size selects the candidate pin when two Q8_0 conversions share the old filename.

**Consequences** Failed automatic candidates are skipped without changing files. A failed explicit selection surfaces an error. Verification incurs a sequential read. This extends [Muse verification](2026-12-29-muse-llamacpp-dflash2.md) to upstream Qwen drafts while keeping existing provider gates and manual custom paths.

**Owner** team

[Load plan](../../src/runtime/llamacpp/load-plan.ts) · [Draft pins](../../src/speculative/dflash-registry.ts)
