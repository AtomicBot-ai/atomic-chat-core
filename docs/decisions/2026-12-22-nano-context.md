---
date: 2026-12-22
title: "Use the Nano worker's active context length"
---

# 2026-12-22 — Use the Nano worker's active context length

- **Context** — A 1M window needs 20 GiB of target cache alone. Only the worker sees the current CUDA memory budget, expert placement and draft requirements.
- **Decision** — Supersede the fixed 32K limit in [Nano Auto](2026-12-21-nano-cuda-auto.md). Show the declared model window before load. Allow any window that fits the worker’s signed position indices including batch padding. Require the context cap flag above 32K. In Auto, validate the worker's READY length before exposing the session. Use it throughout request routing and validation.
- **Consequences** — A reload can select a different window. Explicit lengths remain strict. Earlier builds retain their original manifest limits. Publishing a compatible build and qualifying its weights remain separate steps.
- **Owner** — team
- **Links** — [Contract](../contracts.md), [launcher](../../src/core/atomic-engine.ts), [worker](../../src/runtime/atomic-engine/process.ts)
