---
date: 2026-12-21
title: "Select Nano Auto through the CUDA 13 manifest"
---

# 2026-12-21 — Select Nano Auto through the CUDA 13 manifest

- **Context** — Nano uses a Tekken vocabulary and a text template with its own reasoning markers. Passing the default Qwen flags to its native worker fails at startup. Older Core versions reject unknown runtime values within a supported adapter.
- **Decision** — Reserve `runtime: nemochonk` for CUDA 13 variants in adapter version 4. Check every weight pin, require Auto support in the installed executable and start the worker with the manifest window or a smaller explicit window. The engine selects its batch, expert placement and decode strategy. Render the template using explicit control IDs. Keep the existing authenticated loopback API.
- **Consequences** — Earlier clients skip the release. Preserve earlier releases in the manifest. Each quant needs a qualified context limit of at most 32,768 tokens. The worker can reject a window if free memory is insufficient. Support text chat and reasoning only. Check any adjacent DFlash2 file against the optional size and SHA-256 pin before Auto considers it. Disable drafting if the file lacks a matching pin. Publishing a build and adding model entries remain separate release steps.
- **Owner** — team
- **Links** — [Manifest](../../src/engine-builds/atomic-engine.ts), [launcher](../../src/core/atomic-engine.ts), [Nano prompt](../../src/runtime/atomic-engine/nano-prompt.ts)
