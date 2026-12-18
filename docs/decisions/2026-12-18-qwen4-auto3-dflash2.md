---
date: 2026-12-18
title: "Share a pinned DFlash2 draft within each CUDA build"
---

# 2026-12-18 — Share a pinned DFlash2 draft within each CUDA build

- **Context** Auto 3 chooses native decoding or embedded MTP without an external draft. Each Qwen4 quant can use the same draft.
- **Decision** Install the manifest-pinned RadixArk `config.json`, `model.safetensors` and Apache 2.0 `LICENSE` together beside the CUDA worker. The r8 loader treats a GGUF as an MTP block. Pass the directory only for Qwen4 Auto 3 with drafting enabled and both matching digests. Reuse the process-local GGUF digest cache to avoid reading the draft again when switching quants.
- **Consequences** Each such installation costs an extra 790,339,963 bytes and requires access to Hugging Face. A failed transfer leaves the prior build intact. Missing or corrupt drafts on disk leave Auto 3 with native decoding and MTP. Metal and Maya use their existing commands.
- **Owner** team
- **Links** [Manifest](../../src/engine-builds/atomic-engine.ts) and [launcher](../../src/core/atomic-engine.ts).
