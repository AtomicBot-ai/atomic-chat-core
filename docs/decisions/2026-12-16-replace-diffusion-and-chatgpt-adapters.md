---
date: 2026-12-16
title: "Replace diffusion and ChatGPT request adapters"
---

# 2026-12-16 — Replace diffusion and ChatGPT request adapters

- **Context**
  Unsloth AI raised [Atomic-Chat#523](https://github.com/AtomicBot-ai/Atomic-Chat/issues/523).
  The previous diffusion argument module described a port from Unsloth Studio through
  the former Atomic Chat Rust plugin. The core also implemented the app's ChatGPT adapter,
  including the instruction text and tool schema transformation identified in the report.
- **Decision**
  Build sd-server arguments from a placement table and named launch options. Both generation
  endpoints share a sampler derived from the Atomic Chat request and catalog types. Each
  endpoint selects its own inputs and decode settings. Use a new chat instruction prefix
  and an iterative walk of schema positions in both the app and core.
- **Consequences**
  CPU recovery clears both spellings of backend assignments and keeps adjacent switches.
  An unsupported option alone cannot trigger an unsupported operation retry. The ChatGPT
  request fixtures change with the prefix. The existing [diffusion test tables](2026-09-17-pin-the-diffusion-port-with-hand-ported-tables-and-a-live-test.md)
  continue to specify engine compatibility.
- **Owner**
  Team.
- **Links**
  `src/contracts/diffusion.ts`, `src/diffusion/args.ts`, `test/fixtures/sdcpp/`,
  `src/server/shims/chat-to-responses.ts`, `test/fixtures/app/{chat-to-responses-shim,chatgpt-route}`.
