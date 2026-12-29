---
date: 2026-12-29
title: "Gate Nano function calls on the installed quant"
---

# 2026-12-29 — Gate Nano function calls on the installed quant

- **Context** — The Nano GGUF supplies a text template and Tekken control tokens. The worker accepts token IDs. The client needs OpenAI call IDs for matching tool results.
- **Decision** — Enable function tools only for adapter 5 Nano entries that advertise them. Encode the v15 tool definitions, calls and results in Core. Accept calls only from control tokens outside reasoning, buffer the group until normal completion and map the returned IDs back to call order on the next turn.
- **Consequences** — Streaming clients receive actionable calls only after the group completes. Text quoting a marker cannot initiate a call. Clients remain responsible for schema validation, authorization and execution. Earlier text profiles remain usable.
- **Owner** — team
- **Links** — [Runtime](../../src/runtime/atomic-engine/nano-prompt.ts), [reply parser](../../src/runtime/atomic-engine/nano-reply.ts), [v15 reference](https://github.com/mistralai/mistral-common/blob/9db9a26128ca9956cede7d59a5d5d37ae4fea330/tests/data/expected/chat-v15-reversed-results/expected.json).
