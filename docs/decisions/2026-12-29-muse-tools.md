---
date: 2026-12-29
title: "Adapt Muse function calls to OpenAI chat"
---

# 2026-12-29 — Adapt Muse function calls to OpenAI chat

**Context** The atomic-engine r16 Muse template routes assistant messages to a user, an internal recipient or a function. Treating every decoded ATEM fragment as a call would make quoted markup actionable. The previous text profile also capped the context at 4,096 tokens, below the Agent requirement of 32,768.

**Decision** Gate tools on the installed adapter 5 quant. Encode schemas and ordered results using the GGUF template. Recognize message boundaries by token ID and release a function group only after normal completion with matching recipients and declared names. Keep hidden messages private. Retain the older text profile.

**Consequences** Both JSON and SSE clients can handle calls using OpenAI IDs. Clients validate the full schema and authorize execution. Muse allocates its window at startup. Auto selects 32,768 tokens on the tested 48 GB unified and 24 GB discrete memory tiers and larger devices, and keeps 4,096 on smaller devices. These thresholds use capacity, so other workloads can still prevent a load. An explicit window within the profile limit takes precedence.

**Owner** team

[Prompt](../../src/runtime/atomic-engine/muse-prompt.ts) · [Parser](../../src/runtime/atomic-engine/muse-reply.ts) · [Context plan](../../src/core/atomic-engine.ts) · [Previous Auto decision](2026-12-29-atomic-engine-auto.md)
