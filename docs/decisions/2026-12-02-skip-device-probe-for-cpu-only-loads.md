---
date: 2026-12-02
title: "Skip GPU enumeration when llama.cpp is configured for CPU only"
---

# 2026-12-02 — Skip GPU enumeration when llama.cpp is configured for CPU only

- **Context.** Model load could wait up to ten seconds for `llama-server --list-devices` even with `device: none`. That value requires no device validation, and the context planner uses system RAM for it.
- **Decision.** Omit the device probe from the load plan when the explicit CPU-only setting is selected. Keep the CPU-only argument and size the context using the same system RAM facts.
- **Consequences.** CPU-only loads start without waiting for GPU enumeration. Loads that can use a GPU still use the installed executable's device list and live memory measurements.
- **Owner.** team
- **Links.** [CORE-BJ](https://atomic-chat.sentry.io/issues/7846293974/), `src/runtime/llamacpp/load-plan.ts`
