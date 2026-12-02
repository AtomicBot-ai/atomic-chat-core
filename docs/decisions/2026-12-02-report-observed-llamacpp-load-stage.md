---
date: 2026-12-02
title: "Report the observed llama.cpp load stage"
---

# 2026-12-02 — Report the observed llama.cpp load stage

- **Context.** The exit classifier stamped every early process exit as `ready`. The load attempt already tracks whether the process printed output, loaded weights or became ready.
- **Decision.** Carry the load attempt's stage into the diagnostic that supplies the `failure_stage` tag. Admit `load` and `runtime` alongside the existing `spawn` and `ready` values. Leave stage inference to the load attempt, which observes process progress.
- **Consequences.** Future events can be filtered by stage within existing Sentry issues. The error body, fingerprints and fallback rules stay stable. An exit without process output still gives only an approximate stage and needs more evidence to identify its cause.
- **Owner.** team
- **Links.** [CORE-6X](https://atomic-chat.sentry.io/issues/7830105591/), `src/runtime/llamacpp/load-failure.ts`
