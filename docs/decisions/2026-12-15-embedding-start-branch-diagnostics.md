---
date: 2026-12-15
title: "Tag every non-exit embedding start branch with a finite diagnostic code"
---

# 2026-12-15 — Tag every non-exit embedding start branch with a finite diagnostic code

- **Context:** Issue `ATOMIC-CHAT-CORE-AQ` reports `MODEL_LOAD_FAILED: embedding restart: unknown` on
  Windows x64 CUDA hosts across core 0.21.2–0.24.7. That text is synthesized by
  `src/telemetry/envelope.ts` (`${component} ${operation}: ${reason}`), and `classifyFailure` maps no
  `MODEL_LOAD_FAILED` code, so every embedding start failure renders as `unknown`. The stack ends in
  `src/decision/engine-fallback.ts` (`spawnOnFirstGoodEngine`), which rethrows the start error without
  its own cause, and `src/embedding/process.ts` attaches no `{ cause }` to its
  `MODEL_LOAD_FAILED` errors, so no allowlisted cause code can reach the event either. Every event has
  `operation=restart`, which only `scheduleRestart` produces, so the engine had been ready and died;
  the native reason lives in the error `details`, which the envelope never transmits.
- **Decision:** Extend the bounded observer with eight exact-message rules for the static branches of
  the embedding start path (`EMBEDDING_NO_FREE_PORT`, `EMBEDDING_SPAWN_FAILED`,
  `EMBEDDING_REFUSED_VECTORS`, `EMBEDDING_NOT_SERVED`, `EMBEDDING_GGUF_UNREADABLE`,
  `EMBEDDING_MODEL_MISSING`, `EMBEDDING_PROJECTOR_MISSING`, `EMBEDDING_DISABLED`) and keep cause-code
  capture enabled. No classification, filter, severity, consent, throttling or exit behavior changes:
  the observer only adds finite tags to an event that is already sent.
- **Consequences:** The next occurrence names the start branch that failed, which excludes every
  non-exit explanation when none of the codes appear. The dominant "engine exited while loading"
  branch keeps a dynamic message and its engine output is deliberately never reported, so the native
  reason still requires `core.log` from the reporting host. A coded reason on the embedding load path
  remains a separate design change with its own ADR.
- **Owner:** team
- **Links:** `src/telemetry/sentry-agent-diagnostics.ts`, `src/telemetry/diagnostics.ts`,
  `src/embedding/service.ts`, `src/embedding/process.ts`, `src/decision/engine-fallback.ts`,
  `src/telemetry/sentry-agent-diagnostics.test.ts`.
