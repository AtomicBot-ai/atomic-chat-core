---
date: 2026-12-27
title: "Preserve the spawn error cause when the engine child never starts"
---

# 2026-12-27 — Preserve the spawn error cause when the engine child never starts

- **Context:** `spawnAndAwaitReady` in `src/runtime/shared/process.ts` observed an early settlement of
  `exited` and asked `proc.spawnFailure()` for the child's `error` event. When that error existed it
  threw `new AtomicCoreError('IO_ERROR', 'An input/output error occurred.', failure.message)` with no
  options object. The OS error (`ENOENT`, `EACCES`, `ENOTDIR`, `EPERM`, …) therefore survived only as
  text inside the scrubbed `details` field, and the `Error.cause` chain held nothing. At the telemetry
  boundary `errorChain()` saw only `IO_ERROR`, which is in neither the `EXPECTED` nor the `OPERATIONAL`
  table of `src/telemetry/diagnostics.ts`, so `classifyFailure` reported `failure_category=unknown`,
  `failure_reason=unknown` and `cause_code=IO_ERROR`, and the agent observer emitted no
  `diagnostic_cause_code`. `src/telemetry/envelope.ts` rendered the exception value as
  `${component} ${operation}: ${reason}`, which is the `IO_ERROR: runtime load: unknown` event
  ATOMIC-CHAT-CORE-H6 (atomic-chat-core@0.26.9, darwin/arm64, `failure_stage=spawn`). The
  synchronous-refusal branch of `spawnManaged` already passes `{ cause: error }` (ADR
  2026-11-25-spawn-refusals-are-reported-as-core-errors), and `runLiteRtHostJson` received the same
  correction (ADR 2026-12-02-preserve-host-spawn-cause-on-litert-lm-probe-errors); this asynchronous
  route was missed.
- **Decision:** Pass `{ cause: failure }` when `spawnAndAwaitReady` builds the `IO_ERROR` for a spawn
  failure. Code, message and `details` stay byte-identical.
- **Consequences:** `ErrorBody`, `toJSON()`, severity, throttling and retry matching are unchanged, so
  the caller sees the same `IO_ERROR` with the same details text. The preserved child error puts a
  recognized OS code into the cause chain: `classifyFailure` can name an operational reason, `cause_code`
  reflects the real code, and the agent observer can emit `diagnostic_cause_code` on the next event.
  This does not repair a missing or non-executable engine binary on macOS — the next report names that
  condition instead of hiding it. Validation here is Linux-only; macOS evidence still comes from
  production events.
- **Owner:** team
- **Links:** ATOMIC-CHAT-CORE-H6, `src/runtime/shared/process.ts`,
  `src/runtime/shared/process-spawn-cause.test.ts`
