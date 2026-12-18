---
date: 2026-12-18
title: "Tell the three DECISION_UNAVAILABLE origins apart in existing events"
---

# 2026-12-18 — Tell the three DECISION_UNAVAILABLE origins apart in existing events

- **Context:** `POST /decision/load` answers 503 with `DECISION_UNAVAILABLE`, and
  `ControlServer.handle` reports that route error through
  `internalErrorReport({ source: 'control_route' })`. `classifyFailure` has no `EXPECTED` entry for
  the code, so the event goes out at `error` level with `failure_category`/`failure_reason`
  `unknown` and the message scrubbed to `http request: unknown` (issue ATOMIC-CHAT-CORE-BA, cores
  `0.21.2` and `0.23.4`, win32). Three different origins raise that one code with that one answer:
  a start stopped by `DecisionService.unload()`/`shutdown()` or by the reconcile of a launch-key
  setting change (`src/decision/process.ts`, `src/decision/service.ts`), the shutdown guard
  (`The core is shutting down.`), and the route running without a wired decision module
  (`src/server/control/routes/decision.ts`). The code cannot be mapped to `expected`: the same code
  announces a real engine death (`DecisionService.onExit`), which must stay reportable.
- **Decision:** Record which origin fired without changing classification, severity, consent,
  throttling, grouping or event frequency. The bounded observer
  (`src/telemetry/sentry-agent-diagnostics.ts`) gains three exact-message → finite-code rules —
  `DECISION_START_STOPPED`, `DECISION_SHUTDOWN_REFUSAL`, `DECISION_MODULE_ABSENT` — and the
  existing opt-in cause-code allowlist stays as it is. Only the finite `diagnostic_code` tag is
  added to events that already exist.
- **Consequences:** The next release's events of this issue name the refusal that produced them, so
  the decision-module owner can decide between a dedicated cancellation code (mapped to `expected`,
  as `AUDIO_UNAVAILABLE` already is), filtering the 503 through its own ADR, or fixing whichever
  origin the tag names. The rules are exact-message matches on production strings, so an unmapped
  decision failure — including the real engine death — keeps its current event and its current
  `unknown` reason. Nothing here fixes or suppresses the refusal, and the observer sends no
  messages, paths or payloads.
- **Owner:** core telemetry, with the decision-module owner.
- **Links:** ATOMIC-CHAT-CORE-BA; `src/telemetry/diagnostics.ts`;
  `src/telemetry/sentry-agent-diagnostics.test.ts`; `src/decision/process.ts`;
  `src/decision/service.ts`; `src/server/control/routes/decision.ts`;
  `docs/decisions/2026-11-12-audio-shutdown-refusal-is-not-a-crash.md`.
