---
date: 2026-12-30
title: "Report a cancelled download as a cancellation, not a server failure"
---

# 2026-12-30 — Report a cancelled download as a cancellation, not a server failure

- **Context:** `Downloader` stopped a task with `new Error(DOWNLOAD_CANCELLED)` — a plain `Error`
  with no `code` and no `diagnostic`. The observing boundaries decide what a failure is from that
  code: `isCancellation` (`src/telemetry/policy.ts`) recognises only `MODEL_LOAD_CANCELLED`,
  `CANCELLED`, `AUTH_CANCELLED`, `ABORT_ERR` or `name === 'AbortError'`. A caller's stop therefore
  reached `classifyFailure` as `category: 'unknown'`, `reason: 'unknown'`; at the `ControlServer`
  boundary `toCoreError` labelled it `INTERNAL_ERROR`, `statusForCode` answered 500, and
  `internalErrorReport` reported it at `error` as `http request: unknown`
  (event ATOMIC-CHAT-CORE-JH on `atomic-chat-core@0.26.10`). The user's own stop was counted and
  paged as a core defect.
- **Decision:** Every cancellation the downloader raises — `run`, `preflightSize`, `request`,
  `requestWithRetry`, `downloadOne` and `defaultSleep` — goes through one helper that returns
  `new AtomicCoreError('CANCELLED', DOWNLOAD_CANCELLED)`. The message, and therefore the sentinel
  every caller compares (`error.message === DOWNLOAD_CANCELLED` in `src/engine-builds/install.ts`,
  `src/engines/llamacpp.ts`, `src/backend/install/service.ts`,
  `src/backend/install/cuda-runtime-source.ts`), stays byte-identical. Only a `code` is added, on the
  existing public `CANCELLED` code that `statusForCode` already answers with 409.
- **Consequences:** A cancelled download now classifies as `expected`/`cancelled`, so no error report
  is produced and the caller gets `409 CANCELLED` with the historical message instead of
  `500 INTERNAL_ERROR`. No filter, consent rule, throttle, dependency or public message changes, and
  the feature's own checks keep working because they read the message. Genuine downloader refusals
  (unsafe partial or marker, partial changed during the request, a network wait timeout) are
  untouched and stay reportable; they must not be folded into this helper.
- **Owner:** core team.
- **Links:** src/downloads/downloader.ts, src/telemetry/policy.ts, src/telemetry/diagnostics.ts,
  src/telemetry/reports.ts, src/downloads/downloader-cancelled.test.ts,
  https://atomic-chat.sentry.io/issues/7924799278/
