---
date: 2026-12-02
title: "Preserve the spawn error cause on LiteRT-LM host probe failures"
---

# 2026-12-02 — Preserve the spawn error cause on LiteRT-LM host probe failures

- **Context:** `runLiteRtHostJson` in `src/runtime/litert-lm/host-process.ts` starts the `litert-host` child process and, when `spawn` itself fails, rejected from its `child.on('error')` branch with `new AtomicCoreError(failure.code, '<what>: the LiteRT-LM host could not be started.', String(error))` and no options object. The OS error that caused the failure (`ENOENT`, `EACCES`, `EPERM`, …) was flattened into the scrubbed `details` string, so the `Error.cause` chain was severed. `errorChain(error)` at the `ControlServer` HTTP catch boundary therefore saw only the wrapper code (`ENGINE_INSTALL_FAILED` / `LITERT_LM_HOST_ERROR`), which is in neither the `EXPECTED` nor the `OPERATIONAL` table of `src/telemetry/diagnostics.ts`. The result was a report with `failure_category=unknown`, `failure_reason=unknown`, `cause_code=ENGINE_INSTALL_FAILED` and no `diagnostic_cause_code` — the `ENGINE_INSTALL_FAILED: http request: unknown` event that ATOMIC-CHAT-CORE-F8 shows for a LiteRT-LM build install on Apple Silicon.
- **Decision:** Pass `{ cause: error }` when the `child.on('error')` branch of `runLiteRtHostJson` constructs its `AtomicCoreError`; the code, message and `details` stay byte-identical.
- **Consequences:** `ErrorBody` and `toJSON()` are unchanged on the wire, so the caller still sees the same 500 and the same message. The preserved spawn `Error` puts a recognized OS code (`ENOENT` → `not_found`, `EACCES`/`EPERM` → `disk_permission`) into the cause chain, so `classifyFailure` yields an operational reason and the agent observer emits `diagnostic_cause_code`; the event is still reported, now with the fact that says why the host could not start. Nothing here repairs a missing or non-executable host binary on macOS — the next report names that condition instead of hiding it.
- **Owner:** team.
- **Links:** `src/runtime/litert-lm/host-process.ts`, `src/runtime/litert-lm/host-process-spawn-cause.test.ts`, `docs/decisions/2026-11-06-preserve-cause-on-staged-engine-install-errors.md`, `docs/decisions/2026-11-06-preserve-cause-on-llamacpp-engine-install-errors.md`.
