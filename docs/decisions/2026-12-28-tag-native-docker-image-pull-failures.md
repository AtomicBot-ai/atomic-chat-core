---
date: 2026-12-28
title: "Tag native Docker image pull failures with finite diagnostic codes"
---

# 2026-12-28 — Tag native Docker image pull failures with finite diagnostic codes

- **Context:** `pullImage` in `src/runtime/container/pull.ts` talks to the Docker Engine API over the Unix socket on Linux. Four distinct outcomes — a daemon `error` line (registry auth, unknown manifest, a full disk on a layer), a non-200 response status, an `IncomingMessage` `error` mid-stream and an unreachable socket — all leave as `AtomicCoreError('IO_ERROR', …)` with no `Error.cause` and no `diagnostic`. `classifyFailure` has no `IO_ERROR` entry in `OPERATIONAL`, so every one of them renders as `environment download: unknown` at `component=environment, operation=download, stage=execute`, with `cause_code=IO_ERROR` as the leaf code. The Windows path (`pullImageWithCurl`) already attaches a finite `operationDetail` for exactly this reason (ADR 2026-12-02), so the native Unix-socket path is the one place a pull failure cannot be told apart.
- **Decision:** Use the bounded diagnostic observer to map the four exact native-pull messages to finite `diagnostic_code` tags, with the allowlisted `diagnostic_cause_code` capture, on existing error events only.
- **Consequences:** Future native pull failures carry `DOCKER_PULL_DAEMON_REJECTED`, `DOCKER_PULL_STREAM_FAILED` or `DOCKER_PULL_DAEMON_UNREACHABLE` (or `DOCKER_PULL_IMAGE_NOT_PRESENT`), so a daemon refusal, a broken transfer and a missing socket become distinguishable without exposing the daemon's response body, the image reference or the socket path. Classification, filters, severity, consent, throttling, event count and the caller-visible `IO_ERROR` are unchanged; this observes and does not repair the pull. Remove or replace these rules once `pullImage` attaches a finite `operationDetail` the way `pullImageWithCurl` does and the branch is classified in TypeScript.
- **Owner:** `team`
- **Links:** `src/runtime/container/pull.ts`, `src/runtime/environment/service.ts`, `src/telemetry/diagnostics.ts`, `src/telemetry/sentry-agent-diagnostics.ts`, `src/telemetry/sentry-agent-diagnostics.test.ts`, [ATOMIC-CHAT-CORE-HD](https://atomic-chat.sentry.io/issues/7921106961/), `docs/decisions/2026-12-02-distinguish-guest-image-pull-failures.md`
