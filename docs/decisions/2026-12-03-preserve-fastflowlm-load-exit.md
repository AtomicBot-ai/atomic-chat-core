---
date: 2026-12-03
title: "Preserve the FastFlowLM process exit on load failures"
---

# 2026-12-03 — Preserve the FastFlowLM process exit on load failures

## Context

FastFlowLM load failures kept a tail of the process output for the caller but dropped the exit code and signal. Sentry omits the output, so the resulting report did not explain how the process ended.

## Decision

Attach the observed exit code and signal to the existing structured runtime load diagnostic. Continue using the same public error code, message and details.

## Consequences

The existing Sentry allowlist can report how the process exited without sending process output or local paths. The original host failure still requires evidence from a subsequent event or reproduction.

Team owns this decision. See [the recorded FastFlowLM failure](https://atomic-chat.sentry.io/issues/7879058017/).
