---
date: 2026-12-02
title: "Distinguish LiteRT-LM host startup failures"
---

# 2026-12-02 — Distinguish LiteRT-LM host startup failures

## Context

LiteRT-LM already distinguishes a library that failed to load from other host exits before readiness. Both paths use the same public error code, and Sentry omits the message and stderr.

## Decision

Set a finite `operation_detail` in the same function that classifies the host's exit. Follow the Foundry Local precedent and keep the existing public error, severity and report fingerprint.

## Consequences

New events can be filtered by the startup failure the runtime observed. The tags carry no stderr, file paths or other host output.

Team owns this decision. See [CORE-4V](https://atomic-chat.sentry.io/issues/7807098165/) and the [original diagnostic PR](https://github.com/AtomicBot-ai/atomic-chat-core/pull/136).
