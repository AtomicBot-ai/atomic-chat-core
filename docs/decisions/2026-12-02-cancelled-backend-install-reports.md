---
date: 2026-12-02
title: "Keep cancelled backend installs out of failure reports"
---

# 2026-12-02 — Keep cancelled backend installs out of failure reports

## Context

The downloader omits its failure report when a task is aborted. Backend installation caught the same cancellation and reported its plain error as an unknown failure, before the engine API translated it to `CANCELLED`.

## Decision

At the backend install boundary, omit the failure observer call for the downloader's existing cancellation error. Clean up the staging directory and rethrow the original error so callers still receive the same cancellation outcome.

## Consequences

User-initiated download cancellations no longer produce unknown backend install errors in Sentry. Other installation failures still reach the observer with their original cause.

Team owns this decision. See [CORE-D2](https://atomic-chat.sentry.io/issues/7854632701/).
