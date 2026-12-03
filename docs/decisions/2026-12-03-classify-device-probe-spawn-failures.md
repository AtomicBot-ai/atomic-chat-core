---
date: 2026-12-03
title: "Classify synchronous and asynchronous device probe spawn failures alike"
---

# 2026-12-03 — Classify synchronous and asynchronous device probe spawn failures alike

## Context

Some runtimes report a refused spawn by throwing synchronously. Others emit an error on the child process. The llama.cpp device probe used its specific spawn-failure response only for the second path.

## Decision

Both paths use the existing device probe spawn-failure error and diagnostic. Keep the synchronous wrapper as the cause so the underlying OS code remains available for telemetry and the detailed error remains available to the caller.

## Consequences

The client gets the same answer when a device probe cannot start on either runtime. Sentry can distinguish that from an engine exit or timeout without including executable paths.

Team owns this decision. See the [earlier device probe event](https://atomic-chat.sentry.io/issues/7830565138/).
