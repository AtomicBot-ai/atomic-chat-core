---
date: 2026-12-02
title: "Share overlapping llama.cpp device probes"
---

# 2026-12-02 — Share overlapping llama.cpp device probes

## Context

The control API and load planning can ask for devices concurrently. Each request started its own `llama-server --list-devices` process even when another request was probing the same executable. Repeated starts add contention during driver initialization.

## Decision

Share each in-flight probe by executable path within its runtime. Remove it when it settles and return independent device objects to every caller. Clear the deadline timer once the probe exits or times out.

## Consequences

Overlapping callers wait for a single child and receive its result or failure. A later request reads fresh free memory and can retry a failed probe. Each distinct executable retains its own probe and existing ten-second deadline.

Team owns this decision. See [the runtime](../../src/runtime/llamacpp/runtime.ts) and [the tests](../../src/runtime/llamacpp/runtime.test.ts).
