---
date: 2026-12-02
title: "Read the device probe after its output drains"
---

# 2026-12-02 — Read the device probe after its output drains

## Context

The device probe used a 10 ms delay after the child exited. Output delivered after the delay could make a valid list look like a missing header.

## Decision

Wait for the exit and for both output streams to finish before parsing. Apply the existing probe deadline to both waits and close the output streams when the deadline expires.

## Consequences

Valid delayed output can reach the parser, while an output stream left open cannot delay the probe indefinitely. A complete stream that lacks the header still fails under the existing contract. The exact cause on the reported Windows ARM hosts requires their native output.

Team owns this decision. See [CORE-C2](https://atomic-chat.sentry.io/issues/7847750603/).
