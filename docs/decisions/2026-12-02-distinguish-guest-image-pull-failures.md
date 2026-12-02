---
date: 2026-12-02
title: "Distinguish guest Docker image pull failures"
---

# 2026-12-02 — Distinguish guest Docker image pull failures

## Context

When a Docker image pull failed inside the Windows WSL distribution, Sentry showed the same generic I/O error for distinct failures in the guest.

## Decision

Attach a finite operation detail where the pull observes a daemon error, a curl exit, a missing exit code or a missing image after the pull. Keep setup for the GPU-check image and download for the engine image.

## Consequences

New events can be filtered by the observed outcome. The diagnostic carries no registry response, image reference or command output. Public errors, progress, cancellation and verification retain their existing behavior.

Team owns this decision. See [CORE-CA](https://atomic-chat.sentry.io/issues/7848519287/) and the [original diagnostic PR](https://github.com/AtomicBot-ai/atomic-chat-core/pull/112).
