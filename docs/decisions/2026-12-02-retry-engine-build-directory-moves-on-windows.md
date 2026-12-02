---
date: 2026-12-02
title: "Retry engine build directory moves on Windows"
---

# 2026-12-02 — Retry engine build directory moves on Windows

## Context

Core reported `EPERM` while moving a staged engine build into the final directory. On Windows a temporary file handle can block this rename even after download, unpacking and verification have succeeded. A failed rollback rename can also leave the previous build in the retired directory.

## Decision

Apply the existing Windows file operation retry policy to each rename in the staged swap, including restoration of the previous directory. Retry only the rename so verification, activation and the rest of the install each run once.

## Consequences

An individual rename can wait up to ten seconds between attempts on Windows. The installer still reports a lasting failure or an unrelated filesystem error with its original cause. If the OS also blocks restoration after the retry window, the earlier build remains on disk in the retired directory.

Team owns this decision. See [CORE-7P](https://atomic-chat.sentry.io/issues/7830565138/) and [the installer](../../src/engine-builds/install.ts).
