---
date: 2026-12-02
title: "Keep the previous llama.cpp pack until its replacement is in place"
---

# 2026-12-02 — Keep the previous llama.cpp pack until its replacement is in place

## Context

After staging and validating a replacement, the installer deleted the current pack before moving the new directory. A held handle or another rename error could then leave the user without a backend.

## Decision

Use the runtime's exclusive turn for the filesystem swap and recheck whether the pack is in use. Move the current pack out of discovery before moving the replacement into place. If the second move fails, restore the previous pack and return the original failure. A later install can finish recovery when the restore was blocked or interrupted. Explicit uninstall discards the saved copy first.

## Consequences

A failed replacement can keep the previously installed binary available without redownloading it. The moved directory uses the existing disk space. If the operating system still holds the directory, recovery can require a later retry after the handle closes.

Team owns this decision. See [the installer](../../src/backend/install/service.ts) and [the recovery tests](../../src/backend/install/service-replace-recovery.test.ts).
