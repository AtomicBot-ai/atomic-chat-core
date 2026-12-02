---
date: 2026-12-02
title: "Restore damaged settings from a local backup"
---

# 2026-12-02 — Restore damaged settings from a local backup

## Context

Invalid JSON in `atomic-core/settings.json` stops core startup before the control endpoint is available. CORE-D0 repeatedly hit that failure on the same desktop installation. Resetting to defaults could discard user configuration and change local server settings.

## Decision

After committing settings, refresh `settings.json.bak` with an atomic rename. Seed the backup on the first successful open of an older settings file. If the primary becomes malformed, validate the backup's version, revision, owner scope and document shape. Keep the damaged bytes in a new `settings.json.corrupt-<uuid>` file before replacing the primary. The backup and archive are local and created with the same private mode as settings.

## Consequences

A compatible backup can restore startup while preserving the original bytes for manual repair. The backup can lag after a failed refresh or a crash between the two renames. A primary commit remains successful if the secondary write fails. An installation with an already damaged file and no compatible backup still needs a repaired file or a trusted copy.

Team owns this decision. See [CORE-D0](https://atomic-chat.sentry.io/issues/7854618234/) and [the store](../../src/settings/store.ts).
