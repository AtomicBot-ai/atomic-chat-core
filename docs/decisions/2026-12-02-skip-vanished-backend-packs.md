---
date: 2026-12-02
title: "Skip vanished packs during backend selection"
---

# 2026-12-02 — Skip vanished packs during backend selection

## Context

Backend selection scans the installed packs, checks hardware compatibility, then resolves the executable of its best candidate. The selected executable can disappear between the scan and resolution. A failed resolution previously ended selection even when another compatible pack was still available.

## Decision

Discard a candidate whose executable no longer resolves and apply the provider's ranking to the remaining compatible packs. Keep the existing priority for packs without known failures on this host.

## Consequences

A vanished preferred executable can fall through to an installed alternative. An empty set still produces the existing missing-backend result. Rechecking paths happens only for selected candidates.

Team owns this decision. See [the selector](../../src/backend/install/runtime-backend.ts) and [the regression test](../../src/backend/install/runtime-backend.test.ts).
