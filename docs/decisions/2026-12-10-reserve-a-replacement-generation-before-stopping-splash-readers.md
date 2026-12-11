---
date: 2026-12-10
title: "Reserve a replacement generation before stopping Splash readers"
---

# 2026-12-10 — Reserve a replacement generation before stopping Splash readers

A replacement needs a permanent path for verification before the legacy
registry changes. The owner reserves a new sibling generation against the
old model record's digest. Splash protects the reservation against writes
while letting readers use the published generation until confirmation.

The staged operation binds the exact registry bytes and prepared variant.
It rejects additional dependent variants so a single candidate cannot
discard their bindings. Confirmation checks the dependency list and starts
the read barrier. After the owner publishes the committed record, core
verifies the record and activates the candidate binding under its existing ID.
Rollback leaves the previous bindings and source files in place.

- **Owner** — atomic-chat-core
- **Contract** — [Splash additive control contract](../contracts.md#splash-additive-control-contract)
