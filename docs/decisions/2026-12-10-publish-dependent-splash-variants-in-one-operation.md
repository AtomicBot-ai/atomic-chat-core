---
date: 2026-12-10
title: "Publish dependent Splash variants in one operation"
---

# 2026-12-10 — Publish dependent Splash variants in one operation

A registered generation may have several Splash bindings. Core derives a
replacement descriptor for each matching installed variant from the
primary candidate and the original binding. It compares old target and
vision pins and keeps the variant's own draft, adapter and exact owner
identity. Bindings of the two llama.cpp providers can share one registry.
An external source owner or a different target layout prevents this
automatic mapping.

The stage names every candidate. Confirmation rechecks the affected
bindings and preparations against the current files. Core records the
whole new binding set together after the owner publishes the committed
registry record. A rollback leaves the original set and registry in place.

Supersedes the single-candidate limit in
[Reserve a replacement generation before stopping Splash readers](2026-12-10-reserve-a-replacement-generation-before-stopping-splash-readers.md).

- **Owner** — atomic-chat-core
- **Contract** — [Splash additive control contract](../contracts.md#splash-additive-control-contract)
