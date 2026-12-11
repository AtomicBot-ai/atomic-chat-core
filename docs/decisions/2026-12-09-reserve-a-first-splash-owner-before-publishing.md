---
date: 2026-12-09
title: "Reserve a first Splash owner before publishing it"
---

# 2026-12-09 — Reserve a first Splash owner before publishing it

A managed owner's ordinary path authorization uses its registered `model.yml`.
A first installation needs verification before the legacy registry can discover
it. Publishing an early marker could let a legacy engine load unverified files.
Treating owned files as an external import would give them external ownership.

Core reserves an exact owner and a generation under the owner registry. The
reservation authorizes candidate preparation inside that generation and blocks
overlapping core registry mutations. It shares the durable maintenance journal
with source replacement. Confirmation ties the prepared candidate to the exact
marker the owner will publish. The owner can supply a permit it already saved
so it can recover a lost confirmation response.

The desktop can publish the marker once a commit decision has been recorded.
Core checks the marker digest and candidate files before installing the binding.
Recovery can complete a committed publication or release a rolled-back
reservation while retaining source bytes. A new reservation accepts leftover
generation directories only when the journal records their rollback for the
same owner.

- **Owner** — atomic-chat-core
- **Contract** — [Splash additive control contract](../contracts.md#splash-additive-control-contract)
