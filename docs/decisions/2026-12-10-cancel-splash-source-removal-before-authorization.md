---
date: 2026-12-10
title: "Cancel Splash source removal before authorization"
---

# 2026-12-10 — Cancel Splash source removal before authorization

- **Context:** Desktop records a source-removal permit before asking core to
  confirm. If that request fails, it must be able to close the pending
  operation and reject any late confirmation. Removal has no generation
  reservation.
- **Decision:** Allow the maintenance cancellation route to record a rollback
  for a removal awaiting confirmation. An authorized or decided removal
  continues to use its permit and the normal decision protocol. Match removal
  dependencies by shared registry entry as well as by file identity so
  registry aliases and missing files cannot hide a dependent binding.
- **Consequences:** A failed confirmation does not block a new attempt. The
  decision still protects files and bindings until readers have stopped.
- **Owner:** team.
- **Links:** [Splash maintenance](../../src/runtime/splash/maintenance.ts),
  [Splash registry wiring](../../src/core/splash.ts).
