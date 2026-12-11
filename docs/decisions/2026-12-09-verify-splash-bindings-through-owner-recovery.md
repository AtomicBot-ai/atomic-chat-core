---
date: 2026-12-09
title: "Verify Splash bindings through owner recovery"
---

# 2026-12-09 — Verify Splash bindings through owner recovery

- **Context.** A prepared Splash variant can reference assets in several libraries. An interrupted
  replacement can leave both generations on disk, and the same draft can serve several variants.
  The compiled owner also needs a reliable client disconnect signal when relaying a live answer.
- **Decision.** Rebind a relocated source only when the previous preparation fingerprint and all
  selected file pins match. Derive a separate draft key from its names, roles and pins. Account for
  retained source files and additional writes on their respective volumes. Keep the owner
  maintenance barrier through verified rollback or an idempotent replacement and cache cleanup.
  Track the actual loopback socket for Splash chat cancellation through the managed gateway.
- **Consequences.** A location change requires local preparation and keeps the draft identity.
  A rejected replacement can roll back after its candidate disappears. Once consumed, a replacement
  candidate no longer independently reserves its cache. A closed chat socket aborts the upstream
  request even when the compiled HTTP layer omits the response close event.
- **Owner.** Atomic Chat core.
- **Links.** OpenSpec `add-splash-runtime`, decisions D2–D5.
