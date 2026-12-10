---
date: 2026-12-09
title: "Manage Splash with pinned bundles and local bindings"
---

# 2026-12-09 — Manage Splash with pinned bundles and local bindings

- **Context.** Desktop needs to reuse GGUF and safetensors weights from several owners with the Splash
  Metal engine. A launch may outlive its initiating request, and the engine's bundled Python and
  compute worker both need the same release and verified inputs.
- **Decision.** Integrate Splash into engine builds and keep each bundle under its immutable release
  ID. Keep retired release identities in the source-scoped manifest cache. Materialize a checked file
  plan as links inside a cache keyed by variant, canonical source paths, SHA-256 values and release.
  Publish a binding with its preparation result in one journal write. Use an owner maintenance
  decision for replacement and hold file consumers until the decision converges on disk.
- **Consequences.** A model binary stays at its owner's path. A changed path, digest or release
  requires a new preparation. Metal and the selected bundle remain reserved while the owned
  process group is present. The session gateway has a distinct bearer key and limits requests to
  models and Chat Completions. A bundle install does not read or acquire model weights.
- **Owner.** Atomic Chat core.
- **Links.** OpenSpec `add-splash-runtime`, decisions D1–D5.
