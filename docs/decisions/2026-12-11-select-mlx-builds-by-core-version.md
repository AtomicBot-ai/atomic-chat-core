---
date: 2026-12-11
title: Select MLX builds by core version
---

# Select MLX builds by core version

MLX v0.8.4 preloads its model in the background. Core versions that use the server startup log as a readiness signal can send a request before the model is ready.

Core reads the approved releases from `backends/mlx-releases.json` and chooses the most recent `published_at` whose `min_core_version` it satisfies. Conf retains the single-build manifest for released clients. Offline resolution uses the complete catalog in a separate cache. Staging and local overrides still accept a single release and have their own caches.

An installed build with a positive floor records its tag and floor together under `release` in `install.json`. Earlier readers require a top-level tag and skip this build on downgrade. Catalog-aware readers check the floor at each startup. The baseline uses the original record format so it remains available on older cores.

Owner: core team.
