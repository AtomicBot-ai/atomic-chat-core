---
date: 2026-12-15
title: "Refresh additional Atomic Engine weights from the existing manifest"
---

# Refresh additional Atomic Engine weights from the existing manifest

The installed release includes the original weight hashes. Changing that record
would invalidate the cache and prevent users from installing the same tag again.

An optional top-level `extra_quants` array groups new model IDs by exact `tag`
and `targets`. Each group carries the same `quants` records as a release variant.
Core validates the combined list for every target, including worker support,
file pins and ID uniqueness. Published release records remain immutable.

Model checks and launches read the last accepted manifest from the existing
cache. They extend only the active variant in memory when the cached release
matches the installed record. Loading still checks shard hashes. Refreshing
the catalog can add or withdraw these IDs without replacing a binary. A missing
cache leaves the original selection usable offline. Core 0.26.0 ignores the
additional field.

Owner: team.

See [Atomic Engine](2026-12-04-add-atomic-engine.md) and [Maya](2026-12-14-maya-ds4.md).
