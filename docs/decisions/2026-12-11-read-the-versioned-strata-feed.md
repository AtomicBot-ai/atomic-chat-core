---
date: 2026-12-11
title: "Read a versioned Strata build manifest"
---

# Read a versioned Strata build manifest

Core 0.24.0 through 0.24.5 reject the entire manifest when one release requires a newer adapter. The published legacy URL remains compatible with those clients.

Core that understands adapter contract 2 reads `backends/strata-manifest.v2.json`. A 404 from that default URL falls back to the legacy feed so the core can ship before the versioned feed is published. Other failures use the last valid cached manifest. Explicit overrides keep their configured source. Both default feeds use the existing disk cache and the same release immutability check.

Owner: team
