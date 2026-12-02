---
date: 2026-12-02
title: "Recover regenerated Python caches in installed Strata bundles"
---

# Recover regenerated Python caches in installed Strata bundles

The Windows Strata r6 bundle ships CPython bytecode alongside its Python sources. An existing installation contained both rewritten and newly generated cache files. The next model load failed the bundle inventory check before starting the engine.

Installation still verifies every archive entry against the pinned inventory. When checking an installed bundle, the core accepts an absent CPython cache under `control/python` if its corresponding regular `.py` file is inventoried and verified. It removes rewritten and newly generated caches in that same category before Python runs. CPython can then import the verified source. A valid inventoried cache stays in place. Sourceless bytecode, symlinks, and other bundle payloads retain their existing integrity checks.

Cleanup follows verification of the full tree. An interrupted cleanup can resume on the next check because an absent source-backed cache is already a valid state. Recovery works offline with the installed engine and models.

Owner: team
