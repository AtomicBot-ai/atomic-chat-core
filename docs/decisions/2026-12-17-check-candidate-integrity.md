---
date: 2026-12-17
title: "Check the merged tree and release candidate before shipping"
---

# Check the merged tree and release candidate before shipping

- **Context**
  An older branch can restore retired request adapters or stale release metadata
  during conflict resolution. A changed-lines check misses files restored wholesale.
- **Decision**
  Run `scripts/check_candidate.py` against Git objects. On pull requests use the base
  revision's checker on the merge result. Keep the job read-only. Check distinctive
  implementation fragments and review references in documentation. Model repository
  IDs and local import paths remain valid.
  Check the package and binary versions together. The release workflow reuses
  CI and runs the policy from main. Explicit maintenance releases keep the
  fixed minimum of 0.26.6 but can trail the current minor. Push only the
  selected tag and its branch in one atomic operation.
- **Consequences**
  Review findings before merging. Preserve attribution and license notices when
  resolving a finding. The patterns detect known regressions and cannot establish
  provenance. A new approved layout or release scheme may need a policy change
  in advance. Run `python3 -I scripts/test_check_candidate.py` to test the rules.
  To check staged changes, pass `"$(git write-tree)"` instead of HEAD.
- **Owner**
  Team.
- **Links**
  [Original report](https://github.com/AtomicBot-ai/Atomic-Chat/issues/523),
  [candidate checker](../../scripts/check_candidate.py).
