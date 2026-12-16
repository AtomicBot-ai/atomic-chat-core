---
date: 2026-12-16
title: "Accept complete Atomic Engine weight layouts"
---

# 2026-12-16 — Accept complete Atomic Engine weight layouts

A Qwen4 quant can have a single GGUF and multiple split revisions under one ID.
Adding the ID again would make selection ambiguous. Editing the installed release
would break its immutability check.

The cached manifest may supply `extra_weight_layouts`. Each entry names a release
tag, targets, an existing Qwen4 model ID and one complete ordered list of weight
pins. A matching installation inherits the original launch policy. The cached
additions disappear upon withdrawal and never change the install record.

Hub discovery checks part counts, sizes and the recorded first digest when present.
Revisions with identical sizes can only be distinguished by hashing the files.
For a quant with alternatives, verify every part against the same set before
launch. The first load pays for a sequential read. Later loads reuse digests
while file identity, size and timestamps match. This narrows the exception to
[download-time verification](2026-12-15-atomic-engine-weight-checks.md) to
the affected IDs. Maya retains the existing policy.

Owner is the Atomic Chat team. See [additional quants](2026-12-15-atomic-engine-extra-quants.md).
