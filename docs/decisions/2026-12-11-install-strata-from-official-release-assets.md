---
date: 2026-12-11
title: "Install Strata from official release assets"
---

# Install Strata from official release assets

The first Qwen4 configuration would require a repacked Strata release hosted by Atomic. Use adapter
contract 3 in the versioned feed on macOS instead. Core downloads the exact Control and Metal
components from official Strata releases with pinned sizes and hashes. The local assembly recipe adds
the same process ownership overlay, pinned dependencies, and Qwen4 expert profile. It signs the local
Python executable with the library validation entitlement needed for the pinned native validator.

The install transaction probes the assembled build before activation and records a hash of the
local inventory for offline verification. Existing hosted records follow the same checks as before.
The direct build carries the legacy DeepSeek worker and Control 0.1.59 alongside Qwen4. The legacy
manifest and its mirrored assets still serve installed versions of Core.

Owner: team
