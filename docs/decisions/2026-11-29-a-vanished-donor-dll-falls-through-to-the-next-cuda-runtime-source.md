---
date: 2026-11-29
title: "Let a vanished donor DLL fall through to the next CUDA runtime source"
---

# 2026-11-29 — Let a vanished donor DLL fall through to the next CUDA runtime source

- **Context:** Delivering a Windows CUDA runtime lists a donor directory (another installed pack, the legacy `llamacpp/lib` folder, or a host CUDA toolkit) and then copies every expected DLL. On Windows an antivirus quarantine or a concurrent backend update can remove a file between that listing and the copy. The raw `ENOENT` escaped the donor loop and aborted the whole install before the release companion, NVIDIA redistributables or the pinned companion were tried; the backend layer reported it as an unknown failure, so the user saw only a generic install error.
- **Decision:** Treat a per-file `ENOENT`/`ENOTDIR` during a donor copy as "this donor cannot supply the set" and return `false` so the caller continues with the next source. Every other filesystem error (`EACCES`, `ENOSPC`, …) still propagates, and a source is only accepted after the whole set is copied.
- **Consequences:** A quarantined or concurrently replaced donor DLL no longer fails an install that another source could satisfy. Partial files from the abandoned donor are overwritten by the next source, which copies the complete set; if no source succeeds the install still fails with `ENGINE_BINARY_BROKEN` and the list of tried sources. Copy failures on real write problems remain visible rather than being retried as a different source.
- **Owner:** `team`.
- **Links:** `src/backend/install/cuda-runtime-source.ts`, `src/backend/install/cuda-runtime-source-donor-vanished.test.ts`, ADR `2026-11-04-keep-cuda-runtime-repair-cancellable-and-coherent.md`.
