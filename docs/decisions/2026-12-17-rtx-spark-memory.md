---
date: 2026-12-17
title: "Identify RTX Spark independently of Windows-visible RAM"
---

# 2026-12-17 — Identify RTX Spark independently of Windows-visible RAM

- **Context** A 64 GiB RTX Spark N1X reports 32.2 GiB to Windows and 30.5 GiB to the GPU driver. A 40 GiB system memory cutoff excluded it.
- **Decision** Read installed memory in MiB from Win32_PhysicalMemory alongside the Windows ARM64 probe. Keep total_memory as the OS budget. When the CPU or GPU identifies RTX Spark, select the recipe using installed capacity. If unavailable, use visible RAM and the named GPU’s 28 or 78 GiB recipe thresholds, with the 48 GiB recipe as the minimum.
- **Consequences** Spark onboarding and launch agree even with a GPU reservation. Ordinary model budgets still use OS-visible RAM. The previous Windows ARM64 NVIDIA rule remains available for unnamed adapters in older snapshots.
- **Owner** team
- **Links** [Implementation](../../src/runtime/llamacpp/rtx-spark.ts) and [original recipe decision](2026-12-16-rtx-spark.md).
