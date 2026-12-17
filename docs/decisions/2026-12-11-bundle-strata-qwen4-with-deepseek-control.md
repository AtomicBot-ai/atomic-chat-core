---
date: 2026-12-11
title: "Bundle Strata Qwen4 with its own compute and retain DeepSeek Control"
---

# Bundle Strata Qwen4 with its own compute and retain DeepSeek Control

Strata Control 0.1.77 can launch Qwen4 and Qwen3.8, and explicitly refuses DeepSeek V4.1. Atomic activates one Strata build per host. A build that replaced the old Control for all families would break both fresh and existing DeepSeek installations.

The macOS bundle uses manifest adapter contract 2. It includes the Qwen4 worker alongside the Qwen3.8 and DeepSeek workers. Control 0.1.59 remains dedicated to DeepSeek. The core records that choice in its owner journal before launch so recovery can use the same Control even after the model descriptor disappears. Contract 1 builds and journals without that field remain readable.

The first Qwen4 recipe uses the text-only UD-Q4_K_XL quantization. It converts the first GGUF shard into a 40-layer trunk in derivative staging and reads the PLE table from the original second shard. The downloads and prepared files are verified separately. The optional Qwen4 catalog collection keeps older readers from rejecting the new family.

Owner: team
