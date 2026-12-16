---
date: 2026-12-11
title: "Disable the upstream host prompt cache for qwen4exp"
---

# Disable the upstream host prompt cache for qwen4exp

A 48 GiB Windows host approached its commit limit in a long tool session. The reporter verified that disabling llama.cpp’s host prompt cache stopped the cache growth. Whether all remaining private memory plateaus is unknown.

Pass a zero cache budget for generation with upstream llama.cpp on qwen4exp when the build supports it. Determine the architecture from the GGUF metadata. Explicit extra arguments still take precedence. Repeated prompts can take longer.

[Issue #474](https://github.com/AtomicBot-ai/Atomic-Chat/issues/474)
