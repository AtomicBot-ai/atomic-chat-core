---
date: 2026-12-08
title: "Distinguish rejected llama.cpp arguments from unclassified exits"
---

# Distinguish rejected llama.cpp arguments from unclassified exits

Sentry strips process output. A rejected argument and an unclassified exit could have the same error code, exit status and failure stage. The stdout fallback also discarded a recognised argument error because it shared the generic process error code.

Prefer an explanation from stderr, then stdout, then the exit status. Preserve the existing public error code and attach a finite operation detail for argument rejection or an unclassified exit. Only local error details retain the original stream. This identifies the branch on future events. The original Linux Vulkan exit lacks enough evidence to identify its cause.

Team owns this decision. See [Core PR #86](https://github.com/AtomicBot-ai/atomic-chat-core/pull/86).
