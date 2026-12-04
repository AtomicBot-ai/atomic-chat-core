---
date: 2026-12-04
title: "Add Atomic Engine as a local GGUF provider"
---

# Add Atomic Engine as a local GGUF provider

Atomic Engine serves the shared Qwen4 GGUF registry under the separate provider ID `atomic-engine`. Core selects a qualified release for the observed Metal or CUDA device. Adapter 2 installs one native executable or a platform archive containing the executable and its native libraries. Core verifies the selected GGUF shards and reads the Qwen4 tokenizer from their metadata. Its authenticated loopback listener implements OpenAI models and chat completions. A GPU claim owns one child process, started with `--serve`. Core waits for `READY`, sends token IDs with `GEN`, decodes `T` frames through `DONE`, cancels with `STOP` and shuts the process down with `QUIT`. The app uses the same session API as before.

A compatible rebuild is offered through the backend manifest. Each immutable release declares its minimum core version, stdio adapter version, platform targets and exact model shard digests. Existing installations retain the release record for offline use. The initial text adapter supports Qwen4 reasoning, XML tool calls and optional native MTP on qualified builds.

Auto context uses the largest window that fits the device memory estimate, with a 16,384-token floor and a per-quant ceiling in the release manifest. An older build with a smaller ceiling keeps its limit. The estimate counts resident weights, the Qwen4 KV cache (including any active MTP draft), prompt workspace and a compute reserve. A positive user setting selects an explicit window. The same plan is available through model capabilities before a load.

Owner: team.
