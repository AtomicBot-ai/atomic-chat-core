---
date: 2026-12-10
title: "Wait for MLX model readiness before exposing a session"
---

# Wait for MLX model readiness before exposing a session

mlx-vlm v0.8.4 starts the HTTP server while the model passed to `--model` loads in the background. Chat requests during preload receive HTTP 503 with code `model_loading`.

After the child logs server startup, core polls the loopback `/health` endpoint within the load timeout. A healthy response with `model_ready: true` allows the session to serve requests. A healthy response without that field supports older builds, including v0.7.12, whose startup waits for preload to finish. Both cancellation and process-exit handling use the existing load lifecycle.

The macOS live tests send a chat request immediately after `load()` returns, including one request with a JSON schema. [MLX candidate test run](https://github.com/AtomicBot-ai/atomic-chat-core/actions/runs/48546677989)
