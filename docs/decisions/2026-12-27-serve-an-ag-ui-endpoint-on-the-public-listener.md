---
date: 2026-12-27
title: "Serve an AG-UI endpoint on the public listener"
---

# 2026-12-27 — Serve an AG-UI endpoint on the public listener

- **Context:** AG-UI clients (ag-ui.com) could not use the local API: it spoke only OpenAI and Anthropic shapes.
- **Decision:** `POST {prefix}/agui` translates a `RunAgentInput` into one streamed chat completion, asked of the
  same listener over loopback, and translates the chunks into AG-UI events. The model is `forwardedProps.model`,
  else a running local model; the model list is never consulted, so a paid cloud model is not chosen for the caller.
- **Consequences:** routing, providers, policy, compaction and telemetry stay in one place, at the cost of one extra
  loopback request per run. It serves the model, not an agent with tools of its own: the caller's tool calls go back
  to the caller. Only text content; no interrupts, state deltas, binary transport or resumable runs.
- **Owner:** `team`.
- **Links:** `src/server/public/agui.ts`, `src/server/shims/agui.ts`, https://docs.ag-ui.com
