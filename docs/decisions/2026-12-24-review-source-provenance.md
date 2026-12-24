---
date: 2026-12-24
title: "Check source provenance and preserve engine contracts"
---

# Check source provenance and preserve engine contracts

- **Context**
  The follow-up to [issue 523](https://github.com/AtomicBot-ai/Atomic-Chat/issues/523#issuecomment-8023689472)
  identified areas outside the first adapter review. A publisher name can appear
  in an accurate citation or model identifier. Blocking it misses code without that name.
- **Decision**
  Separate implementation from source comparison. Use the existing interfaces, product
  behavior and fixture tests as the specification for replacement code.
  - Derive engine options from the model files, host and placement policy. Use
    a shared sampler for image and video requests. Log only selected options and
    omit prompt arguments, even if a prompt resembles an option.
  - Decode each output stream separately. Emit complete terminal records on line
    boundaries or erase events. Prioritize failure diagnostics over recent context
    so a long backtrace does not hide a recovery signal.
  - Verify the public OpenAPI title under one time budget. Reserve time for normal
    hostname resolution after a bounded attempt through the tunnel edge. Keep TLS
    and Host tied to the tunnel, reject redirects and cap the response at 256 KiB.
  - Decode model capabilities defensively. Keep the existing 64-byte tool ID
    contract across Rust and TypeScript. Walk schema containers iteratively and
    leave data in defaults, examples and extensions alone.
- **Consequences**
  This supersedes the documentation filter in the [candidate policy](2026-12-17-check-candidate-integrity.md).
  The checker looks for AGPL notices in source and known retired fragments. With a base
  revision it also flags new AGPL package declarations for review. Each fingerprint
  covers 128 lowercased bytes without whitespace, starting at an anchor. A matching anchor
  alone is allowed. Moving files or changing spacing keeps the check effective. Other edits
  can defeat it, so reviewers still need to check origin and distribution terms.
  Retain notices during review. This decision covers current source changes only.
- **Owner**
  Team.
- **Links**
  [Candidate checks](../../scripts/check_candidate.py),
  [Engine arguments](../../src/diffusion/args.ts), [output handling](../../src/diffusion/progress.ts),
  [public probe](../../src/remote-access/probe.ts), [Responses adapter](../../src/server/shims/chat-to-responses.ts).
