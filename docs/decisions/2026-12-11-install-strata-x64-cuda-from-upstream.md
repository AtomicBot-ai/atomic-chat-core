---
date: 2026-12-11
title: "Install Strata Windows and Linux CUDA 13 from upstream"
---

# Install Strata Windows and Linux CUDA 13 from upstream

Extend the direct Strata installer on Windows and Linux x64/CUDA 13. It uses the official Control and
compute archives and the pinned validator wheel for each operating system. Linux Control omits
Python's unused terminal capability database, which contains case collisions and relative links.
Core selects the corresponding packaged Python for preparation, launch, and process recovery.
Each build has a new release ID, and the feed retains the immutable macOS and legacy records.

The active CUDA 13 build retains Qwen3.8, Qwen3.6, and DeepSeek. DeepSeek uses Control 0.1.59 on
Windows and Control 0.1.59.1 on Linux, with the same worker as the previous build on each platform.
Older cores can still read their installed build.

Owner: team
