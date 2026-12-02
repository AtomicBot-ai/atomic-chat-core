---
date: 2026-12-02
title: "Report partial download size mismatches as disk I/O"
---

# 2026-12-02 — Report partial download size mismatches as disk I/O

## Context

When resuming a transfer, the downloader stops if the length on disk differs from the number of bytes accepted by the writer. This safety check produced an unclassified error report, although the file is in an unusable state for resumption.

## Decision

Attach the operational `disk_io` diagnostic to the existing size-mismatch error. Keep its public message and continue to stop before requesting another byte range.

## Consequences

Future size mismatches are distinguishable from generic transfer errors in Sentry. The diagnostic identifies the failed consistency check. It cannot determine why the length on disk changed.

Team owns this decision. See [CORE-E2](https://atomic-chat.sentry.io/issues/7870084498/).
