---
date: 2026-12-03
title: "Report backend staging preparation failures as disk errors"
---

# 2026-12-03 — Report backend staging preparation failures as disk errors

## Context

The backend installer prepared its temporary directory before entering the failure handler. An unavailable or unwritable data volume therefore surfaced as a raw filesystem exception.

## Decision

Prepare staging inside the guarded install. Reuse the Windows retry policy when removing leftovers, and classify failed directory creation from the underlying filesystem code. A permission failure while creating a directory has no evidence of a lock on an installed file. Preserve the underlying exception as the cause.

## Consequences

The app gets its existing disk error tags, and telemetry records preparation failures before any archive is requested. The installer does not repeat the cleanup ladder when the initial removal itself failed.

Team owns this decision. See [the recorded installation failure](https://atomic-chat.sentry.io/issues/7776743537/).
