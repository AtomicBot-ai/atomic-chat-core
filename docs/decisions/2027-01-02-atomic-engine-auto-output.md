---
date: 2027-01-02
title: "Use the remaining atomic-engine context for uncapped replies"
---

# Use the remaining atomic-engine context for uncapped replies

Qwen4 and Maya could stop after 2,048 generated tokens even when the session
had room for a longer answer. Reasoning also counts toward this limit.

When the client omits the output limit, use the space left after rendering the
prompt and expanding images in the active session. Preserve R2's eight reserved
positions. Explicit limits still apply up to the available space.

Maya keeps its 2,048-token reserve when deciding whether to grow the session.
Using the model's training limit for that decision could restart a worker and
allocate a much larger window for a short request. Long replies can now run
longer. Clients that need bounded generation can set `max_completion_tokens`.

Owner is the Atomic Chat team. See [issue #567](https://github.com/AtomicBot-ai/Atomic-Chat/issues/567).
