# Compare sd.cpp memory refusals on one Mac

The signed 1163 build refused the first FLUX generation on a macOS CPU runner. It needed 2.43 GiB for weights and estimated 1.54 GiB available. The published build passed on a different VM. [Original run](https://github.com/AtomicBot-ai/atomic-chat-core/actions/runs/46639073592)

For macOS arm64, the live job fetches both builds before testing and runs the candidate and pin sequentially in separate Vitest processes. Both use the same verified model files, parameters and seed. Each records free plus inactive Mach pages before loading and before the first image request, the inputs to sd.cpp's estimate before its reserve. The job retains both reports.

A sole RAM-capacity refusal in that generation triggers one full candidate retry after the pin. A passing pin and at most 256 MiB spread across the three attempts at each checkpoint are required to accept a passing retry or attribute a repeated refusal to the candidate. This tolerance allows modest OS fluctuations and is smaller than the roughly 0.9 GiB shortfall that prompted the check. A missing measurement, a failing pin or a larger spread makes the memory comparison inconclusive and blocks approval. Other candidate failures keep their verdict. The Markdown and JSON results retain the initial refusal even when the retry succeeds.
