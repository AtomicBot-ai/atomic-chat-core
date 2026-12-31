# Engineering Decisions (ADR)

One decision per file. Append-only: never edit or delete an existing record — if a decision is reversed,
add a new one that says which record it supersedes.

**Adding a record**

1. Copy `_TEMPLATE.md` → `docs/decisions/YYYY-MM-DD-short-slug.md` and fill it in.
2. Add one line to this index.
3. Do **not** paste the record body into `AGENTS.md`.

## Records

- **2026-12-30** — [Run DeepSeek 1214 in the shared CUDA worker](2026-12-30-deepseek-r2.md)
- **2026-12-29** — [Verify upstream DFlash siblings on model switches](2026-12-29-upstream-dflash-local-files.md)
- **2026-12-29** — [Select the upstream DFlash2 mode for Muse](2026-12-29-muse-llamacpp-dflash2.md)
- **2026-12-29** — [Adapt Muse function calls to OpenAI chat](2026-12-29-muse-tools.md)
- **2026-12-29** — [Gate Nano function calls on the installed quant](2026-12-29-nano-tools.md)

- **2026-12-29** — [Verify Muse and Nano files before atomic-engine Auto launch](2026-12-29-atomic-engine-auto.md)

- **2026-12-24** — [Check source provenance and preserve engine contracts](2026-12-24-review-source-provenance.md)

- **2026-12-22** — [Use the Nano worker’s active context length](2026-12-22-nano-context.md)

- **2026-12-21** — [Select Nano Auto through the CUDA 13 manifest](2026-12-21-nano-cuda-auto.md)

- **2026-12-17** — [Check the merged tree and release candidate before shipping](2026-12-17-check-candidate-integrity.md)

- **2026-12-16** — [Replace diffusion and ChatGPT request adapters](2026-12-16-replace-diffusion-and-chatgpt-adapters.md)

- **2026-12-16** — [Accept complete Atomic Engine weight layouts](2026-12-16-atomic-engine-weight-layouts.md)

- **2026-12-11** — [Select MLX builds by core version](2026-12-11-select-mlx-builds-by-core-version.md)

- **2026-12-10** — [Cancel Splash source removal before authorization](2026-12-10-cancel-splash-source-removal-before-authorization.md)
- **2026-12-10** — [Launch Splash with the pinned adapter directory](2026-12-10-launch-splash-with-the-pinned-adapter-directory.md)
- **2026-12-10** — [Recover external Splash bindings from the existing pins](2026-12-10-recover-external-splash-bindings-from-the-existing-pins.md)
- **2026-12-10** — [Route Splash by exact binding](2026-12-10-route-splash-by-exact-binding.md)
- **2026-12-10** — [Maintain Splash records and drafts under owner guards](2026-12-10-maintain-splash-records-and-drafts-under-owner-guards.md)
- **2026-12-10** — [Publish dependent Splash variants in one operation](2026-12-10-publish-dependent-splash-variants-in-one-operation.md)
- **2026-12-10** — [Reserve a replacement generation before stopping Splash readers](2026-12-10-reserve-a-replacement-generation-before-stopping-splash-readers.md)
- **2026-12-09** — [Keep the Splash barrier around desktop filesystem writes](2026-12-09-keep-splash-barriers-around-desktop-writes.md)
- **2026-12-09** — [Reserve a first Splash owner before publishing it](2026-12-09-reserve-a-first-splash-owner-before-publishing.md)
- **2026-12-09** — [Verify Splash bindings through owner recovery](2026-12-09-verify-splash-bindings-through-owner-recovery.md)
- **2026-12-09** — [Manage Splash with pinned bundles and local bindings](2026-12-09-manage-splash-with-pinned-bundles-and-local-bindings.md)
- **2026-12-08** — [Distinguish rejected llama.cpp arguments from unclassified exits](2026-12-08-classify-llamacpp-exit-output.md)

- **2026-12-04** — [Add Atomic Engine as a local GGUF provider](2026-12-04-add-atomic-engine.md)
- **2026-12-03** — [Classify synchronous and asynchronous device probe spawn failures alike](2026-12-03-classify-device-probe-spawn-failures.md)

- **2026-12-03** — [Report backend staging preparation failures as disk errors](2026-12-03-report-backend-staging-disk-errors.md)

- **2026-12-03** — [Preserve the FastFlowLM process exit on load failures](2026-12-03-preserve-fastflowlm-load-exit.md)

- **2026-12-02** — [Read the device probe after its output drains](2026-12-02-read-device-probe-after-output-drains.md)

- **2026-12-02** — [Distinguish guest Docker image pull failures](2026-12-02-distinguish-guest-image-pull-failures.md)

- **2026-12-02** — [Distinguish LiteRT-LM host startup failures](2026-12-02-distinguish-litert-lm-startup-failures.md)

- **2026-12-02** — [Keep cancelled backend installs out of failure reports](2026-12-02-cancelled-backend-install-reports.md)

- **2026-12-02** — [Report partial download size mismatches as disk I/O](2026-12-02-report-partial-download-size-mismatches.md)

- **2026-12-02** — [Retry engine build directory moves on Windows](2026-12-02-retry-engine-build-directory-moves-on-windows.md)

- **2026-12-02** — [Skip GPU enumeration when llama.cpp is configured for CPU only](2026-12-02-skip-device-probe-for-cpu-only-loads.md)

- **2026-12-02** — [Report the observed llama.cpp load stage](2026-12-02-report-observed-llamacpp-load-stage.md)

- **2026-12-02** — [Keep the previous llama.cpp pack until its replacement is in place](2026-12-02-keep-backend-during-replacement.md)

- **2026-12-02** — [Skip vanished packs during backend selection](2026-12-02-skip-vanished-backend-packs.md)

- **2026-12-02** — [Share overlapping llama.cpp device probes](2026-12-02-share-overlapping-device-probes.md)

- **2026-12-02** — [Restore damaged settings from a local backup](2026-12-02-restore-damaged-settings-from-a-local-backup.md)

- **2026-11-26** — [Bind LoRA adapters to local model installations](2026-11-26-model-lora-selection.md)

- [Prepare text-only DeepSeek on Metal](2026-11-19-strata-metal-deepseek-text.md)

- [Use the GGUF context limit for manual Strata loads](2026-11-19-strata-gguf-context-limit.md)

- [Strip a leading UTF-8 BOM when reading credentials.json](2026-11-17-strip-utf8-bom-when-reading-credentials-json.md)

- [2026-11-17 — Select Strata releases by host compatibility](2026-11-17-select-strata-releases-by-host-compatibility.md)

- [2026-11-17 — Export agent integrations for embedding hosts](2026-11-17-export-agent-integrations.md)

- [2026-11-13 — Replay fragmented and partial tool turns through Foundry](2026-11-13-replay-fragmented-foundry-tool-turns.md)

- [2026-11-12 — Group parallel tool results before passing history to Foundry](2026-11-12-group-foundry-parallel-tool-results.md)

- [2026-11-12 — Repair Foundry tool boundaries from published markers](2026-11-12-repair-foundry-tool-boundaries-from-published-markers.md)

- [2026-11-12 — Publish Qwen3.5 tool token IDs before Foundry loads the model](2026-11-12-publish-foundry-qwen35-tool-token-ids.md)

- [2026-11-11 — Isolate managed Foundry CUDA DLLs on Windows](2026-11-11-isolate-managed-foundry-cuda-dlls-on-windows.md)

- [2026-11-11 — Prepare Foundry CUDA on Linux and ARM64](2026-11-11-prepare-foundry-cuda-on-linux-and-arm64.md)

- [2026-11-11 — Prepare Foundry Windows x64 CUDA from NVIDIA](2026-11-11-prepare-foundry-windows-x64-cuda-from-nvidia.md)

- [2026-11-10 — Prepare Foundry macOS WebGPU through ORT](2026-11-10-prepare-foundry-macos-webgpu-through-ort.md)

- [2026-11-10 — Upgrade Foundry Local with build-scoped preparation](2026-11-10-upgrade-foundry-local-with-build-scoped-preparation.md)

- [2026-11-10 — Offer the upstream Linux x64 CUDA and Windows arm64 Vulkan builds](2026-11-10-offer-upstream-linux-x64-cuda-and-windows-arm64-vulkan.md)

- [2026-11-07 — Expose typed FastFlowLM launch settings through the core](2026-11-07-expose-flm-launch-settings.md)

- [2026-11-06 — Wait for FLM cancellation within one deadline](2026-11-06-wait-for-flm-cancellation-within-one-deadline.md)

- [2026-11-05 — Limit Ubuntu NPU installation to the approved transaction](2026-11-05-limit-ubuntu-npu-installation-to-the-approved-transaction.md)

- [2026-11-05 — Offer the upstream Linux x64 ROCm build](2026-11-05-offer-upstream-linux-rocm.md)

- [2026-11-04 — Run only GPU builds the card can run, and retry a failed GPU load once on the next build](2026-11-04-run-only-gpu-builds-the-card-can-run-and-retry-once.md)
- [2026-11-04 — Smoke-test Windows engine packs, retry locked moves, and find GPUs without PowerShell](2026-11-04-smoke-test-windows-packs-and-probe-gpus-without-powershell.md)
- [Wait out a Windows hold before deleting a backend pack](2026-11-13-removing-a-backend-pack-waits-out-a-windows-hold.md)
- **2026-11-02** — [Classify tensor-layout mismatches without claiming corruption](2026-11-02-tensor-layout-error.md) — "wrong number of tensors" is `MODEL_ARCH_NOT_SUPPORTED` on upstream llama.cpp too; truncation, invalid magic and EOF stay corrupt.

- [2026-11-03 — Serve coding agents with their window, bounded output and two shared-KV slots](2026-11-03-serve-coding-agents-with-their-window-and-bounded-output.md)
- [2026-11-02 — Wait for audio lifecycle cleanup and reject superseded jobs](2026-11-02-wait-for-audio-lifecycle-cleanup.md)

- **2026-10-29** — [Serve /v1/audio/speech from the loaded audio model through the job runner](2026-10-29-serve-v1-audio-speech-from-the-loaded-audio-model.md) — answered by the core, not forwarded: OpenAI body (`input` ≤ 4096, `voice`, `speed`, `instructions`, `response_format` wav/pcm) → a speech job via `AudioService.speechBackend()`, clip bytes + `X-Atomic-*` headers; a hang-up cancels; music/effects model → `model_not_loaded`, other `model` → 404; no OpenAI name aliases yet; not in `/openapi.json` until the app's iteration.
- **2026-10-29** — [Audio generation on audio.cpp is a module of its own: one server per model, a config the core writes, cancel by stopping the server](2026-10-29-audio-generation-on-audio-cpp-is-its-own-module.md) — `src/audio/` + `src/contracts/audio.ts` (camelCase, `AUDIO_ERROR_CODES`, `audio:{state,job,error}`), not another `MediaKind`; one `audiocpp_server --config <one model> --no-ui --backend …` per load, ready = `/health` + `/v1/models`; speech → `/v1/audio/speech`, music/effects → `/v1/tasks/run`; phases only; cancel stops the server and keeps the spec; exclusive GPU occupant on a GPU backend; `/atomic/v1/audio/*`.
- **2026-10-29** — [audio.cpp builds come from the Atomic fork through conf's mirror, as the engine-builds row audio-cpp](2026-10-29-audio-cpp-builds-come-from-the-atomic-fork.md) — `AtomicBot-ai/audio.cpp` builds flat zips without eSpeak-ng (GPL; the server stays Apache-2.0, Kokoro does not speak), conf mirrors and approves `backends/audiocpp-manifest.json`; one ggml release parser for sd.cpp and audio.cpp; `vX.Y.Z[-a<rev7>]` by version; sd.cpp's ladder without ROCm, failed rungs per engine; probe `--version` + `--list-devices` for GPU builds.
- **2026-10-29** — [Check audio.cpp builds with the engine candidate workflow](2026-10-29-check-audiocpp-builds-with-the-engine-candidate.md) — `engine=audio-cpp` (`kind: audiocpp`): the fork's, conf's mirror (staging manifest) and upstream's `vX.Y.Z[-a<rev>]` releases, pin from conf's audio.cpp manifest; sd.cpp's archive/completeness/fetch/report code shared through a release spec; flags and routes of `--help`, `--version` naming the tag's version; live install from a manifest on three CPU platforms, MOSS-TTS-Nano fetched for the runtime's tests; upstream builds cannot pass (no arm64 Linux/Windows).
- **2026-10-29** — [Cap the fitted window on unified-memory Macs below 16 GiB](2026-10-29-cap-the-fitted-window-on-unified-memory-below-16-gib.md) — qualifies ADR 2026-09-29: below 16 GiB of RAM the load plan also sends `--ctx-size`, 32768 (room for the agents' ~20K prompts) narrowed until weights + KV estimate + 1 GiB fit the margin's budget; the reader inlines a per-layer `head_count_kv` and the estimate counts only layers with KV heads (QA 2.2.29 B05: LFM2.5-2.6B took 131072 tokens on an 8 GiB Mac, now 32768; Llama-3.2-3B 10240)
- **2026-10-29** — [Refuse unknown chat roles and mixed embedding inputs before a local engine](2026-10-29-refuse-unknown-chat-roles-and-mixed-embedding-inputs.md) — `validate.ts`: chat roles `system`/`developer`/`user`/`assistant`/`tool` (`messages[i].role`), Responses message roles (`input[i].role`), embeddings `input` all token ids, all token arrays, or strings and input items (`param: input`); local engines only, the embedding module before it starts.
- **2026-10-28** — [Report unknown embedding models without chat sessions](2026-10-28-report-unknown-embedding-models-without-chat-sessions.md)

- **2026-10-28** — [Name the tensor split when llama.cpp's meta backend aborts](2026-10-28-name-the-tensor-split-when-it-aborts.md) — any stream mentioning `ggml-backend-meta.cpp` (llama.cpp builds that device only for `-sm tensor`) gets `TENSOR_SPLIT_FAILED_MESSAGE` under `LLAMA_CPP_PROCESS_ERROR`; a crash exit upgrades only the generic message, so it survives SIGABRT (ATO-556).
- **2026-10-27** — [GenieX runs in a host mode of the core binary with generation in a Worker](2026-10-27-geniex-runs-in-a-host-mode-with-generation-in-a-worker.md) — `geniex-host probe|inspect|serve`; the library in a Bun Worker bound by `bun:ffi` (`worker.ts` and `ffi-bun.ts` allow-listed), a synchronous token callback posting to the main thread, a cancel flag in a `SharedArrayBuffer`; the Worker bundled as its own entry of each binary; tool calls, thinking and a JSON-schema grammar handled by the host; unverified on hardware until the spike.
- **2026-10-27** — [GenieX builds are Qualcomm's SDK zips from its S3 mirror, gated by our own ABI number, with the HTP bundle loaded from the build folder](2026-10-27-geniex-builds-are-qualcomm-sdk-zips-with-an-abi-number.md) — explicit S3-mirror or GitHub-release URLs with sha256 in conf, `abi` the core must bind, only `lib/**` kept, probed before the swap with the devices recorded; the provider on Snapdragon X Elite and X2 Elite only, by the processor string.
- **2026-10-27** — [Codex runs on a profile of its own; the shared config.toml is only repaired](2026-10-27-codex-runs-on-a-profile-of-its-own.md) — `launch codex` runs `codex --profile atomic-chat` (Codex ≥ 0.134) on `<codex_home>/atomic-chat.config.toml`, ours iff it starts with `# Managed by Atomic Chat`; the managed regions earlier versions put into `config.toml` are removed only when every one is recognised and the result parses (else a conflict, file untouched), with a never-overwritten backup; `smol-toml` added; the `codex__*` app fixtures retired.
- **2026-10-26** — [An app core does not retire while it works, nor for time it was not running](2026-10-26-an-app-core-does-not-retire-while-it-works.md) — the app-lease check is pure (`src/core/app-lease.ts`): every check credits each lease with the time the process was not running; with no client left, a busy engine (image/video job, non-auxiliary load) postpones retirement; retiring closes admission (`acceptShutdown`), so a racing register gets `CORE_NOT_RUNNING`.
- **2026-10-26** — [Report timings and token counts for API requests nobody watched](2026-10-26-report-timings-and-token-counts-for-unwatched-api-requests.md) — `api:request` `finished` carries finish fields for every reported request; an unwatched one (`seq` -1) never has `reply_preview` (its telemetry keeps no text); a non-streamed local answer's usage/timings are read, an unwatched stream goes through the observed relay; `include_usage` injection stays watched-only.
- **2026-10-22** — [Leave the knobs a provider was not sent out of its recipe](2026-10-22-leave-unsent-knobs-out-of-a-remote-recipe.md) — `steps`/`cfgScale`/`seed`/`batchSeed` (video `steps`/`cfgScale`/`seed`) optional in `ImageRecipe`/`VideoRecipe`; a remote recipe has only what its model was sent (a clip never steps or CFG); the parsers accept them absent in a remote recipe only, old 0/0/-1 records still parse; the A1111 line drops the field; `/v1/videos` `atomic.seed` is `null` without one.
- **2026-10-21** — [LiteRT-LM runs in a host mode of the core binary with its own OpenAI server](2026-10-21-litert-lm-runs-in-a-host-mode-with-its-own-openai-server.md) — `litert-host probe|inspect|serve` on `bun:ffi` (the second allow-listed `bun:*` file), chunks copied on the library's thread by a TinyCC shim into a FIFO drained from JS; the host's own OpenAI server, FIFO generations, four warm conversations; verified on macOS, Linux and Windows x64.
- **2026-10-21** — [LiteRT-LM builds are Google's PyPI wheels, gated by our own ABI number](2026-10-21-litert-lm-builds-are-pypi-wheels-with-an-abi-number.md) — explicit `files.pythonhosted.org` URLs with sha256 in conf, `abi` the core must bind, only the native part of `litert_lm/` kept under `lib/`, probed before the swap.
- **2026-10-21** — [Route a selected model id to its selected provider, or keep a locally selected one local](2026-10-21-route-a-selected-model-id-to-its-selected-provider-only.md) — `PUT/GET /atomic/v1/server/selection` `{models:[{model, provider}]}`; an id selected on a cloud provider goes there only; one selected on a local engine goes to that engine, else any local session, else 503 `selected_provider_unavailable`, never remote; ids without a selection keep "remote wins over local"; `/v1/models` lists each id once, by where its requests go.
- **2026-10-21** — [Answer an unknown model and an empty conversation with OpenAI errors](2026-10-21-answer-an-unknown-model-and-an-empty-conversation-with-openai-errors.md) — the unknown-model 404 is `{"error": {type: invalid_request_error, code: model_not_found, param: model}}` with the old text as its message; `messages: []` to a local session on `/chat/completions` and `/messages` is a 400 `empty_array`; the three `proxy-http` fixtures are corrected as a known divergence.
- **2026-10-21** — [Check stable-diffusion.cpp builds with the engine candidate workflow](2026-10-21-check-sdcpp-builds-with-the-engine-candidate.md) — `engine=sd-cpp` (`kind: sdcpp`): fork builds and conf's signed mirror checked against the staging manifest, pin from conf's sd.cpp manifest, sd.cpp's own surface checks in the same report schema, live on three CPU platforms with FLUX.2 Klein and a manifest install; `ATOMIC_DIFFUSION_BACKEND=cpu`; core suites on the engine's platforms.
- **2026-10-20** — [Check PrismML builds with the engine candidate workflow, as upstream ones are checked](2026-10-20-check-prismml-builds-with-the-engine-candidate.md) — `engine=atomic-prism`: tags, repo, branch, pin source (conf's PrismML manifest), no mirror and the Bonsai live test are data in `.github/engine-candidate/atomic-prism.json`; refines the 2026-10-15 candidate check.
- **2026-10-19** — [Process identities do not depend on who reads them](2026-10-19-process-identities-do-not-depend-on-the-reader.md) — `darwin-utc:`/`win32-utc:` start identities (`ps` under `LC_ALL=C TZ=UTC`, UTC ticks); a legacy `darwin:`/`win32:` difference is `unknown`, never `mismatch`; the instance lock decides by `owner_started_at` first; download sidecars are not listed as diffusion model files.
- **2026-10-15** — [Foundry Local runs in a hidden host mode of the core binary, one process per model](2026-10-15-foundry-local-runs-in-a-host-mode-of-the-core-binary.md) — `foundry-host probe|prepare|serve` on `bun:ffi` (the one `bun:*` file in `src/`, allow-listed), started with `process.execPath`; sessions behind the core's gateway, forwarded under `/catalogs/local`; `SpawnSpec.stdin: 'pipe'` and the gateway's `basePath` added; Windows arm64, notarized macOS and NPU still gate the release.
- **2026-10-15** — [Foundry Local's accelerators are prepared only when a client orders it](2026-10-15-foundry-local-accelerators-are-prepared-on-the-clients-order.md) — `GET /runtimes/foundry-local/accelerators` (cached probe) and `POST …/prepare` (one at a time, `foundry-local:accelerators` steps, `fraction: null` for Windows ML); core's own `accelerators.json`; loads refused with `FOUNDRY_LOCAL_ACCELERATOR_NOT_PREPARED`.
- **2026-10-15** — [Check an upstream llama.cpp candidate only when asked: a surface diff, then live tests beside the pin on five OS](2026-10-15-check-an-engine-candidate-only-when-asked.md) — `engine-candidate.yml` is `workflow_dispatch` only (inputs `tag`, `repo`, `candidate_id`, `core_ref`, `pin`, `conf_ref`, `suites`); resolve → surface diff → core suites on 5 OS → live on 5 OS × {pin, candidate} → `results.json`; `npm run engine:check` runs the same for this host from a tag, a mirror or `--bin`; a test failing only on the candidate is its regression, on both the core's.
- **2026-10-15** — [The core does not download model files; clients do](2026-10-15-core-does-not-download-models.md) — model setup (`/models/setup-plan`, `/model-setups/*`, `model-setup:changed`, `model_setups`, `MODEL_SETUP_*`), `downloadHfModel`, `downloadStreams` and the `./downloads` export are removed; `/models/compatibility` and `/families` stay; `prism-setups/` is removed at startup; `serve owner/repo` without the model on disk is `MODEL_NOT_FOUND`. Supersedes the model setup of 2026-10-05 and the parallel downloads of 2026-10-10.
- **2026-10-13** — [SGLang runs `sglang.launch_server` with its static share sized by core from free memory](2026-10-13-sglang-runs-sglang-launch-server-with-its-static-share-sized-by-core-from-free-memory.md) — `--mem-fraction-static` = `(free − R) / free` from the re-probed card; text only through the checkpoint's own override; the output limit by `SGLANG_MAX_NEW_TOKENS_LIMIT`; managed provider lists read `MANAGED_PROVIDER_IDS`.
- **2026-10-13** — [Read upstream llama.cpp from a release list that names the oldest core each release runs on](2026-10-13-read-upstream-llama-cpp-from-a-release-list.md) — conf `backends/llamacpp-upstream-releases.json`: per backend the newest release with `min_core_version` ≤ this core and an approved archive (candidates on `allow_candidate_builds`); 1 h TTL + `releases.cache.json`; the legacy `manifest.json` only when the list answers unreadable; any listed tag installs from the mirror against its hash.
- **2026-10-13** — [Remote media is a core module that shares the diffusion job table](2026-10-13-remote-media-shares-the-diffusion-job-table.md) — `target`/`remote` on the diffusion requests run a cloud or self-hosted provider's model through the same table, events and galleries; adapters per provider API in `src/media/`; no retried submits, clips resumed from `remote-jobs.json`; media out of the key binding and of `/v1/models`.
- **2026-10-10** — [The terminal patch is ported, and everything it changes for the app is opt-in](2026-10-10-the-terminal-patch-is-ported-and-what-it-changes-is-opt-in.md) — `publicApiKeys`, `downloadStreams` (+ timed progress), `remoteGgufTimeoutMs` (unset waits; `atc` sets 20 s) are options; `GET /snapshot` lists running downloads; `GgufParseError` kept.
- **2026-10-10** — [TensorRT-LLM asks for whole KV blocks, captures CUDA graphs only where they fit, and must generate one token before it is ready](2026-10-10-tensorrt-llm-kv-in-whole-blocks-graphs-only-where-they-fit-and-a-test-token.md) — `max_tokens` is `batch × ceil(context/32) × 32`; `cuda_graphs: on` adds a 5 GiB reserve to the check, `auto` keeps graphs only with that much room (`tensorrtLlmLaunchPlan`); `generationProbe` refuses an engine that answers `/health` but cannot generate; a failed load leaves a line in the core log.
- **2026-10-09** — [Run CI's unit and e2e suites as parallel jobs, and split the watchdog script tests](2026-10-09-run-ci-unit-and-e2e-as-parallel-jobs.md) — `gate`, `unit` and `e2e` start together, Windows unit runs in two shards, macOS on all three cores; the watchdog's real-time script tests are four files (CI 7.5 → ~3.3 min, local `npm test` 64 → ~33 s).
- **2026-10-09** — [TensorRT-LLM's memory check counts the engine's own layout of the weights and a 2 GiB runtime](2026-10-09-tensorrt-llm-memory-check-counts-the-engines-weight-layout.md) — `weightLayoutAllowanceBytes` (5% of the weights, `weight_layout_bytes`) and `TENSORRT_LLM_RUNTIME_OVERHEAD_BYTES` 2 GiB; Qwen3.8-27B-NVFP4 is refused on a 24 GiB card instead of spilling under WDDM.
- **2026-10-09** — [A distilled schedule closes on 0, and Qwen Image 2.1 Turbo runs as Qwen Image 2.1](2026-10-09-a-distilled-schedule-closes-on-zero-and-qwen-image-2-1-turbo-joins-its-family.md) — `custom_sigmas` gets the closing 0 sd.cpp needs to run every step, in `img_gen` as in `vid_gen`; `isQwenImage21` gives `qwen-image-2.1-turbo` the workflows, projector rule and build-883 floor of `qwen-image-2.1`.
- **2026-10-09** — [A build that dies while loading is skipped, and the user's own llama.cpp build goes first](2026-10-09-a-build-that-dies-while-loading-is-skipped-and-the-picked-build-goes-first.md) — `spawnOnFirstGoodEngine` falls back on `MODEL_LOAD_FAILED` too and fails with the crash when no build is left; `orderUpstreamCandidates` tries the picked `version_backend` first.
- **2026-10-09** — [Calibrate the video decode apart from the steps](2026-10-09-calibrate-the-video-decode-apart-from-the-steps.md) — M1 Metal decode factor 87 from a measured M1 Max; recipes record `decodeMs`; the history multiplier splits into `sampling` and `decode`.
- **2026-10-08** — [A generating image or video job is never evicted by a chat load](2026-10-08-a-generating-media-job-is-never-evicted-by-a-chat-load.md) — an occupant may report `busy` + `remedy`; diffusion does while a live job runs, and residency refuses the claim with `GPU_BUSY` instead of stopping it.
- **2026-10-08** — [A decision engine probe that could not run is not an unsupported engine](2026-10-08-a-decision-probe-that-could-not-run-is-not-unsupported.md) — `-h` gets 30 s through `runHelp`; a probe that timed out, could not start or crashed fails the start with its own code (`MODEL_LOAD_TIMED_OUT` / `MODEL_LOAD_FAILED`, state `failed`), never `DECISION_ENGINE_UNSUPPORTED`.
- **2026-10-08** — [Malformed or undecodable embedding media is a 400 that names the field](2026-10-08-embedding-media-errors-are-client-errors.md) — `checkEmbeddingRequest` checks the media string llama-server reads (data: URL form, standard base64, placeholders); the engine's 500 for undecodable media becomes a 400 with `param`.
- **2026-10-08** — [The core applies engine updates on a client's command and owns llama.cpp's version_backend](2026-10-08-the-core-applies-engine-updates-and-owns-version-backend.md) — `/engines/{versions,:e/update,:e/builds/:v/:variant[/activate]}`, `engine:changed`, `src/engines/`; supersedes the "does not write `version_backend`" clause of 2026-09-27; managed engines reinstall as remove → setup; the installer's llama.cpp packs are `bundled`.
- **2026-10-07** — [The core owns the sd.cpp and MLX engine builds: manifest, install, update and removal](2026-10-07-the-core-owns-sdcpp-and-mlx-engine-builds.md) — `/engine-builds/:engine/…`, `src/engine-builds/`; supersedes the engine-download part of 2026-09-17 (image generation module), follows 2026-09-27; the diffusion `…/backends` routes are removed.
- **2026-10-07** — [Embedding models are their own core module, served by name on /v1/embeddings](2026-10-07-embedding-models-are-their-own-core-module.md) — `src/embedding/`: one upstream `llama-server --embedding` (b11454 for EmbeddingGemma 2, b11240 with a projector), readiness by a real vector and `/props.modalities`, `/v1/embeddings` by `model` with inline-media / modality / `dimensions` checks, listed in `/v1/models`; RAG untouched.
- **2026-10-06** — [vLLM runs `vllm serve` with its KV cache in bytes and its memory share sized by core](2026-10-06-vllm-runs-vllm-serve-with-memory-sized-by-core.md) — the `vllm` adapter, `beforeCreate` now hands an engine its launch plan.
- **2026-10-06** — [Managed engines are registered specs, and an engine id is its provider id](2026-10-06-managed-engines-are-registered-specs-and-engine-id-is-the-provider-id.md) — `ManagedEngineSpec`, `ManagedEngineRegistry`, `ManagedTextRuntime(spec)`, `wireManagedEngine`.
- **2026-10-06** — [One model store for every managed engine; TensorRT-LLM's models move into it at startup](2026-10-06-one-model-store-for-every-managed-engine-and-trt-models-move-into-it.md) — `<data>/managed-models`, `GET /managed-models/location`, `DELETE /managed-models/:id` replace the `tensorrt-llm` routes.
- **2026-10-06** — [One quantization naming rule for every managed engine; a name is the encoding on disk](2026-10-06-one-quantization-naming-rule-for-every-managed-engine.md) — `autoawq_w4a16`, `gptq_*`, `hf_fp8`, `ct_*`; no TensorRT-LLM verdict changes.
- **2026-10-06** — [Run upstream decision GGUFs on stock llama.cpp, chosen by the model file](2026-10-06-run-decision-models-on-upstream-llamacpp.md) — extends the 2026-09-30 decision module: `<arch>.decision.type` → `llamacpp-upstream` at the type's build floor (b11370 / clef b11371 / clef + images b11418), readiness by `output_modalities`, no router (501 `UNSUPPORTED_ENDPOINT`), `mmproj_path` and `ctx_size` settings.
- **2026-10-05** — [PrismML provider: a per-file compatibility gate and one recoverable model setup](2026-10-05-prismml-provider-compatibility-gate-and-model-setup.md) — implements the record below: conf manifest with candidate/approved, update reasons, offline load gate on every llama.cpp provider, `/models/setup-plan` + `/model-setups`, core 0.10.0.
- **2026-10-05** — [Use PrismML llama.cpp for desktop Bonsai](2026-10-05-use-prismml-llamacpp-for-desktop-bonsai.md) — implementation direction: isolated provider, shared GGUF storage, model-aware routing and onboarding; Metal on Mac, no new MLX path.
- **2026-10-02** — [Bump core to 0.9.2 after merging main's 0.8.0-0.9.1](2026-10-02-bump-core-to-0-9-2-after-merging-main.md) — supersedes the version of the 2026-10-01 0.7.5 record; the app branch pins 0.9.2.
- **2026-10-02** — [tensorrt-llm: what the Windows live acceptance changed](2026-10-02-tensorrt-llm-windows-live-acceptance-fixes.md) — supersedes D2's `--no-distribution` of the 2026-10-01 Windows record and the discrete-card half of the 2026-09-29 unified-memory KV record; adds `max_batch_size`, `kv_cache_max_tokens`, `cuda_graphs`, `kv_cache_dtype`, `windows-restart-pending`.
- **2026-10-01** — [TensorRT-LLM on Windows runs in Atomic Chat's own WSL distribution, switched on by conf](2026-10-01-tensorrt-llm-on-windows-runs-in-atomic-chats-own-wsl-distribution.md) — WSL transport, guest as a Linux host, one elevated step, `GET /models/tensorrt-llm/location`, `windows.json` in conf main is the switch.
- **2026-10-01** — [Install distributions come from a per-platform environment manifest, not the engine descriptor](2026-10-01-read-install-distributions-from-the-environment-manifest.md) — adds `RequirementPlan.environment_manifest_id`; core refuses a descriptor with `recipes` (r1 installs reinstall).
- **2026-10-01** — [Bump core to 0.7.5 after merging main's 0.7.1-0.7.4](2026-10-01-bump-core-to-0-7-5-after-merging-main.md) — supersedes the version half of the 2026-09-28 0.7.0 bump record.
- **2026-09-30** — [The decision model is its own core module, outside the sessions registry](2026-09-30-the-decision-model-is-its-own-core-module.md) — adds the `decision` settings section, `/atomic/v1/decision/*`, `decision:*` events and the `/v1/systemone`, `/v1/router/score` passthrough.
- **2026-09-30** — [Gate embedded MTP on every upstream MTP architecture](2026-09-30-gate-embedded-mtp-on-every-upstream-mtp-architecture.md) — 2 → 14 architectures, matching llama.cpp b10809.
- **2026-09-30** — [Fall back to offload when the GPU runs out of memory](2026-09-30-fall-back-to-offload-when-the-gpu-runs-out-of-memory.md) — adds `LoadDiffusionModelRequest.offloadFallback`.
- **2026-09-30** — [Keep the video ETA past its forecast](2026-09-30-keep-the-video-eta-past-its-forecast.md) — prices the Metal decode ×10 and doubles a spent forecast instead of going `null`.
- **2026-09-29** — [Report the tiled decode and tile it by memory](2026-09-29-report-the-tiled-decode-and-tile-it-by-memory.md) — adds `VideoJobProgress.decodeTiles`.
- **2026-09-29** — [Leave half of RAM to the system when fitting on unified memory](2026-09-29-leave-half-of-ram-to-the-system-when-fitting-on-unified-memory.md) — qualifies the app's ATO-465 fit default on Apple silicon.
- **2026-09-28** — [Estimate video generation before and during the job](2026-09-28-estimate-video-generation-before-and-during-the-job.md) — widens `VideoJobProgress.etaSeconds` to the whole job.
- **2026-09-28** — [The app core writes its own log file](2026-09-28-the-app-core-writes-its-own-log-file.md)
- **2026-09-30** — [Task 2.23 review minors: no CDISpecDirs requirement, receipt identity without the log tail, exact argv, a readable spec, the causing routes](2026-09-30-task-2-23-review-minors-cdi-dirs-receipt-identity-exact-argv.md) — supersedes the CDISpecDirs requirement of the two 2026-09-28 round-2 records.
- **2026-09-30** — [The recipe runs systemctl reset-failed before starting or restarting Docker](2026-09-30-recipe-resets-failed-docker-units-before-starting.md)
- **2026-09-30** — [The plan warns when the host's routes cover Docker's default address pools; a failed start names the cause](2026-09-30-plan-warns-when-routes-cover-docker-address-pools.md)
- **2026-09-30** — [The GPU runtime is ready only with an NVIDIA CDI device; the recipe installs the full toolkit and generates the spec](2026-09-30-gpu-runtime-ready-only-with-an-nvidia-cdi-device.md) — supersedes the CDI-default half of the 2026-09-28 round-3 record.
- **2026-09-30** — [GET /environments/descriptors/:id reads the descriptor cache only: 404 for an uncached id, 422 off Linux](2026-09-30-cached-runtime-descriptor-route.md)
- **2026-09-30** — [RequirementPlan reports the disk path and free space the core measured, outside the plan digest](2026-09-30-requirement-plan-reports-the-measured-disk-path-and-free-space.md)
- **2026-09-30** — [tensorrt-llm: the default card is the one with the most free memory, for the load and the check alike](2026-09-30-tensorrt-llm-default-card-is-the-one-with-the-most-free-memory.md) — supersedes the GPU-selection half of the 2026-09-28 KV-reserve/GPU-selection record.
- **2026-09-29** — [Hardening review minors: the capped log keeps whole lines, an unreadable init system is an unread fact, and OOM numbers come from one failure](2026-09-29-hardening-review-minors-whole-lines-unread-init-and-paired-oom-numbers.md) — amends the whole-log (both ends) and the systemd records below.
- **2026-09-29** — [tensorrt-llm: the whole-log read keeps both ends, numbers come from the last failure, and an unsupported architecture is named before OOM](2026-09-29-tensorrt-llm-whole-log-read-keeps-both-ends-and-architecture-comes-first.md) — amends the cap wording and check order of the KV-fraction-0.8 / whole-log record below.
- **2026-09-29** — [Linux setup: an install plan needs systemd, and a host without it is blocked before consent](2026-09-29-linux-setup-needs-systemd-for-an-install-plan.md)
- **2026-09-29** — [tensorrt-llm: on a unified-memory card the KV cache is bounded by tokens, and the memory check reserves exactly that](2026-09-29-tensorrt-llm-unified-memory-kv-cache-bounded-by-tokens.md) — amends the unified-memory branch of the real-formula KV-reserve record below.
- **2026-09-29** — [tensorrt-llm: the default KV-cache fraction is 0.8, and an early exit is classified from the whole log](2026-09-29-tensorrt-llm-kv-cache-fraction-0-8-and-oom-read-from-the-whole-log.md) — amends the default fraction in the two KV-reserve records and the tail-only classification in the managed-text lifecycle record below.
- **2026-09-29** — [Live-fix review minors: a wrapper without a schema is refused, and the journal record's caveats](2026-09-29-live-fix-review-minors-wrapper-without-schema-refused-and-journal-caveats.md) — amends the two entries below (json_schema wrapper, docker journal).
- **2026-09-29** — [The host step reads docker.service's journal when Docker does not start](2026-09-29-host-step-reads-the-docker-journal-when-docker-does-not-start.md)
- **2026-09-29** — [tensorrt-llm: the session gateway unwraps OpenAI's json_schema wrapper to the bare schema](2026-09-29-tensorrt-llm-json-schema-wrapper-unwrapped-by-the-session-gateway.md)
- **2026-09-29** — [Plan digest after a re-ask, and what a resume may approve](2026-09-29-plan-digest-after-a-re-ask-and-what-a-resume-may-approve.md) — corrects the text of the resume-never-swaps-the-approval record below; no behaviour change.
- **2026-09-29** — [An engine removal holds its loads off and unloads through the facade](2026-09-29-an-engine-removal-holds-loads-off-and-unloads-through-the-facade.md) — supersedes item 2 and the load-vs-removal consequences of the provider-shares-handle record below.
- **2026-09-29** — [The engine container runs as the invoking user, and a removal never leaves a ready record behind](2026-09-29-the-engine-container-runs-as-the-invoking-user.md)
- **2026-09-29** — [tensorrt-llm: guided decoding is enabled per family, and every non-text response_format is gated](2026-09-29-tensorrt-llm-guided-decoding-is-enabled-per-family.md)
- **2026-09-29** — [tensorrt-llm: the KV-cache reserve uses the real per-token formula, and memory is checked only after eviction](2026-09-29-tensorrt-llm-kv-reserve-is-the-real-formula-and-memory-is-checked-after-eviction.md) — supersedes the record below in full, and (again) the KV-reserve half of the 2026-09-28 KV-reserve/GPU-selection record further down.
- **2026-09-29** — [tensorrt-llm model check: the KV-cache reserve is weight bytes times (1 - kv_cache_free_gpu_memory_fraction)](2026-09-29-tensorrt-llm-model-check-kv-reserve-uses-the-configured-fraction.md) — superseded same day by the record above; supersedes the KV-reserve half of the 2026-09-28 KV-reserve/GPU-selection record below.
- **2026-09-29** — [GPU residency holds stopping sessions until exit, grants inside the turn, and names a remedy](2026-09-29-gpu-residency-holds-stopping-sessions-and-grants-inside-the-turn.md) — amends the entry below (review r1).
- **2026-09-29** — [GPU residency is derived from what each engine reports, and GPU_BUSY names what would not stop](2026-09-29-gpu-residency-is-derived-from-what-each-engine-reports.md) — replaces the stateful `ResidencyPolicy` ported by task 2.2.
- **2026-09-29** — [The tensorrt-llm provider shares the setup operation's Docker handle, installation store and machine](2026-09-29-tensorrt-llm-provider-shares-the-setup-operations-handle-store-and-host.md) — supersedes items 3–4 of the route-policy record below.
- **2026-09-29** — [tensorrt-llm sessions carry a route policy to the public server](2026-09-29-tensorrt-llm-sessions-carry-a-route-policy-to-the-public-server.md)
- **2026-09-28** — [tensorrt-llm's output-length setting is enforced by the session gateway, not argv](2026-09-28-tensorrt-llm-output-cap-enforced-by-the-session-gateway.md)
- **2026-09-28** — [The managed-text lifecycle owns load stages, fast failure, the engine cache and confirmed stop](2026-09-28-managed-text-lifecycle-owns-load-stages-cache-and-stop.md)
- **2026-09-28** — [Bump core to 0.7.0 for the TensorRT-LLM descriptor gate](2026-09-28-bump-core-to-0-7-0-for-the-tensorrt-llm-descriptor-gate.md)
- **2026-09-28** — [tensorrt-llm model check: a fixed KV-cache reserve fraction, and unified memory ranks as zero for GPU selection](2026-09-28-tensorrt-llm-model-check-kv-reserve-and-gpu-selection.md)
- **2026-09-28** — [Linux probe drops docker-group tracking; the install recipe always pairs enable+group](2026-09-28-linux-probe-drops-docker-group-tracking-and-recipe-blocks-pair.md)
- **2026-09-28** — [Host-step executor fix round 4: name-only, fail-closed package queries](2026-09-28-host-step-executor-fix-round-4.md) — supersedes round 3's rpm query shapes, its recipe-package exclusion and its `-y`/read-only claims.
- **2026-09-28** — [Host-step executor fix round 3: live Obsoletes check, /proc/self/fd folder pinning](2026-09-28-host-step-executor-fix-round-3.md) — supersedes round 2's `--setopt=obsoletes=False` claim and its residual-race text.
- **2026-09-28** — [Host-step executor fix round 2: dnf Obsoletes, user-owned folders only, bounded kill](2026-09-28-host-step-executor-fix-round-2.md) — supersedes the round-1 record's dnf and residual-race statements.
- **2026-09-28** — [Host-step executor fix round 1: trusted folders, --no-remove, own-property lookups](2026-09-28-host-step-executor-fix-round-1.md) — amends the host-step executor record below; states what `recipe_digest` covers.
- **2026-09-28** — [The host-step executor runs the container-runtime recipe in core, as pinned data](2026-09-28-host-step-executor-runs-the-container-runtime-recipe-in-core.md)
- **2026-09-28** — [Linux probe fix round 5: an effective group member with something missing gets the plan, not access-unexplained](2026-09-28-linux-probe-effective-member-falls-through-to-plan-round-5.md) — supersedes the unconditional access-unexplained rule (round 2) and the immutable-gate divergence (round 4).
- **2026-09-28** — [Linux probe fix round 4: relogin names every missing component, and one install gate for every path](2026-09-28-linux-probe-relogin-names-every-missing-component-round-4.md) — supersedes the "relogin fires alone" consequence of the round-3 fix record below.
- **2026-09-28** — [Linux probe fix round 3: relogin is a blocker on every distro, and CDI has a version-based default](2026-09-28-linux-probe-relogin-is-a-blocker-and-cdi-defaults-by-version-round-3.md) — supersedes the relevant claims of the round-2 fix record below.
- **2026-09-28** — [Linux probe fix round 2: docker info's exit code is not proof, and relogin-only needs real evidence](2026-09-28-linux-probe-tightens-ready-except-access-round-2.md) — supersedes the relevant claims of the round-1 fix record below.
- **2026-09-28** — [Linux probe fix round 1: docker_group returns as diagnostics, may_require_relogin is always true](2026-09-28-linux-probe-restores-docker-group-diagnostics-round-1.md) — supersedes the same-day "drops docker-group tracking" record.
- **2026-09-28** — [Linux probe drops docker-group tracking; the install recipe always pairs enable+group](2026-09-28-linux-probe-drops-docker-group-tracking-and-recipe-blocks-pair.md) — superseded same day, kept as record.
- **2026-09-28** — [src/runtime/environment/inventory.ts is the model-file digest, not the host-inventory report](2026-09-28-inventory-ts-is-the-model-file-digest-not-the-host-report.md)
- **2026-09-29** — [A resume never swaps the approval; carried work runs under the consented digest](2026-09-29-linux-setup-resume-never-swaps-the-approval.md) — amends the three entries below (review r3).
- **2026-09-29** — [Keep the consented plan digest on the wire, and remove only images the setup pulled](2026-09-29-linux-setup-keeps-the-consented-digest-and-owns-only-what-it-pulled.md) — amends the two entries below (review r2).
- **2026-09-29** — [Bind a carried-over consent to its descriptor, and count only the disk the image still needs](2026-09-29-linux-setup-consent-binds-descriptor-and-disk-counts-what-is-left.md) — amends the entry below (review r1).
- **2026-09-29** — [Run the Linux engine setup and removal as one durable operation](2026-09-29-linux-setup-operation-and-engine-removal.md)
- **2026-09-28** — [Managed runtime layout: the shared per-user root only, no per-scope artifact store](2026-09-28-managed-runtime-shared-root-only-no-per-scope-artifact-store.md)
- **2026-09-28** — [Point DOCKER_CONFIG at an empty core-owned directory instead of deleting it; --pull=never on create/run](2026-09-28-point-docker-config-at-an-empty-core-owned-directory.md)
- **2026-09-28** — [Managed-runtime execution journal: an orphan is any instance id but our own, no liveness probe](2026-09-28-managed-runtime-orphans-are-any-instance-id-but-our-own.md)
- **2026-09-28** — [Pull the model image over the Docker Engine API, not `docker pull`](2026-09-28-pull-the-model-image-over-the-docker-engine-api.md)
- **2026-09-28** — [Port managed-runtime contracts selectively from feat/tenzor-rt](2026-09-28-port-managed-runtime-contracts-selectively-from-feat-tenzor-rt.md)
- **2026-09-27** — [The core advises on backends for both llama.cpp providers; the app decides when to act](2026-09-27-the-core-advises-on-backends-the-app-decides.md)
- **2026-09-27** — [The core probes hardware with shell tools and is the only source of hardware facts](2026-09-27-the-core-probes-hardware-with-shell-tools.md) — revises PLAN.md §2 decision 10.
- **2026-09-23** — [Release arm64 binaries for Windows and Linux, proven on native arm runners](2026-09-23-release-arm64-binaries-for-windows-and-linux.md)
- **2026-09-23** — [Serve /v1/videos as an asynchronous facade backed by the gallery](2026-09-23-serve-v1-videos-as-an-async-facade-backed-by-the-gallery.md)
- **2026-09-23** — [Generate video through the resident diffusion session, with its own wire types and files](2026-09-23-generate-video-through-the-resident-diffusion-session.md)
- **2026-09-22** — [Two things Bun's node:http does not tell the server: a client that hangs up before the answer, and an answer written before the body is read](2026-09-22-detect-a-client-that-hangs-up-before-the-answer-under-bun.md) — qualifies the 2026-09-15 Node-compatible-API decision with two confined work-arounds pinned under both runtimes.
- **2026-09-22** — [The core owns its error reporting](2026-09-22-the-core-owns-its-error-reporting.md) — supersedes the app-only parts of the 2026-09-21 Sentry record.
- **2026-09-21** — [Report core errors to its own Sentry project](2026-09-21-report-core-errors-to-its-own-sentry-project.md)
- **2026-09-21** — [Image generation follows app v2.0.42: engine gating, output checks, finalize under the load lock](2026-09-21-diffusion-follows-app-v2-0-42-engine-gating-and-output-checks.md)
- **2026-09-21** — [Configure ZCode for launch through its provider file, pinned by ported tests instead of golden fixtures](2026-09-21-configure-zcode-for-launch-without-golden-fixtures.md)
- **2026-09-21** — [Classify llama.cpp failures per provider](2026-09-21-classify-llama-cpp-failures-per-provider.md)
- **2026-09-18** — [Reap the tunnel Atomic Chat 2.0.40 journalled at the data root](2026-09-18-reap-the-tunnel-atomic-chat-2-0-40-journalled-at-the-data-root.md)
- **2026-09-18** — [Serve /v1/images/generations locally from the job runner](2026-09-18-serve-images-generations-locally-from-the-job-runner.md)
- **2026-09-17** — [A minimal PNG codec on node:zlib for recipes and thumbnails](2026-09-17-a-minimal-png-codec-on-node-zlib-for-recipes-and-thumbnails.md)
- **2026-09-17** — [Image generation is its own module, not a local runtime](2026-09-17-image-generation-is-its-own-module-not-a-local-runtime.md)
- **2026-09-17** — [The diffusion surface speaks the app's camelCase and error codes verbatim](2026-09-17-diffusion-speaks-the-apps-camelcase-and-error-codes-verbatim.md)
- **2026-09-17** — [spawnManaged reports raw chunks and can skip capturing output](2026-09-17-spawnmanaged-reports-raw-chunks-and-can-skip-capturing-output.md)
- **2026-09-17** — [Pin the diffusion port with hand-ported test tables and a live test](2026-09-17-pin-the-diffusion-port-with-hand-ported-tables-and-a-live-test.md)
- **2026-09-17** — [The core owns the Cloudflare quick tunnel next to the public listener](2026-09-17-the-core-owns-the-cloudflare-quick-tunnel.md)
- **2026-09-17** — [Probe the tunnel through the raw-socket client with an address pin](2026-09-17-probe-the-tunnel-through-the-raw-socket-client-with-an-address-pin.md)
- **2026-09-17** — [Trust the live tunnel name and the accepted socket's address as a per-request group](2026-09-17-trust-the-tunnel-name-and-the-accepted-socket-address-per-request.md)
- **2026-09-17** — [Report download stages as their own event, and answer free disk space inside the data folder](2026-09-17-report-download-stages-as-their-own-event.md)
- **2026-09-17** — [Cancel a model load through a shared per-model registry outside the transition queue](2026-09-17-cancel-a-model-load-through-a-shared-registry.md)
- **2026-09-17** — [Validate downloaded macOS backends and repair installed upstream CUDA packs](2026-09-17-validate-downloaded-macos-backends-and-repair-upstream-cuda.md)
- **2026-09-17** — [Serialize sidecar load and unload before releasing a model claim](2026-09-17-serialize-sidecar-load-and-unload.md)
- **2026-09-17** — [Bind cloud keys to destinations and lease CLI operations](2026-09-17-bind-cloud-keys-and-lease-cli-operations.md)
- **2026-09-17** — [Isolate app and CLI core owners](2026-09-17-isolate-app-and-cli-owners.md)
- **2026-09-16** — [Acknowledge the post-write settings revision](2026-09-16-acknowledge-the-post-write-settings-revision.md)
- **2026-09-16** — [Test stage 3 through hermetic process boundaries](2026-09-16-test-stage3-through-hermetic-process-boundaries.md)
- **2026-09-16** — [Revision optimal cache and complete internal backend and embedding routes](2026-09-16-revision-optimal-cache-and-complete-internal-control-routes.md)
- **2026-09-15** — [Core is TypeScript on a Node-compatible API, packaged with Bun](2026-09-15-core-is-typescript-node-compatible-api-packaged-with-bun.md)
- **2026-09-15** — [Sidecar control protocol is HTTP `/atomic/v1` + SSE with a stdout ready line](2026-09-15-sidecar-control-protocol-is-http-plus-sse.md) — superseded the same day, kept as record.
- **2026-09-15** — [Independent core owner and migration contracts](2026-09-15-independent-core-owner-and-migration-contracts.md) — supersedes shared-listener/parent-liveness design and qualifies the Node SEA fallback claim.
- **2026-09-15** — [Proxied downloads use a raw-socket HTTP client, not undici or agent overrides](2026-09-15-proxied-downloads-use-a-raw-socket-client.md)
- **2026-09-15** — [backend/ keeps one Rust-derived category function and explicit recheck outcomes](2026-09-15-backend-module-uses-one-category-function-and-explicit-outcomes.md)
- **2026-09-15** — [Serialize owner lifecycle and preserve serve flags](2026-09-15-serialize-owner-lifecycle-and-preserve-serve-flags.md)

- **2026-11-01** — [Read HF metadata at an immutable model revision](2026-11-01-pin-model-download-plans.md).
- [Strip a leading UTF-8 BOM when reading settings.json](2026-11-03-strip-utf8-bom-when-reading-settings-json.md)
- **2026-11-03** — [Keep failure diagnostics outside the wire contract](2026-11-03-keep-failure-diagnostics-outside-the-wire-contract.md).
- [Preserve filesystem cause on instance lock IO_ERRORs](2026-11-03-preserve-filesystem-cause-on-instance-lock-io-errors.md)
- [Gate superseded-load test readiness on cancellation](2026-11-04-gate-superseded-load-test-readiness.md)
- [Await download write streams and settle multi-file transfers](2026-11-04-await-download-write-streams-and-settle-multi-file-transfers.md)
- [Compare lock causes with native filesystem errors](2026-11-04-compare-lock-causes-with-native-filesystem-errors.md)
- [Keep CUDA runtime repair cancellable and coherent](2026-11-04-keep-cuda-runtime-repair-cancellable-and-coherent.md)
- [Scope binary failures to the engine release](2026-11-04-scope-binary-failures-to-the-engine-release.md)
- [Let a host keep its own report tags](2026-11-04-let-a-host-keep-its-own-report-tags.md)
- [Cancel superseded diffusion jobs before dropping their session](2026-11-05-cancel-superseded-diffusion-jobs.md)
- [Bound GPU probe and MLX binary lookup diagnostics](2026-11-05-bound-gpu-and-mlx-probe-diagnostics.md)
- [Tile the image VAE from above 768² on Vulkan](2026-11-05-tile-the-image-vae-earlier-on-vulkan.md)
- [List llama.cpp devices from the pack a load runs on](2026-11-05-list-devices-from-the-pack-a-load-runs-on.md)
- [Give mlx-server the llama.cpp answer cap](2026-11-05-give-mlx-the-llama-answer-cap.md)
- [Pin FastFlowLM build inputs before changing the server](2026-11-05-pin-fastflowlm-build-inputs.md)
- [Validate FastFlowLM installer plans before projection](2026-11-05-validate-fastflowlm-catalog-plans-in-clients.md)
- [Verify the local-only FLM executable before publishing an engine build](2026-11-05-probe-fastflowlm-before-engine-swap.md)

- [Build and verify the same local FastFlowLM model configuration](2026-11-05-build-local-flm-model-config.md)
- [Publish FastFlowLM compatibility and operation recovery on control protocol 2](2026-11-05-fastflowlm-control-wire.md)
- [Probe the selected FastFlowLM build as the runtime owner](2026-11-05-probe-fastflowlm-as-runtime-owner.md)

- [Pin FastFlowLM preparation to the measured owner and qualified recipe](2026-11-05-pin-fastflowlm-preparation.md)

- [Bind the Windows NPU driver to one device instance](2026-11-05-bind-the-windows-npu-driver-to-one-device.md)
- [Serialize FastFlowLM model changes and generation](2026-11-05-serialize-fastflowlm-model-changes-and-generation.md)
- [Reclaim dead-owner takeover mutexes immediately](2026-11-05-reclaim-dead-owner-takeover-mutex.md)
- [Tag sd.cpp install probe failures with finite diagnostic codes](2026-11-05-tag-sdcpp-install-probe-failures.md)

- [2026-11-06 — Release FLM maintenance after rollback to absence](2026-11-06-release-flm-maintenance-after-absent-rollback.md)

- [2026-11-06 — Separate runtime memory preparation from driver recipes](2026-11-06-separate-runtime-memlock.md)

- [2026-11-06 — Measure AMD APU shared memory separately from VRAM](2026-11-06-measure-amd-apu-shared-memory.md)

- [Manual FastFlowLM driver setup](2026-11-06-manual-npu-driver-setup.md) — display-only vendor/distro guidance; automatic runtime memlock retained.

- [Import the shipped FastFlowLM chat catalog with editorial recommendations](2026-11-06-import-upstream-flm-catalog.md)

- [Verify FLM content only during download](2026-11-06-verify-flm-content-only-on-download.md) — Keep payload SHA-256 in the installer and remove full-file reads from registry lookups and load preparation.

- [Measure Windows AMD UMA per adapter](2026-11-06-measure-windows-amd-uma.md)

- **2026-11-07** — [Share in-flight FastFlowLM hardware probes](2026-11-07-share-in-flight-fastflowlm-probes.md)

- **2026-11-07** — [Cover the Radeon architectures shipped by Windows llama.cpp](2026-11-07-cover-shipped-windows-rocm-architectures.md)

- **2026-11-07** — [Deliver the Windows ROCm runtime with upstream llama.cpp](2026-11-07-deliver-windows-rocm-runtime.md)

- [2026-11-07 — Reuse the public API after host key rotation](2026-11-07-reuse-public-api-with-host-keyring.md)
- [Tag GenieX host load failure modes with finite diagnostic codes](2026-11-05-bound-geniex-host-load-diagnostics.md)
- [Preserve error cause on llama.cpp engine update install failures](2026-11-06-preserve-cause-on-llamacpp-engine-install-errors.md)
- [Preserve error cause on staged engine-build install failures](2026-11-06-preserve-cause-on-staged-engine-install-errors.md)
- [Tag MLX install probe failures with finite diagnostic codes](2026-11-12-extend-bounded-diagnostics-to-mlx-install-probe.md)
- [Wrap model-claim filesystem failures as coded IO errors](2026-11-12-wrap-model-claim-filesystem-failures-as-coded-io-errors.md)
- [Tag Foundry Local host load failures at their source](2026-11-17-foundry-local-host-load-failures-get-finite-codes.md)
- [Re-establish a model claim whose directory vanished](2026-11-16-re-establish-a-model-claim-whose-directory-vanished.md)
- [Accept the app's client keys next to the server key](2026-11-12-accept-app-client-keys-next-to-the-server-key.md) — `PUT /atomic/v1/server/client-keys`: in-memory extra keys next to a non-empty `api_key`; keyring wins, keyless stays open
- [Downloads report the disk reason they already tag](2026-11-11-downloads-report-their-own-disk-reason.md)
- [Keep the stream failure that ended a download retry ladder](2026-11-16-downloads-keep-the-stream-failure-that-ended-a-retry-ladder.md)
- [A superseded download stands back before it publishes](2026-11-15-a-superseded-download-does-not-publish.md)
- [Refuse to replace a backend pack a session runs from](2026-11-12-refuse-replacing-in-use-backend-pack.md)
- [Browser stack frames keep their served asset path](2026-11-12-keep-browser-asset-paths-in-stack-frames.md)
- [Publishing a released instance lock writes nothing](2026-11-17-publishing-a-released-instance-lock-writes-nothing.md)
- [An audio shutdown refusal is not an engine crash](2026-11-12-audio-shutdown-refusal-is-not-a-crash.md)
- [Check MLX builds with the engine candidate workflow](2026-11-12-check-mlx-builds-with-the-engine-candidate.md) — `engine=mlx`: the fork's `vX.Y.Z`, conf's `mlxvlm-macos-arm64-<rev>` mirror; everything on macos-15, watched folders, folder live models
- [Spell the sd.cpp argv for the installed build](2026-11-13-spell-the-sd-cpp-argv-for-the-installed-build.md) — `--backend te=cpu,vae=cpu` and `--llm` everywhere; `--flash-attn`/`--conv-direct` from build 982, the deprecated pair before; no `-M`

- [2026-11-16 — Support the Strata CUDA catalog](2026-11-16-support-the-strata-cuda-catalog.md)
- [2026-11-16 — Expand the Strata Qwen3.8 quantization allowlist](2026-11-16-expand-the-strata-qwen38-quantization-allowlist.md)
- [2026-11-14 — Separate Strata acquisition, preparation and session ownership](2026-11-14-add-strata-contracts-and-isolated-runtime-bundles.md)
- [2026-11-16 — Fit Strata Qwen3.6 Auto to CUDA memory](2026-11-16-fit-strata-qwen36-auto-to-cuda-memory.md)
- [2026-11-16 — Estimate host memory for the Strata Qwen3.6 CUDA Q4 profile](2026-11-16-estimate-strata-qwen36-cuda-host-memory.md)
- [2026-11-16 — Treat the Strata CUDA Qwen3.6 Auto RAM estimate as launch advice](2026-11-16-strata-qwen36-cuda-auto-ram-advice.md)
- [2026-11-17 — Launch Windows Strata converters outside the staging directory](2026-11-17-launch-windows-strata-converters-outside-staging.md)
- [2026-11-18 — Initialize NumPy before watching stdin in Windows Strata converters](2026-11-18-initialize-numpy-before-windows-strata-stdin-watch.md)
- [2026-11-16 — Report confirmed Strata startup VRAM exhaustion](2026-11-16-report-strata-startup-vram-exhaustion.md)

- [Report optimal-backend cache write failures as core IO_ERROR with their cause](2026-11-18-optimal-backend-write-failures-are-core-io-errors.md)
- [2026-11-17 — Account for staged Strata sources in compatibility checks](2026-11-17-credit-strata-staging-in-preflight.md)
- [2026-11-19 — Reuse Strata engine profiles from the model catalog](2026-11-19-reuse-strata-profiles-from-the-model-catalog.md)
- [Select Strata releases compatible with the running core](2026-11-19-skip-incompatible-strata-releases.md)
- [Start Windows DeepSeek from existing Strata packs](2026-11-19-start-windows-deepseek-from-existing-strata-packs.md)
- [Retry Strata session health checks before unloading](2026-11-19-retry-strata-session-health-checks.md)
- [Resume a streamed chat completion by cursor instead of losing it](2026-11-23-resumable-chat-completion-runs.md) — `X-Atomic-Resumable: 1` → `X-Atomic-Run-Id` + `id:` per event; `POST /atomic/runs/{id}/events` (`after` / `Last-Event-ID`) and `/cancel`; 4 MiB per run, 16 runs, 10 min TTL, 60 min unfollowed
- [2026-11-23 — Compact overflowing chat history on every engine](2026-11-23-compact-overflowing-chat-history-on-every-engine.md)
- [2026-11-23 — Map every engine's context overflow to one error](2026-11-23-map-every-engines-context-overflow-to-one-error.md)
- [2026-11-23 — Default every engine to the largest window that fits](2026-11-23-default-every-engine-to-the-largest-window-that-fits.md)
- [2026-12-01 — Import local LoRA weights into Core storage](2026-12-01-import-local-lora-weights.md)
- [2026-12-01 — Compare sd.cpp memory refusals on one Mac](2026-12-01-compare-sdcpp-memory-on-one-mac.md)
- [Resolve a minor-less family id when an engine update targets only a variant](2026-11-20-engine-update-resolves-family-backend-ids.md)
- [Code Strata process-journal root failures as IO errors](2026-11-20-code-strata-journal-root-failures.md)
- [Preserve the filesystem cause on settings write IO_ERRORs](2026-11-21-preserve-filesystem-cause-on-settings-write-errors.md)
- [Refuse a duplicate direct backend install](2026-11-22-refuse-a-duplicate-direct-backend-install.md)
- **2026-11-22** — [Preserve the launch-check failure on refused backend installs](2026-11-22-preserve-launch-check-cause-on-backend-install-errors.md) — a refused install's wrapper keeps the check's error as its `cause`, so `backend install` is no longer reported as `unknown`.
- [Spawn refusals are reported as core errors](2026-11-25-spawn-refusals-are-reported-as-core-errors.md)
- [Refuse an unknown backend provider at the control route](2026-11-26-unknown-backend-provider-is-refused.md)
- [Refuse a missing drafter model file as MODEL_FILE_NOT_FOUND](2026-11-27-drafter-requests-refuse-a-missing-model-file.md)
- [Let a vanished donor DLL fall through to the next CUDA runtime source](2026-11-29-a-vanished-donor-dll-falls-through-to-the-next-cuda-runtime-source.md)
- [2026-12-02 — Preserve the spawn error cause on LiteRT-LM host probe failures](2026-12-02-preserve-host-spawn-cause-on-litert-lm-probe-errors.md)
- [Recover regenerated Python caches in installed Strata bundles](2026-12-02-recover-regenerated-strata-python-caches.md)
- [Wait for MLX model readiness before exposing a session](2026-12-10-mlx-model-readiness.md)
- [Bundle Strata Qwen4 with its own compute and retain DeepSeek Control](2026-12-11-bundle-strata-qwen4-with-deepseek-control.md)
- [Read a versioned Strata build manifest](2026-12-11-read-the-versioned-strata-feed.md)
- **2026-12-11** — [Install Strata from official release assets](2026-12-11-install-strata-from-official-release-assets.md)
- [Install Strata Windows and Linux CUDA 13 from upstream](2026-12-11-install-strata-x64-cuda-from-upstream.md)
- **2026-12-11** — [Disable the upstream host prompt cache for qwen4exp](2026-12-11-disable-qwen4exp-host-prompt-cache.md)
- **2026-12-14** — [Run DeepSeek V4.1 in a second Atomic Engine worker](2026-12-14-maya-ds4.md)
- **2026-12-15** — [Refresh additional Atomic Engine weights from the existing manifest](2026-12-15-atomic-engine-extra-quants.md)
- **2026-12-15** — [Skip repeat weight hashing on Atomic Engine loads](2026-12-15-atomic-engine-weight-checks.md)
- **2026-12-16** — [Launch marked RTX Spark installs with NVIDIA recipes](2026-12-16-rtx-spark.md)
- **2026-12-17** — [Identify RTX Spark independently of Windows-visible RAM](2026-12-17-rtx-spark-memory.md)
- **2026-12-18** — [Share a pinned DFlash2 draft within each CUDA build](2026-12-18-qwen4-auto3-dflash2.md)
- [Preserve the spawn error cause when the engine child never starts](2026-12-27-preserve-spawn-cause-on-engine-start-failures.md)
