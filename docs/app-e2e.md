# Running the Tauri app against this core (app-e2e)

Goal: prove the app-owned core and the independent CLI core each preserve their own state and lifecycle (PLAN.md §5.1, "App-E2E").

## Prerequisites

- `../Atomic-Chat` checked out next to this repo, `make dev` run once there.
- This repo built: `npm run build && npm run build:bin`.
- Bun on PATH (source mode only).

## Modes

| Mode | How the app finds the core | Use |
| --- | --- | --- |
| Binary | `resources/bin/atomic-chat-app-core` (after `yarn download:core` in the app) | release-like runs |
| Source | `ATOMIC_CORE_CMD="bun run ../atomic-chat-core/src/app-daemon.ts" yarn dev` in the app | launcher only; app appends `daemon` and arguments |

The app has no ownership flags any more: since stage 6 the core owns every desktop runtime and the
public server unconditionally, and an old `atomic_core` object in the app's `settings.json` is read and
ignored. Scenarios 6 and 12 below describe the flag round-trip as it was planned for stages 3–5.

## Scenarios (each maps to an exit criterion in PLAN.md §4)

1. **Namespace isolation** — app and CLI simultaneously have different PID, lock, models, backends,
   credentials and state files. CLI `--data-folder` equal to the canonical app folder fails; its default
   lives in `<system data>/atomic-chat-cli/data`. No old files are moved or copied.
2. **argv parity** — same inputs produce equivalent backend argv after explicit dynamic-field normalization
   (PLAN.md §5.1); test the intentional CLI detach-on-Ctrl+C change separately.
3. **UI load → sessions** — load a model in the app UI; `GET /atomic/v1/sessions` matches what
   `model-factory.ts` resolved (port, api_key).
4. **auto-increase-ctx** — overflow the context from the proxy path and from the agent path; both recover.
5. **Backend install** — install/update/"find optimal" from the UI; progress and completion events reach the UI.
   Since stage 10c (ADR 2026-09-27) the app asks the core what fits: `tests/e2e/desktop/backend-recommendation.spec.ts` checks next to the running app that `GET /hardware/override` stays `null`, `GET /hardware/info` is the core's own probe, and `POST /backends/llamacpp-upstream/{catalog,updates,recommendation}` name the newer build the mirror publishes.
6. **Flag round-trip** — transfer `atomic_core.runtime` off → llamacpp-upstream → off with no active conflicting
   operation, unload, revision acknowledgment and settings preservation. Reject unsupported flag combinations.
7. **External clients** — Codex (`/responses`), Claude Code (`/messages`), OpenCode (`/chat/completions`) against `:1337`.
8. **Independent startup** — app and CLI in either order start separate owners. A model loaded in one
   does not appear in the other. Shutting down one leaves the other's PID, lock and model untouched.
9. **App exit and CLI persistence** — hiding the app to the tray leaves its models serving; full exit
   unloads them and releases its lock. A crashed app owner expires after its registration; restart does
   not attach to an old version or kill a process without proven start identity. CLI survives command exit
   until explicit `shutdown`; an idle old daemon upgrades, but active clients prevent replacement.
10. **Independent listeners** — stop/start or change public host/port while control, sessions and SSE remain
    reachable. A failed legacy/core public-server transfer restores the previous owner or reports stopped.
11. **Recovery** — kill the owner, invalidate old sessions, reconnect through one replacement owner; exercise
    stale locks, PID reuse, missing process-journal entry, replay overflow and cursor from a previous instance.
12. **Settings** — app legacy/core handover preserves app settings and ChatGPT account across core →
    legacy → core; concurrent CLI edits remain isolated in the CLI scope. No cross-scope downgrade merge.
13. **All session consumers** — models, metrics, embeddings, Responses and context retries resolve core sessions;
    phase 4 also covers still-legacy TurboQuant/MLX and explicit FM capabilities, registration expiry and unload.
14. **Release/platform boundaries** — execute signed universal artifact on macOS arm64/x64, validate Windows
    running-binary update refusal and preserve required iOS/Android builds when desktop legacy is removed.
15. **Stage 4 review regressions** — race two flag changes against login and start/stop; fail the settings
    write after listener transfer, then fail the reverse transfer; lose the response to `/server/stop`.
    Never show a guessed running state or open a second listener. Kill the core while `:1337` serves,
    observe a new generation and the actual fallback port in Launch, then repeat after explicit stop,
    tray close and full exit. Restart the app while its previous registration remains live.
16. **CLI lease and cloud destination** — run long `serve`/login commands while attempting an upgrade;
    exercise idle 0.1 and active 0.2+ daemons. With `--data-folder=A` and
    `ATOMIC_CORE_DATA_FOLDER=B`, refuse app-folder aliases. Delay/fail each credentials/settings
    write and restart between writes while an HTTP receiver checks that a key never reaches the URL
    of a different provider configuration.
17. **Logs** (`add-unified-logs`, not a PLAN.md §4 stage) — load a model in the app; the engine's lines
    (`starting llama-server for <provider>/<model>: …`, its stdout/stderr) show up in the Logs window
    labelled as coming from Core, alongside the app's own `[app]` lines; exporting from that window
    produces a file whose lines carry both `[app]` and `[core]` tags. The core side this depends on is done
    and e2e-tested against the compiled binary (`test/e2e/app-core-log.test.ts`: `core.log` gets the engine
    start line and its stdout/stderr under `engine:<provider>/<model>`, everything headed
    `[YYYY-MM-DD][HH:MM:SS][target][LEVEL]` in UTC). The Logs window and the export are the app's own
    `app.log` + `core.log` merge, specified in `../atomic-chat-spec/openspec/changes/add-unified-logs/specs/app-logs/spec.md`; as of this writing the app repo has not implemented or driven this scenario yet, so there
    is no app-side evidence to cite here.

These are target scenarios, not claims of implemented coverage. Record evidence/grade before each phase exit.

## Diffusion owner shutdown acceptance (2026-11-05)

With an isolated desktop profile and the matching app-core binary, start a long image or video
generation and wait until the UI shows sampling progress. Fully quit the application. Confirm the
owner and `sd-server` processes exit and their child journal is empty; the loopback test Sentry sink
must receive no `ENGINE_CRASHED` report for the intentional stop. Repeat with a source image whose
read is held while the model is replaced or unloaded: no job may run on the replacement model, and
the UI must show the existing cancellation outcome. A real native engine crash must still surface.

The core-side regression is automated in `src/diffusion/{jobs,service}.test.ts`; explicit owner
shutdown is also driven through the compiled binary in `test/e2e/diffusion.test.ts`. This desktop
acceptance scenario is not claimed as executed by those tests.

## GPU/MLX diagnostic acceptance (2026-11-05)

On an isolated desktop profile with a loopback Sentry sink and consent enabled, use the fixture
device probe to time out, exit nonzero, and exit successfully without a device-list header. Confirm
the existing API error remains visible and `operation_detail` distinguishes these outcomes; the
timeout must not acquire the signal used to stop the probe. With an MLX model registered, repeat
missing explicit, resolver-selected, and resources-directory executable lookups, then a lookup with no configured
binary. Confirm the existing install-engine message remains visible and the finite lookup-source
tag survives telemetry. Sentinel private paths/output must not appear in those tags. The runtime
unit/contract checks do not claim that this real-desktop acceptance has been executed.

## Stage 3 evidence (2026-09-16)

- `npm run verify` builds and drives the core binary on an isolated data folder. `test/e2e/owner.test.ts`
  covers 3b settings import/409/owner replacement, 3c local HTTPS manifest+archive via proxy,
  checksum/fallback/cancellation/SSE progress and revisioned optimal cache, and 3d embedding after
  a real child-process 501/reload. Windows adds a CUDA companion zip; shell-script backend tests
  are POSIX-only. The settings case caught an acknowledgement defect and now checks that the
  post-write revision stays `in_sync` across restart, then becomes stale after another edit.
- With the app-binary path supplied, `make test-core-live ATOMIC_CORE_BIN=/absolute/path/to/atomic-chat-app-core`
  in `../Atomic-Chat` drives the actual app supervisor and relay: startup without a call, crash
  recovery, three-restart ceiling, snapshot before SSE deltas and replacement generation.
- Existing extension tests exercise ownership routing and event translations with mocked Tauri IPC.
  They are not desktop end-to-end tests.

There is **no implemented desktop-UI runner** at `test/app-e2e/` and no `make test-app-e2e` target in
the app today. Do not treat `npm run test:app-e2e` (zero cases) as a passing gate. Before stage 4,
the still-missing acceptance tests must launch an app with an isolated data/config root and assert
actual UI state for load/session resolution, off→on→off and rollback, backend install/update/optimal
with progress/error/cancel, embedding/RAG, and snapshot recovery after an owner crash. A deterministic
desktop driver would need a separately approved test dependency or runner; AutoQA's model-driven
computer tests are not a deterministic CI substitute.

That was true on 2026-09-16. A desktop-UI runner exists since 2026-09-18 — see the last section.

## Stage 4 isolation evidence (2026-09-17)

- The compiled-binary `test/e2e/scopes.test.ts` starts the dedicated app and CLI owners simultaneously,
  verifies separate PID/lock/model inventory/key/state, refuses the app path, and exercises idle-versus-active
  CLI daemon upgrade. Unit tests cover Windows/Linux/macOS path rules, nested symlinks and Windows case aliases.
- `make test-core-live` exercises the real app binary's crash recovery, full-exit shutdown/lock
  release and termination after an app registration disappears without a shutdown request. Focused
  live cases also verify old-version replacement and refusal to stop a PID with unknown identity;
  `core::server::ownership` covers publish-before-listen, failed-start rollback and an existing listener.
- These are process and protocol tests, not proof that hiding the real Tauri window keeps models running or
  that Codex/Claude Code/OpenCode and the ChatGPT account work in a launched UI. Those checks remain manual.
- Stage 4 review-fix adds unit coverage for lost stop replies and unknown listener status, CLI command
  heartbeat/upgrade protection, and a cloud key bound to the canonical provider configuration.
  The compiled-binary e2e suite and app supervisor live suite pass, but there is still no deterministic
  desktop-UI runner: Launch fallback-port display, real Tauri start/stop/flag races, tray behaviour,
  and live-cloud/agent flows remain unverified rather than being inferred from these lower layers.


## Desktop UI runner (2026-09-18)

The app has a deterministic desktop-UI runner: `make build-app-e2e` and `make test-app-e2e` in
`../Atomic-Chat` (macOS arm64, outside `make verify`). It launches the real app, built with a WebDriver
server behind a cargo feature, on a temporary profile with `ATOMIC_CORE_CMD` pointing at a binary from
this repo's `dist/bin`, and drives the window with the plain `webdriverio` client. The backend is this
repo's `test/helpers/fake-backend-pack.ts`, imported from the sibling checkout and installed as
`b99999/macos-arm64`: the app's upstream extension silently downloads any backend newer than the
configured one, and the fake has to be the newest. Teardown uses `reapJournalledChildren` from
`test/helpers/compiled-core.ts`. The design and its isolation rules are recorded in the app's ADR
`docs/decisions/2026-09-18-drive-the-desktop-ui-through-an-embedded-webdriver-on-an-isolated-profile.md`.

What it proves of the scenarios above:

- **3. UI load → sessions** — a model picked in the UI is loaded through the core; the session the
  webview resolves (`resolve_local_session`: pid, port, api_key) equals the entry in
  `GET /atomic/v1/sessions`; the journalled child is the fixture backend; the streamed reply is rendered
  and persisted, and the thread rehydrates after a full restart of the app and the core.
- A backend that exits while loading reaches the conversation as `[LLAMA_CPP_PROCESS_ERROR]` with the
  process's stderr, and leaves no session in the core and no process behind.
- **10. Independent listeners**, in part — the public API is closed until started in the UI, refuses a
  request without the key, lists the app's model and streams a completion to an outside HTTP client
  from a model the core loads on demand, and closes again when stopped. Changing host/port while
  control and SSE stay reachable is not covered.
- **11. Recovery**, in part — a SIGKILLed backend disappears from `/sessions`, the UI reports the crash
  and the app reloads the model by itself; a SIGKILLed owner is replaced by a new ready instance from the
  app's supervisor, its orphaned backend is reaped rather than adopted, and the next message loads the
  model under the new owner. Stale locks, PID reuse, replay overflow and the restart ceiling are not.
- Switching the local model in the UI leaves exactly one session and one backend process.
- **12. Settings**, UI → core direction — a provider setting (`fit`) switched in the app's UI reaches
  `atomic-core/settings.json` and the argv of the next backend, both sides still agree after a full restart,
  and switching it back raises the revision. Conflicts, downgrade and the CLI scope are not covered.
- **Cloud through the core** — a custom OpenAI-compatible provider created in the app's UI is mirrored to
  `GET /cloud/providers` without its key; a chat in the app reaches it through the public server, which that
  chat starts; an outside client of the public server naming the cloud model gets the reply while the provider
  receives its own key, which that client never had.
- **7. External clients**, configuration only — "Run" for Codex on the app's Integrations page starts the
  public server and writes `~/.codex/config.toml` (in a stand-in home) naming it and the running model,
  keeping the user's own settings. No real agent is run against `:1337`.
- A model stopped by hand from the provider's settings is unloaded in the core, stays down although it is
  still selected, and comes back with the next message.
- Relocating the app's data folder from Settings: the app restarts itself on the new folder and the thread,
  the model and the backend are found there. The app stops its core before copying the folder and leaves the core's
  runtime state behind (`instance.lock`, `control-token`, `processes.json`, `model-claims/`), so the core
  is serving the new folder within seconds. Until 2026-09-18 the lock was copied with a live pid — which
  this core never judges stale — and the new folder went unserved for about 40 s, until the previous core's
  registration of the vanished app lapsed.
- A model installed from the Hub (catalog, picks and file served by a local fixture) downloads through the
  app's own downloader, not the core's, and is then served by the core under the downloaded id. A
  cancelled download registers nothing.
- A backend installed from a release archive in the app's settings is what the core starts on the model's
  next load; a model already running keeps its backend. The core's download-and-verify install is reached from
  the UI as well: a release published on the test machine behind a loopback CONNECT proxy (the shape of
  `test/helpers/backend-install-e2e.ts`), found through the app's proxy setting, installed by
  `POST /backends/llamacpp-upstream/install` with that proxy, and started on the next load.
- **4d, the request inspector:** an outside client's streamed completion through the public server shows up
  on the app's open API page without a reload — `api:request` started/finished relayed to the webview — with
  its prompt and reply previews; a request without the key is counted as an error.
- **5, a second local provider:** with TurboQuant turned on in the app, one model is run under `llamacpp`
  and then under `llamacpp-upstream`, each from its own backend directory; `/sessions` names the provider
  and the previous process is gone. Scripted backends on both sides.
- **3d, embeddings:** a document attached in the app is embedded through `POST /models/…/embed` by an
  embedding session the core starts for it (`--embedding --pooling mean`), and a `retrieve` tool call made by
  the chat model embeds the query the same way and brings the document's words back. Scripted backends; the
  chat model's tool turn comes from `toolCall` in `test/helpers/fake-llama-server.ts`.
- **Tools over a core session:** an MCP tool called by the chat model, with and without the user's approval;
  and the app's agent loop, which borrows the chat model's session and drives the backend's raw `/completion`
  (`completionSteps` in `test/helpers/fake-llama-server.ts` scripts the model's steps).
- **4e, recovery of the public server:** the core is killed under a running public server; the app has the
  next generation listen on the same port with the same key and loads the served model again, and an outside
  client's streamed completion is answered.
- **5, MLX:** a model under the app's MLX provider is started by the core as an `mlx-server` session and
  answers a streamed chat; the server is `test/helpers/fake-sidecar-server.mjs`, which now streams.
- **5, Foundation Models:** offered by the app when `foundation-models-server --check` answers `available`,
  run by the core as a `foundation-models` session for a chat, and hidden when the answer is `notEligible`.
- An opt-in scenario (`make test-app-e2e-live`) runs the same chat against a real `llama-server` b10809 and
  Qwen3-0.6B: the core's argv starts it, readiness is recognised, a reply comes back, and a forced shutdown
  stops the child. With that binary `runtime_device` comes back empty — it prints no log lines by default,
  so there is nothing to parse a device from.
- **4. auto-increase-ctx**, chat path only — with the provider's `fit` off the core is given an explicit
  `--ctx-size`; a backend answering `exceed_context_size_error` below a threshold makes the app grow the
  window past it, the core replaces the process, and the reply arrives. The proxy and agent paths are not
  covered.

Everything else in the list — auto-increase-ctx, backend install/update with progress and cancel,
real external agents (Codex, Claude Code, OpenCode), tray behaviour — is still unverified at the UI
level. With `fit` on, which is how the app ships, there is no `--ctx-size` and no ladder: the app tells
the user the context is fitted to the device — and then, a defect in the app's thread route recorded
there as an expected failure, leaves the thread stuck in "Growing the Mind..." with sending disabled. `test/app-e2e/` in this repo stays empty: the runner lives with the app it launches.

## Regression B02: embedding-only model lookup

With only Nomic or another embedding model configured, start the public server from the app. Confirm `/v1/models` lists the embedding model and a valid embedding request returns 200. Request `qa-missing` at `/v1/embeddings`: require JSON 404 with `error.code = model_not_found`, naming the unknown model. Repeat with a chat model loaded; the error must be identical. Automated binary coverage is in `test/e2e/embedding.test.ts`; the desktop scenario still requires an app built with this core revision.

## Regressions B13 and B14: malformed requests to local models

With a chat model (Qwen2.5 0.5B or LFM2.5 2.6B) loaded and nomic-embed-text-v1.5 configured, start the public server from the app. Send `/v1/chat/completions` with `messages: [{"role": "not-a-real-role", "content": "Reply exactly VALIDATION_TEST."}]`: require JSON 400 with `error.param = messages[0].role` and `error.code = invalid_value`, and no reply from the model. Send `/v1/embeddings` with `input` `["test", 7]`, then `["alpha", 7, "omega"]`: require JSON 400 with `error.param = input`. A string, an array of strings, an array of token ids and an array of token id arrays must still return 200. Repeat both after stopping and starting the server. Automated binary coverage is in `test/e2e/public-server.test.ts` and `test/e2e/embedding.test.ts`; the desktop scenario still requires an app built with this core revision.

## Internal failure diagnostics (2026-11-03)

Target scenario for the core-v1 diagnostic contract: launch the app against the compiled app-core
with an isolated data folder, fake engines and a local fake Sentry ingest. With consent off, fail a
load and a background image job: the app must receive the same error code/message/details and no
report may reach ingest. Enable consent through the app, repeat each operation, and expect one
report per failure carrying core-v1/category/component/operation. Neither the HTTP error nor SSE
payloads may contain diagnostic or cause. Disable consent again and repeat; ingest stays unchanged.
The app's existing Rust live test `the_core_reports_errors_only_under_the_consent_the_app_gives_it`
checks the consent relay; `test/e2e/telemetry.test.ts` exercises fake ingest and engines from the
compiled binary. Neither alone proves this complete desktop scenario. Record the actual desktop
run separately; this scenario is not yet claimed as automated app coverage.

On 2026-11-03, `make test-core-live` in the sibling app passed all 19 tests on macOS arm64 against
this work's compiled app-core, including the consent relay test above. This is supervisor/relay
evidence, not a run of the full UI scenario with a failing background image job.

Two stock desktop scenarios initially failed on this macOS checkout. The debug app discovered a
manually fetched TurboQuant backend through its compile-time source-tree fallback. The image
scenario also seeded the legacy diffusion catalog, while the app used the unified catalog.

Both selected desktop cases passed in an isolated release-like fixture on 2026-11-03. The harness
kept the original error, retry and teardown assertions. It hid the unshipped backend from the app
process, used Skip setup when onboarding was present, and served the same scripted image model
through the unified catalog on loopback with pinned fixture revisions. The text engine failure
displayed `LLAMA_CPP_PROCESS_ERROR`, the engine's stderr and Retry, and left no session or child.
On image-engine death the app observed `OUT_OF_MEMORY`, then generated a picture on a fresh process.

A second, isolated e2e build exercised reporting consent. It had only a loopback desktop DSN at
build time and sent core envelopes to a separate fake-ingest project on loopback. In each fresh
profile WebDriver invoked the frontend's `set_telemetry_consent` command, observed the corresponding
`GET /telemetry` state through the live owner, and drove the same mid-picture engine death and retry.
The disabled case received zero core events. The enabled case received exactly one diffusion/job
warning with `diagnostic_version=core-v1` and `failure_reason=out_of_memory`; its envelope contained
neither the prompt nor the data-folder path. This is a manually exercised reporting build; the
stock e2e build intentionally compiles without a desktop DSN.

`test/app-e2e/telemetry.test.ts` now repeats the desktop consent and text-load wire checks
against the isolated Tauri driver. `ATOMIC_APP_E2E=1 npm run test:app-e2e` passed on macOS
arm64 with the reporting build and the Bun 1.4.4 core. Build and run instructions are in
`test/app-e2e/README.md`. The image failure/retry case above remains a separate desktop run.

## Splash desktop qualification

Use the paired core and app-core binaries and SDK at the same candidate version. Point
`ATOMIC_SPLASH_MANIFEST_URL` and `ATOMIC_MODEL_CATALOG_URL` at the local conf checkout.
On a supported Mac, exercise the Splash filter, a pinned existing GGUF variant, a separate MLX
variant, and one shared draft. Confirm the download manager reports transfer separately from core
verification. Reconnect during verification and confirm the operation resumes from its revision.
Load the variant, stream a reply, cancel it and send another reply. Switch to MLX and verify the
Splash process group exits before a second local GPU session begins. Restart offline and reopen
the original variant. From the original owner card, preview a removal, verify its dependencies,
and abort one maintenance decision before confirming a later one. Detaching a Splash binding
preserves the original files. The app-side acceptance run belongs to OpenSpec task 3.14.

## Strata direct installation qualification

On an Apple Silicon Mac with macOS 27.2 or newer or an x64 Windows or Linux PC with an NVIDIA
GPU and CUDA 13-compatible driver, run the app with Core and app-core from the same candidate build. Set `ATOMIC_STRATA_MANIFEST_URL` to a staging v2 manifest containing the
direct build and unchanged hosted records. Set `ATOMIC_MODEL_CATALOG_URL` to the staging catalog.

Open an existing DeepSeek chat using the hosted build. Install the direct Strata update in the
engine settings and verify the download finishes before the new build becomes active. Reopen
DeepSeek, generate a reply and restart the app. In a separate fresh profile install Qwen4 from
the Hub, wait for preparation and generate a reply. The previous build remains available on disk.

For the CUDA run, the staging catalog must include a Qwen4 descriptor for the selected Windows or
Linux CUDA 13 variant. The install should select the official GitHub archives and use the previous
platform-specific Control for DeepSeek: 0.1.59 on Windows and 0.1.59.1 on Linux.

To test only the package transition with the compiled app-core and no model weights, use
`ATOMIC_LIVE_STRATA_UPSTREAM=1 npx vitest run --project e2e test/e2e/strata-upstream-install.test.ts`.
