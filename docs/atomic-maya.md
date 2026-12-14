# Run DeepSeek V4.1 Flash 1214 with Atomic Engine

Use an x86-64 Linux or Windows host with an NVIDIA driver compatible with the
CUDA 13 archive. The archive must include both workers. Use a fresh data folder,
a trusted local build, actual GGUF files and a loopback port. This does not publish
a release, modify the desktop app or require a catalog update.

Use [the two-worker build](https://github.com/AtomicBot-ai/atomic-engine/blob/45e0fafe25bfb38ef098a42b4a8f626101a999d2/tools/maya/README.md)
from the `atomic-v0.1.66-r6` source revision or a compatible later archive.
Linux validation covered [AD-MXFP4](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/AD-MXFP4)
and [GSQ-RCO IQ1_M and IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF).
Choose one variant. IQ1_M has about 231.5 GB of shards and IQ2_XXS about 249 GB.
The draft and projector together add about 9.5 GB. Windows qualification covered
installation, CUDA libraries and image decoding without the model weights.

## Stage a build

Keep all numbered shards together. Put optional DSpark, BF16 vision and external
Engram GGUFs beside the first shard. On Linux, set the shell variables to absolute
paths and choose a unique model ID. Use the architecture built into the archive
for the test GPU. The example uses an RTX 5090. Run the staging command from
the Core repository with Bun installed. Set `CORE` to the compiled CLI, `ARCHIVE`
to the local engine archive, `FIRST_SHARD` to the first numbered GGUF and
`MODEL_REPO` to the source repository ID. The example also uses `PROJECTOR` and
`DRAFTER` for the two companion GGUF paths. Omit their arguments for text only.

```sh
export MODEL_ID=Lab/Flash-test
export DATA="$PWD/maya-test"
bun scripts/atomic-maya-local.ts --data "$DATA" --arch sm_120 \
  --archive "$ARCHIVE" --model "$FIRST_SHARD" --id "$MODEL_ID" --repo "$MODEL_REPO" \
  --mmproj "$PROJECTOR" --dspark "$DRAFTER"
export ATOMIC_ENGINE_MANIFEST_URL="file://$DATA/atomic-engine.json"
"$CORE" serve "$MODEL_ID" --provider atomic-engine --ctx-size 8192 \
  --host 127.0.0.1 --port 8080 --dspark --vision --timeout 1800 --data-folder "$DATA"
```

On Windows use the same arguments with the ZIP archive, `atomic-chat-core.exe` and
the `file:///` URL printed by the helper. In PowerShell, assign that URL to
`$env:ATOMIC_ENGINE_MANIFEST_URL` before starting the owner.

## Send a first request

In the same shell, check the selected model ID and send a short request.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2?\"}],\"reasoning_effort\":\"none\",\"max_tokens\":16}"
```

Look for the assistant's answer under `choices[0].message.content`. Stop this
owner with `"$CORE" shutdown --data-folder "$DATA"` when finished.

## How staging works

The helper writes a development release in a new directory, stages and probes the
archive through the installer, and registers the model by absolute path. It reads
the files for SHA-256 unless given `--pins pins.json` with trusted basename-to-hex
digests. The owner always checks the files against those pins on first load, even
with the helper's shortcut. Expect a full sequential read of the selected weights.
The readiness timeout applies to native startup after preparation. The compiled CLI
allows the load request to wait through a scan longer than five minutes. For progress
and DSpark counters, start `"$CORE" daemon --verbose --data-folder "$DATA" --control-port 0`
with the same manifest environment in a private terminal before running `serve`.
Keep the daemon handshake and control credentials private.

For text alone omit the companion arguments and flags. Repeat `--engram PATH` for
a shared table split across files. The helper accepts a missing tail of the numbered
set if the supplied Engram files replace it. Core checks the header counts, layer
tables and pack before starting the worker. To generate only the release quant row,
omit `--archive`, `--data` and `--arch`. Check the generated context, architecture,
pin order and features before adding the row to a release. A matching layout alone
does not qualify an untested quant.

## Check the running model

The following opt-in smoke test uses the CLI's public API on loopback. Run it with
the projector enabled. It checks a short greedy reply, SSE reasoning, an automatic
function call with a second turn, and inline PNG recognition. Only `auto` and
`none` tool choices are supported. The test asserts the 1214 prompt token count.
Check the owner's Maya and DSpark counters separately. A short sequence may accept
zero draft tokens. Unload or shut down before changing load flags.

```sh
ATOMIC_LIVE=1 ATOMIC_LIVE_MAYA_MODEL="$MODEL_ID" node --test test/live/atomic-maya.mjs
"$CORE" shutdown --data-folder "$DATA"
```

To repeat a single failed check pass `--test-name-pattern` before the file name.
If the download has companions one directory above the quant, hard-link those files
beside the first shard before staging, for example with `ln "$SOURCE" "$QUANT_DIR/"`
on a single Linux filesystem. The derived cache can be removed with the owner stopped. Do not remove the GGUFs.
See [the manifest and load contract](contracts.md#atomic-engine).

## Measure decode speed

Keep `data/expert-profile-ds4.bin` beside the worker when unpacking a CUDA archive.
Maya reads the bundled routing counts to place frequently used experts in VRAM
and to choose which weights to read ahead. Core runs with `--profile-readonly`.
The original GGUFs and the bundled counts stay unchanged.

For comparison, keep the same prompt, context, quant and DSpark setting. Record
startup and prompt time separately. After a warm-up, use a long response and
divide `1000 * generated` by `decode_ms` in the verbose owner log. Record actual
token counts and DSpark acceptance. Disk cache state can change across launches.

## Maya tuning

Set these options on `serve`, in the Atomic Engine provider settings, or in load
overrides. Use underscores for setting keys, for example `ssd_cache` for
`--ssd-cache`. Values are strings. Numeric load overrides also work. Clear a
saved field with an empty string. Unload the session before changing options.
An explicit option wins over the saved value. Qwen ignores saved Maya fields
and rejects Maya flags passed to a new load.

```sh
"$CORE" serve "$MODEL_ID" --provider atomic-engine --ctx-size 8192 \
  --dspark --vision --ssd-cache auto --ssd-policy lru --ssd-preload off \
  --timeout 1800 --data-folder "$DATA"
```

| Serve option | Behavior |
| --- | --- |
| `--ssd-cache auto\|off\|GB` | Cache whole experts in RAM. Auto sizes the cache from available RAM. A decimal number sets the budget in GB. Off restores OS caching. |
| `--ssd-policy lru\|lfu` | Evict the least recently or least frequently used experts. |
| `--ssd-preload on\|off` | Preload the cache at startup or fill it on demand. Preloading can add minutes on a slow SSD. |
| `--cpu-threads N` | Limit CPU workers. Zero enables automatic sizing. |
| `--prefill-chunk N` | Prompt tokens per chunk. Zero disables chunked prefill. |
| `--dspark-vram N` | Limit VRAM experts per draft block. Accepts one count or a comma-separated list. Maya validates counts against the draft. |
| `--dspark-conf F` | Minimum draft confidence from 0 to 1. |

Explicit DSpark tuning needs an enabled drafter. Saved draft options stay inactive
when DSpark is off. Blank settings leave the native defaults and inherited environment
unchanged. No options enable the expert store or lossy skipping by default.

### Experimental options that can change answers

| Serve option | Behavior |
| --- | --- |
| `--disk-skip-w F` | Skip low-weight experts missing from RAM during decode. |
| `--disk-skip-auto on\|off` | With a positive disk threshold, stop disk skipping after warm-up. |
| `--ram-skip-w F` | Skip low-weight experts outside VRAM even when present in RAM. |
| `--experts N` | Limit routing to the top N experts per token. This can change prompt processing as well as decode. |

Both skip thresholds are fractions from 0 to 1. Zero disables that threshold.
Clear the expert limit to restore normal routing. Measure task accuracy separately
before adopting any of these settings.
