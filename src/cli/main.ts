/**
 * CLI dispatcher. `bin.ts` is the only file with side effects; everything here takes a `CliIo`, so
 * a test can run a command and read what it printed without spawning a process.
 *
 * Phase 1 ships `daemon`, `serve`, `models`, `server` and `shutdown` (PLAN.md §4); `launch` and the
 * rest land with their phases.
 */

import { AtomicCoreError } from '../contracts/index.js'
import { CORE_VERSION } from '../version.js'
import {
  daemonCommand,
  backendsCommand,
  hardwareCommand,
  hostStepCommand,
  modelsCommand,
  serveCommand,
  serverCommand,
  shutdownCommand,
  telemetryCommand,
} from './commands/index.js'
import { launchCommand } from './launch.js'
import { authCommand, providersCommand } from './cloud.js'
import type { CliIo } from './io.js'

export const USAGE = `atomic-chat-core ${CORE_VERSION}

Usage: atomic-chat-core <command> [options]

Commands:
  serve <model>   Load a model in the core and expose it over an OpenAI-compatible API
  models list     List the chat models installed in the CLI data folder
  server status   Report whether a local API server is reachable
  daemon          Run the core that owns this data folder (started for you by other commands)
  shutdown        Stop the core that owns this data folder
  launch <agent>  Start a model and launch a coding agent already wired to it
  providers       List, register or remove cloud providers the API server routes to
  auth chatgpt    Connect, inspect or disconnect a ChatGPT subscription
  telemetry       Show, or turn on or off, the core's anonymous crash and error reports
  hardware info   The machine as the core sees it: CPU flags, GPUs, drivers (--refresh, --json)
  backends        list | recommend | updates — what fits this machine, what the core recommends,
                  whether a newer build is published (--provider, --current, --force, --mode, --json)

Common options:
  --data-folder <path>   Data folder to work with (default: <system data>/atomic-chat-cli/data)
  -h, --help             Show this help
  -v, --version          Print the version

Serve compatibility options:
  --model-path <gguf>    Serve a GGUF directly; model id defaults to its filename
  --provider <id>        llamacpp-upstream (default), mlx, foundation-models or atomic-engine
  --resources-dir <dir>  Folder with the desktop app's sidecar servers (mlx-server, foundation-models-server)
  --bin <path>           Use this llama-server (or sidecar server) executable
  --port <port>          Public OpenAI API port (default: 6767; 0 = random)
  --mmproj <path>        Vision projector path
  --dspark               Enable the pinned DeepSeek drafter (atomic-engine)
  --vision               Require a pinned DeepSeek projector (atomic-engine)
  --ssd-cache <auto|off|GB>   Maya RAM cache for experts read from SSD
  --ssd-policy <lru|lfu>      Maya cache eviction policy
  --ssd-preload <on|off>      Preload the Maya cache at startup
  --cpu-threads <n>           Maya CPU thread limit (0 = auto)
  --prefill-chunk <n>         Maya prompt chunk size in tokens
  --dspark-vram <n[,n...]>   VRAM expert cap per DSpark block
  --dspark-conf <0..1>       Minimum DSpark draft confidence
  --disk-skip-w <0..1>       Maya experimental disk expert skipping (lossy)
  --disk-skip-auto <on|off>  Limit disk skipping to cold starts (lossy)
  --ram-skip-w <0..1>        Maya experimental non-VRAM expert skipping (lossy)
  --experts <n>              Maya experimental top-N routed experts (lossy)
  --embedding            Start in embedding mode
  --timeout <seconds>    Readiness timeout (default: 120)
  --n-gpu-layers <n>     GPU layers (-1 = all; default: -1)
  --ctx-size <tokens>    Context size (default: 32768)
  --fit                  Let llama.cpp choose context size for available memory
  --threads <n>          CPU inference threads (0 = auto)
  --api-key <key>        Require this key on the public API
  --standalone           Run a foreground owner in an explicit, separate --data-folder
  -d, --detach           Compatibility flag; the persistent owner is already detached
  --log <path>           Append llama.cpp stdout/stderr to a file
  -v, --verbose          Relay llama.cpp output while the model loads
  --json                 Print the result as JSON

Notes:
  The core keeps running when a command exits, so a model stays loaded between commands and
  Ctrl+C detaches instead of unloading. Stop it explicitly with \`atomic-chat-core shutdown\`.
`

export async function runCli(argv: string[], io: CliIo): Promise<number> {
  const command = argv[0]
  // Parse global flags only before the command. In particular, `serve -v` is verbose backend
  // output, not the top-level version flag.
  if (command === '--version' || command === '-v') {
    io.stdout(`${CORE_VERSION}\n`)
    return 0
  }
  if (command === '--help' || command === '-h' || !command) {
    io.stdout(USAGE)
    return command ? 0 : 2
  }

  const rest = argv.slice(1)
  try {
    switch (command) {
      case 'daemon':
        return await daemonCommand(rest, io)
      case 'serve':
        return await serveCommand(rest, io)
      case 'models':
        return await modelsCommand(rest, io)
      case 'server':
        return await serverCommand(rest, io)
      case 'launch':
        return await launchCommand(rest, io)
      case 'shutdown':
        return await shutdownCommand(rest, io)
      case 'providers':
        return await providersCommand(rest, io)
      case 'auth':
        return await authCommand(rest, io)
      case 'telemetry':
        return await telemetryCommand(rest, io)
      case 'hardware':
        return await hardwareCommand(rest, io)
      case 'backends':
        return await backendsCommand(rest, io)
      // Hidden from USAGE: the privileged helper the app runs under pkexec (design D3).
      case 'host-step':
        return await hostStepCommand(rest, io)
      // Hidden from USAGE: the per-model host core starts for Foundry Local (change add-foundry-local, D1).
      case 'foundry-host': {
        const { runFoundryHostMain } = await import('../runtime/foundry-local/foundry-host.js')
        return await runFoundryHostMain(rest, io)
      }
      // Hidden from USAGE: the per-model host core starts for LiteRT-LM (change add-litert-lm-runtime, D1).
      case 'litert-host': {
        const { runLiteRtHostMain } = await import('../runtime/litert-lm/litert-host.js')
        return await runLiteRtHostMain(rest, io)
      }
      // Hidden from USAGE: the per-model host core starts for GenieX (change add-geniex-runtime, D1).
      case 'geniex-host': {
        const { runGeniexHostMain } = await import('../runtime/geniex/geniex-host.js')
        return await runGeniexHostMain(rest, io)
      }
      default:
        io.stderr(`Unknown command: ${command}\n\n${USAGE}`)
        return 2
    }
  } catch (e) {
    io.stderr(`Error: ${describe(e)}\n`)
    return 1
  }
}

function describe(error: unknown): string {
  if (error instanceof AtomicCoreError) {
    return `${error.message}${error.details ? `\n  ${error.details}` : ''} [${error.code}]`
  }
  if (error instanceof Error) return error.message
  return String(error)
}
