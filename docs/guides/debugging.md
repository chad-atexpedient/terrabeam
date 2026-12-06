# Debugging terrabeam: playbook for agents

Use this when terrabeam fails to install, start, answer or remember. Work in order: collect facts, find the symptom,
check, then fix. Quote the exact message text when you report. For KV cache problems also read
[turboterrakv.md](turboterrakv.md). Use the machine guide and the engine guide for the hardware and runtime in question.

## 1. Collect the facts first

Save the output of each command. Do not change flags until you have it.

```sh
terrabeam run <model> --dry-run
terrabeam engines <model>
tail -n 100 ~/.cache/terrabeam/logs/llama-server.log
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
curl -i http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"ping"}]}'
```

| Fact | Where to get it |
|---|---|
| The machine | The first stderr line of `terrabeam run`: `terrabeam: <model> \| <os>-<arch> <accelerator>, <GPUs> RAM <n> GB` |
| The plan | `--dry-run` prints `engine:`, `model:`, `quant:`, `llama.cpp`, `engram:`, `memory:`, `harness:`, `context:`, and `ledger:` |
| Engine ranking | `terrabeam engines <model>`: `runs` or `no`, with the reason; `[measured N tok/s]` or `[rule of thumb ...]` |
| Logs | `$TERRABEAM_HOME/logs/`: `llama-server.log`, `vllm.log`, `sglang.log`, `xe-serve.log`, `<runtime>.log`, `custom.log` |
| Health | `GET /health` on the terrabeam port: `status`, `model`, `engram`, `tables`, `memory`, `harness`, `library_tool`, `ledger` |
| Per-answer facts | Response headers (use `curl -i`): see the list below |

`TERRABEAM_HOME` defaults to `~/.cache/terrabeam` on Linux, `~/Library/Caches/terrabeam` on macOS and
`%LOCALAPPDATA%\terrabeam` on Windows.

Response headers worth reading:

- `x-terrabeam-harness`: the serving setup, for example `tb1;inject=tablinum;k=3;tool=none;reasoning=keep`.
- `x-engram-sources`: the library passages the answer was given. Empty means none.
- `x-terrabeam-ledger`: what the session ledger indexed and retrieved. The value `error` means the ledger failed.
- `x-terrabeam-memory` (notes given), `x-terrabeam-window` (history sent), `x-terrabeam-restored`, and
  `x-terrabeam-library-dropped` (library passages removed for a personal question).

The startup lines of `terrabeam run` tell you what was chosen, in this order:

- `terrabeam: <model> | <machine>`: the machine line (above).
- `terrabeam: engine <name> (<reason>)`: the engine picked. `, as asked` is added when you forced it with `--engine`.
- `terrabeam: fitted to ...` or `terrabeam: <n> tokens of context do not fit ...`: the quant, context and cache (see TurboTerraKV).
- `terrabeam: starting llama-server (<quant>), log <path>`: the server command has started; the readiness wait follows.
- `terrabeam: ready at http://<host>:<port>/v1`: terrabeam is serving. The banner after it lists the engram, memory, library tool and harness.

## 2. Decision tree by symptom

### Will not install

- `xe-serve not installed`: run `terrabeam engines install xe-serve` (Intel Arc; needs the Level Zero packages).
- `engine not installed`: run `terrabeam engines install vllm` or `terrabeam engines install sglang`.
- `start <name> (<path>): install it, or give its command line with --engine-cmd`: install the runtime, or pass its command line.
- `--engine custom needs --engine-cmd "<command line>"`: `--engine custom` was given with no command.
- Check `terrabeam engines` first: it lists the installed runtimes and the other runtimes terrabeam can start.

### Download fails or checksum mismatch

- Progress lines name what is fetched: `terrabeam: fetching llama.cpp <repo>@<tag> (<assets>)`, and
  `terrabeam: <repo>@<tag> has no <asset>; using <fallback>` when the release lacks this machine's build.
- `llama-server not found in <dir>` means the archive did not contain the server. `<path> missing` means a local model path is wrong.
- Downloads are checked against SHA256 and resume when interrupted. Run the same command again first.
- If the same file fails again, read the message (it names the file), and report the file name and the full message. Do not delete files by hand unless the message names one.

### Engine exits while loading

- The message is `<engine> exited (<status>) while loading; see <log>`. A runtime command that runs after the server starts fails with `<command> failed (<status>); see <log>`.
- Read the end of that log: `tail -n 100 <log>`.
- If the log shows an allocation failure, go to "Out of memory". If it names a missing library, install it (see the engine guide). If it names the model file, re-download it.

### Never becomes ready

- The message is `<engine> did not become ready in <N> min; see <log>`.
- The limit is 30 minutes for local engines. Engines that run Hugging Face weights and custom command lines get 3 hours, since they download on first run.
- Check whether the log is still growing. If it is, wait. If it has stopped, stop terrabeam (section 3) and retry with a smaller `--ctx`.

### Port in use

- The message is `bind <host>:<port>`, followed by the OS error (Address already in use).
- Pick another port with `--port <n>` (run defaults to 8080, proxy to 8090). The engine's own port is chosen free by terrabeam, so this clash is with your own port.
- On Linux, find the owner with `ss -ltnp`.

### Wrong or empty answers

- Empty `x-engram-sources` means no library passages were used. Check the banner (`engram: off` means the library is off), the `--no-engram` flag, and `"engram": false` or `X-Engram: off` in the request.
- The line `terrabeam: note - this model was trained in harness <id>; running it as <id>` means the serving setup differs from training. Run with the trained setup, or accept the difference.
- Sums wrong on a long conversation: a 1- or 2-bit cache. See [turboterrakv.md](turboterrakv.md), entry 10.
- `terrabeam: the ledger failed on this request (answered without excerpts); please report it` with `x-terrabeam-ledger: error`: report it with the request size and the log.

### Slow

- Compare the engine's speed: `terrabeam engines <model>`. A `rule of thumb` figure is an estimate; run `terrabeam bench <model>` to measure (`--prompt-tokens` defaults to 4096, `--gen` to 256, `--repeats` to 3).
- Look for the RAM note at start: `... llama.cpp reads the other <n> GB from the <disk> as it runs`. A hard disk is "well under 1 token/s". NVMe or persistent memory is "slower than RAM".
- A long first prompt is read once and is slow by design. Later turns are fast when the prompt is cached. Use `--ledger-window` or `--kv-disk` for long conversations.

### Out of memory

- The messages are `<engine> exited (<status>) while loading; see <log>` at start, or `llama-server exited: <status>` while serving.
- Run `--dry-run` and read `quant:` and `context:`. The fit line at start shows what was planned.
- Fix in this order: smaller `--ctx`, lower-bit cache (`--kv tbq4_0`, then `tbq2_0`; see [turboterrakv.md](turboterrakv.md)), smaller `--quant`.

### Memory, library or ledger not working

- **Library off.** The banner says `engram: off`. `GET /engram/search?q=...` returns 404 `engram is off`. Causes: `--no-engram`, or a per-request `"engram": false` or `X-Engram: off`. Also `--tools library needs the library (it is off); not offered`.
- **Memory off.** Memory is off unless you turn it on: `--memory session` or `--memory long-term`. For `terrabeam proxy` to a remote server the message is `terrabeam: memory is OFF for this proxy: <upstream> is not on this machine or a private network`. `--allow-remote-memory` sends notes to that server, so use it only on purpose. Per request: `"memory": false` or `X-Memory: off`. Notes are JSONL under `~/.cache/terrabeam/memory/`; `GET /memory` lists them for a user (send `X-User-Id` to choose one).
- **Ledger off.** The ledger is off unless the manifest or `--ledger auto|tool|both` turns it on. It acts only on requests with at least `--ledger-min-chars` characters (8192 by default). Per request: `"ledger": false` or `X-Ledger: off`. The startup line `terrabeam: session ledger <mode> (k <n>, <retrievers>, requests from <n> chars, evidence <on|off>)` confirms it is on.

## 3. Stop processes safely

- Stop terrabeam with Ctrl-C, or send SIGTERM to its pid. It prints `terrabeam: stopping`, then stops the engine it started.
- llama-server is killed directly. Custom command lines, xe-serve, vLLM and SGLang run in their own process group, and terrabeam stops the whole group.
- Find the pid with `pgrep -a terrabeam` and kill that pid. Do not kill by a name pattern from a shell that contains the pattern.
- Use SIGKILL only when terrabeam hangs. It gives terrabeam no chance to stop the engine, so afterwards check `pgrep -a llama-server` (or the engine's name) and stop any leftover by its pid.
- A server you started yourself, such as one behind `terrabeam proxy`, is not terrabeam's to stop. Stop it with its own tools.

## 4. What to put in a bug report

- terrabeam's version and how it was installed (install script, cargo, or a build from source).
- The machine line, and the output of `terrabeam run <model> --dry-run` and `terrabeam engines <model>`.
- The exact command line you ran, with the model name and every flag.
- The exact error message, and the last 100 lines of the log it names.
- For an answer problem: the request size (characters or tokens), the response headers from `curl -i`, and whether the ledger, memory and library were on.
- The steps to reproduce, and what you expected.
- Leave out private text: memory notes and conversation logs can hold personal data. Describe the shape of the input instead.
