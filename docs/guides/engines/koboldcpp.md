# KoboldCpp

KoboldCpp is a single-binary GGUF server (LostRuins/koboldcpp) with its own API and an OpenAI-compatible endpoint.
terrabeam runs it as a preset: `terrabeam run <model> --engine koboldcpp` downloads the GGUF, starts `koboldcpp` on an
internal port, waits until it answers, and puts the engram, memory and ledger proxy in front of it. It serves the GGUF
quant that terrabeam picks for the machine.

Tested: KoboldCpp 1.126.1, CPU build.

## When terrabeam uses it

KoboldCpp is never chosen by `auto`. It runs only when you ask for it with `--engine koboldcpp`, or when you give its name to
`--engine-cmd`. `terrabeam engines <model>` lists it under "other runtimes", with one of these lines:

| Line | Meaning |
|---|---|
| `koboldcpp found (<path>): KoboldCpp, the GGUF` | the `koboldcpp` program is on PATH or in `<home>/engines/koboldcpp/bin` |
| `koboldcpp not installed (koboldcpp): KoboldCpp, the GGUF` | not found |

Use it when you already run KoboldCpp, want its features, or need a runtime that the native build does not cover.

## Install / requirements

- KoboldCpp itself. terrabeam does not install it: download a build from the project and make it available as `koboldcpp`
  on PATH, or place the file at `<home>/engines/koboldcpp/bin/koboldcpp`.
- The GGUF for the model (terrabeam downloads it, the same as for llama.cpp).
- terrabeam does not check KoboldCpp's version. The tested build is 1.126.1.

If the program is not found, terrabeam tries to start the bare name `koboldcpp` from PATH and fails with
`start koboldcpp (koboldcpp): install it, or give its command line with --engine-cmd`.

## How terrabeam starts it

Template (from `runtime.rs`):

```
koboldcpp --model {model} --host 127.0.0.1 --port {port} --contextsize {ctx} --gpulayers -1 --quiet
```

- `{model}` is the GGUF terrabeam downloaded. `{port}` is an internal port on 127.0.0.1 picked at start.
- `{ctx}` is the context that fits with an f16 KV cache on this machine (the GGUF runtimes get the f16 figure; TurboQuant
  caches are llama.cpp only). `--ctx` sets the ask.
- No environment variables are set. Leading `NAME=value` words in `--engine-cmd` are the only way to set them.
- Arguments after `--` are appended to the command line.
- Log: `<home>/logs/koboldcpp.log`. `<home>` is `TERRABEAM_HOME`, else `~/.cache/terrabeam` on Linux.
- Launch line: `terrabeam: starting koboldcpp: <path> <args>, log <path>`.
- Readiness: `GET /health`, then `GET /v1/models`, every 500 ms, 2 s timeout each, up to 180 minutes.
- Served name: none. The proxy forwards whatever `model` the client sends.
- The process group is stopped when terrabeam stops: SIGTERM, then SIGKILL after 20 seconds.
- `--kv` and `--kv-disk` do not reach KoboldCpp. `--kv-disk` prints `terrabeam: --kv-disk is a llama.cpp feature; koboldcpp
  keeps its caches itself`.

The engine line reads `terrabeam: engine custom (koboldcpp: KoboldCpp, the GGUF)`: every runtime runs as the `custom` engine
inside terrabeam. Its messages, start line and log file use the preset name (`koboldcpp exited ...`, `koboldcpp.log`).

## Options that matter

| Option | Effect |
|---|---|
| `--engine koboldcpp` | use the preset |
| `--engine-cmd "<line>"` | replace the preset's command line (keeps the preset name for the log file) |
| `--quant <name>` | which GGUF quant to download |
| `--ctx <n>` | the context asked; the runtime gets the f16-fitted figure |
| `--cpu` | choose the quant for RAM, as for llama.cpp |
| `-- <args>` | appended to the KoboldCpp command line |
| `--engine-model <name>` | the name every request's `model` is rewritten to (the preset has none by default) |

## Commands

```sh
terrabeam engines unsloth/Qwen3-8B-GGUF                          # shows koboldcpp under other runtimes
terrabeam run unsloth/Qwen3-8B-GGUF --engine koboldcpp --dry-run  # engine line only; the command is printed at start
terrabeam run unsloth/Qwen3-8B-GGUF --engine koboldcpp --quant Q4_K_M
terrabeam run <model> --engine-cmd "CUDA_VISIBLE_DEVICES=1 koboldcpp --model {model} --port {port} --contextsize {ctx}"
```

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models` (proxy). Internal port: `ss -ltnp | grep koboldcpp` (Linux), then
`curl http://127.0.0.1:<internal>/v1/models`. The command that started it is on the `terrabeam: starting koboldcpp:` line.

1. **Symptom:** `start koboldcpp (koboldcpp): install it, or give its command line with --engine-cmd`.
   **Check:** `which koboldcpp`; `ls <home>/engines/koboldcpp/bin/`.
   **Fix:** install KoboldCpp on PATH, or pass `--engine-cmd` with the full path to the binary.

2. **Symptom:** `koboldcpp exited (<status>) while loading; see <home>/logs/koboldcpp.log`.
   **Check:** `tail -n 80 <home>/logs/koboldcpp.log`.
   **Cause:** a flag the build does not know, a model that does not load, or out of memory.
   **Fix:** lower `--ctx`, or `--quant` to a smaller file. To drop a flag, use `--engine-cmd` with your own line.

3. **Symptom:** `koboldcpp did not become ready in 180 min; see <home>/logs/koboldcpp.log`.
   **Check:** the log is idle, or it names a port in use. `ss -ltnp` shows what holds the port.
   **Fix:** stop the run and try again with a smaller context. The 180 minutes is the limit for any preset.

4. **Symptom:** the GPU is not used, on a machine with a GPU build installed.
   **Check:** the log. The template always passes `--gpulayers -1`, and the run uses whichever `koboldcpp` is first on PATH.
   **Fix:** use `--engine-cmd` to set the command yourself (with a full path to the build and the flags it needs).

5. **Symptom:** `terrabeam: warning: --ctx <n> is past the <m> tokens <model> supports`.
   **Cause:** the requested context is past the manifest's window. The run continues as asked.
   **Fix:** a smaller `--ctx`, or `--ctx max`.

6. **Symptom:** the runtime rejects the `model` name a client sends.
   **Check:** the preset sets no served name, so the client's name is forwarded unchanged.
   **Fix:** pass `--engine-model <name>`; the proxy then rewrites every request's `model` to that name.

7. **Symptom:** an environment variable set in your shell does not reach KoboldCpp.
   **Cause:** the preset sets no environment. Only `NAME=value` words at the start of `--engine-cmd` are passed on.
   **Fix:** put the setting in the `--engine-cmd` line, as in the example above.

## Status

- **Tested end to end:** KoboldCpp 1.126.1, CPU build, through `--engine koboldcpp`.
- **Not tested:** CUDA, ROCm and Vulkan builds of KoboldCpp.
