# llama.cpp (native build)

llama.cpp runs GGUF files and is terrabeam's default engine. `terrabeam run` downloads the llama.cpp release that matches
this machine (CUDA, Metal, CPU or Adreno OpenCL), starts `llama-server` on an internal port, and puts the proxy (engram,
memory, ledger) in front of it. It is the only engine that takes the manifest's LoRA adapters and MTP draft head, and it
has the TurboTerraKV caches (see [../turboterrakv.md](../turboterrakv.md)).

## When terrabeam uses it

llama.cpp is ranked for every machine. It is picked unless another engine that can run the model is faster by measurement
(`terrabeam bench`) or by the rule of thumb (CUDA llama.cpp scores 1.0; CPU scores 0.3).

| Case | Result in `terrabeam engines <model>` |
|---|---|
| The model has GGUF quants and one fits | `runs`, reason `<kind> build, GGUF`, where kind is `CUDA`, `Metal`, `Vulkan`, `Adreno OpenCL` or `CPU` |
| The model has no GGUF quants | `no`, reason `no GGUF quants` |
| No quant fits at the context asked | `no`, reason `<kind> build; no quant fits at <ctx> tokens` |

Force it with `--engine llama.cpp`. When it cannot run, the error is `llama.cpp cannot run this model here: <reason>`. If no
engine can run the model, `terrabeam run` stops with `no engine can run this model here`.

## Install / requirements

No install step: terrabeam downloads the release the first time it runs.

- The release comes from the manifest's `llama_repo` and `llama_cpp` keys (tablinum.json). With neither set, terrabeam
  uses `ggml-org/llama.cpp` at tag `b13002`.
- The archive goes to `<home>/downloads/`, unpacked to `<home>/llama.cpp/<asset name without .tar.gz or .zip>/`
  (other repos: `<home>/llama.cpp/<owner>--<repo>/`). Size and SHA-256 digest are checked when GitHub's API answers.
- Your own build: `--llama-server <path>` or `TERRABEAM_LLAMA_SERVER=<path>`. Nothing is downloaded then.
- NVIDIA needs a driver for the CUDA build terrabeam picks; the driver's CUDA version is read from the `nvidia-smi` header.

### Which release asset each machine gets

The first asset in each row is the one tried first. Later rows are fallbacks when a release lacks the first one.

| Machine | Assets, in order (`<tag>` = the llama.cpp tag) |
|---|---|
| Linux x86_64, NVIDIA driver CUDA 13.4 or newer | `llama-<tag>-bin-ubuntu-cuda-13.4-x64.tar.gz` (+ `cudart-llama-<tag>-bin-ubuntu-cuda-13.4-x64.tar.gz`), then 13.5, then 12.8, then `llama-<tag>-bin-ubuntu-x64.tar.gz` |
| Linux x86_64, NVIDIA CUDA 13.0 to 13.3 | CUDA 12.8, then 13.5, then the CPU build |
| Linux x86_64, older NVIDIA driver | CUDA 12.8, then the CPU build |
| Linux x86_64, AMD or Intel GPU (Vulkan) | `llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz`, then `llama-<tag>-bin-ubuntu-x64.tar.gz` |
| Linux ARM64, NVIDIA CUDA 13 | CUDA 13.5 arm64, then 13.4 arm64, then Vulkan arm64, then the arm64 CPU build |
| Linux ARM64, Snapdragon (KGSL) | `llama-<tag>-bin-linux-arm64-snapdragon.tar.gz`, then the ubuntu arm64 build |
| macOS Apple Silicon | `llama-<tag>-bin-macos-arm64.tar.gz` (Metal) |
| macOS Intel | `llama-<tag>-bin-macos-x64.tar.gz` |
| Windows x86_64, NVIDIA | `llama-<tag>-bin-win-cuda-13.4-x64.zip` (12.4 when the driver is older than 13.4), 13.5 when 13.0 or newer, then `llama-<tag>-bin-win-cpu-x64.zip` |
| Windows on ARM, Snapdragon | `llama-<tag>-bin-win-opencl-adreno-arm64.zip`, then the arm64 CPU build |

Use `terrabeam run <model> --dry-run` to see the exact asset list (`llama.cpp <tag> (<assets>)`).

## How terrabeam starts it

llama-server is started with its own process group, and its output goes to `<home>/logs/llama-server.log`.
`<home>` is `TERRABEAM_HOME`, else the OS cache dir plus `/terrabeam` (Linux: `~/.cache/terrabeam`).

Arguments, in this order:

```
llama-server -m <gguf> --jinja -c <ctx> --host 127.0.0.1 --port <internal> --no-webui --alias <model name>
  [--temp / --top-p / --top-k / --min-p / --presence-penalty / --repeat-penalty from the manifest's sampling]
  [-md <mtp file> -ngld 99 --spec-type draft-mtp --spec-draft-n-max <n>]   GPU only, unless --no-mtp
  [--lora-scaled <adapter>:<scale>]                                       with --adapter
  [-ot <pattern>=CPU,...]                                                 manifest host_tensors, GPU only
  [--mmproj <file>]                                                       unless --no-vision
  [KV cache flags; -fa on]                                                see ../turboterrakv.md
  [-np 1 --cache-ram <MiB>]                                               context above 262144 only
  [--slot-save-path <dir> -np 1]                                          with --kv-disk
  [--rope-scaling yarn --rope-scale <F> --yarn-orig-ctx <native>]         context past the native window
  <arguments after -->
```

- `<internal>` is a free port on 127.0.0.1 picked at start. Clients use `--host` and `--port` of `terrabeam run`
  (default 127.0.0.1:8080).
- On Linux terrabeam puts the llama-server directory first in `LD_LIBRARY_PATH`, so the CUDA runtime that ships with the
  release is found.
- `--cache-ram` is RAM in MiB / 4, clamped to 2048 to 32768. The stretch flags are skipped if you pass `--rope-scaling`.
- Readiness: `GET /health` on the internal port every 500 ms (2 s timeout), for up to 30 minutes.
- Launch line: `terrabeam: starting llama-server (<quant>[ + MTP draft]), log <path>`.

## Options that matter

| Option | Effect |
|---|---|
| `--quant <name>` | the GGUF quant to run (default: the best that fits) |
| `--ctx <n>` | context in tokens; `128K`, `2M`, or `max` (the model's longest). Past the native window the manifest's stretch is used |
| `--kv <type>` | KV cache type: `f16`, `q8_0`, `q4_0`, or a TurboQuant type; `K:V` for different halves |
| `--cpu` | ignore GPUs: the CPU build, and the quant is chosen for RAM |
| `--no-mtp` | do not use the MTP draft head |
| `--no-vision` | do not load the vision projector |
| `--adapter <name>` | a LoRA adapter from the manifest (llama.cpp only) |
| `--ssd` | let the model be larger than RAM; the weights stream from disk |
| `--kv-disk` | keep long conversations' caches on disk (`--kv-disk-gb`, `--kv-disk-min`) |

Above 262144 tokens terrabeam uses one slot (`-np 1`) and a host-RAM prompt cache. A manifest `stretch` (YaRN) applies only
past the native window (README: "Contexts past a model's native window").

## Commands

```sh
terrabeam run unsloth/Qwen3-8B-GGUF --dry-run              # show the engine, quant, build and context; start nothing
terrabeam engines unsloth/Qwen3-8B-GGUF                     # every engine, and why each one runs or not
terrabeam run unsloth/Qwen3-8B-GGUF --cpu --quant Q4_K_M    # CPU build
terrabeam run <model> --llama-server /opt/llama.cpp/build/bin/llama-server --ctx 128K -- -np 2
```

## Debugging (for agents)

Check the front port with `curl http://127.0.0.1:<port>/v1/models` (the proxy). For the internal llama-server, find its
port with `ss -ltnp | grep llama-server` (Linux) or `lsof -iTCP -sTCP:LISTEN -nP | grep llama` (macOS), then
`curl http://127.0.0.1:<internal>/health`.

1. **Symptom:** `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`.
   **Check:** `tail -n 60 <home>/logs/llama-server.log`. Look for `out of memory`, `failed to load model`, or
   `error while loading shared libraries`.
   **Cause:** the model does not fit, the file is bad, or the release needs a library the machine lacks.
   **Fix:** lower `--ctx`, pick a smaller `--quant`, or use `--cpu`. For a library error, run
   `ldd <dir>/llama-server | grep "not found"` and install the missing runtime, or use `--llama-server` with a matching build.

2. **Symptom:** `llama.cpp did not become ready in 30 min; see <home>/logs/llama-server.log`.
   **Check:** `curl http://127.0.0.1:<internal>/health` returns an error, and the log has no progress past the model load.
   **Cause:** the load is stuck (often a swap-heavy machine) or the server is running but its health endpoint never answers.
   **Fix:** check `free -h` and `nvidia-smi`; lower `--ctx` or pick a smaller quant. Run again with `--dry-run` first.

3. **Symptom:** `llama-server not found in <dir>`.
   **Check:** `ls <dir>`. The archive unpacked, but without a `llama-server` file.
   **Cause:** the release asset is not the server build, or the archive layout changed.
   **Fix:** delete `<dir>`, then run again, or give a known-good build with `--llama-server <path>`.

4. **Symptom:** `terrabeam: <repo>@<tag> has no <asset>; using <fallback>`. **Cause:** the release lacks this machine's exact build.
   Not an error. **Fix:** for a specific build, pass `--llama-server`.

5. **Symptom:** `terrabeam: warning: <model> declares a looped band but its manifest pins upstream llama.cpp ...`.
   **Fix:** set `llama_repo` in tablinum.json, or pass `--llama-server` with a build that has the loop runtime.

6. **Symptom:** `the <kv> KV cache needs a llama.cpp build with TurboQuant caches; ... has none (pass --llama-server, or set llama_repo in tablinum.json)`.
   **Check:** `<server> --help | grep tbq` prints nothing for this build.
   **Cause:** a TurboQuant `--kv` type was asked for, and the binary does not have it.
   **Fix:** use a build with those caches, or use `--kv q8_0`. Details in ../turboterrakv.md.

7. **Symptom:** `llama-server exited: <status>` printed while serving.
   **Check:** the llama-server log, the same as entry 1.
   **Cause:** the server process ended after it was ready. The message is the same for every engine, so it names
   llama-server even when another engine ran.
   **Fix:** read the log tail; restart with a smaller context if it was memory.

## Status

- **Tested end to end:** CUDA and CPU builds. The README bench table also has the Vulkan build (RTX A2000, Qwen3-0.6B, Q8_0).
- **No test record here:** Metal, Adreno and Windows builds.
