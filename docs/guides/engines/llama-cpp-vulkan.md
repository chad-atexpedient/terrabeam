# llama.cpp on Vulkan

The Vulkan engine is llama.cpp's Vulkan build, the same `llama-server` as the native build, compiled for Vulkan instead of
CUDA. It runs GGUF files. terrabeam ranks it on NVIDIA machines as an alternative to CUDA. On AMD and Intel GPUs the
native build already is the Vulkan build, so you use `--engine llama.cpp` there (see the native guide,
[llama-cpp.md](llama-cpp.md)).

## When terrabeam uses it

The Vulkan engine is ranked only on NVIDIA machines. Its rule-of-thumb score is 0.8, below CUDA llama.cpp (1.0), so `auto`
picks it only when CUDA cannot run the model or when a measurement shows it faster (see the bench note below).

| Condition | Result in `terrabeam engines <model>` |
|---|---|
| The machine's native build is already Vulkan (AMD, Intel) | `no`: `this machine's native build is already Vulkan (llama.cpp)` |
| No GPU of a kind terrabeam can use (no NVIDIA, no Vulkan GPU) | `no`: `no Vulkan GPU` |
| NVIDIA, but no Vulkan loader or only a software renderer | `no`: `no Vulkan loader (vulkaninfo)` |
| The model is a looped model | `no`: `the looped model needs the CUDA fork build` |
| No GGUF quant fits | `no`: `no GGUF quant fits` |
| NVIDIA, Vulkan loader with a real GPU, a quant fits | `runs`: `llama.cpp Vulkan build on NVIDIA (usually slower than CUDA)` |

A software renderer (`llvmpipe`) does not count as a GPU. terrabeam drops it both when it detects the hardware and when it
looks for a Vulkan GPU.

`--engine vulkan` on a machine where it cannot run gives `vulkan cannot run this model here: <reason>` and stops.

## Install / requirements

- A Vulkan loader and a driver that exposes an NVIDIA GPU to Vulkan. `vulkaninfo --summary` must list a `deviceName` that is
  not `llvmpipe`. Install your distribution's Vulkan tools package if `vulkaninfo` is missing.
- No separate llama.cpp install. terrabeam downloads the Vulkan release asset the first time it runs, from the same
  manifest-chosen release as the native build (default `ggml-org/llama.cpp` at `b13002`).
- Use your own build with `--llama-server <path>` or `TERRABEAM_LLAMA_SERVER`.

### Release assets

| Machine | Assets, in order (`<tag>` = the llama.cpp tag) |
|---|---|
| Linux x86_64 | `llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz`, then `llama-<tag>-bin-ubuntu-x64.tar.gz` (the CPU build) |
| Linux ARM64 | `llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz`, then `llama-<tag>-bin-ubuntu-arm64.tar.gz` |
| Windows x86_64 | `llama-<tag>-bin-win-vulkan-x64.zip`, then `llama-<tag>-bin-win-cpu-x64.zip` |

When a release lacks the first asset, terrabeam prints `terrabeam: <repo>@<tag> has no <asset>; using <fallback>`. The
fallback is the CPU build, so check that the engine line says what you expect.

## How terrabeam starts it

The command line is the same as the native build's (`llama-server -m <gguf> --jinja -c <ctx> --host 127.0.0.1 --port
<internal> --no-webui --alias <name> ...`, with the same flags for MTP, adapters, KV caches, long contexts and YaRN). The
differences:

- The binary is the Vulkan asset above. `-ot <pattern>=CPU` host tensors are passed, as for CUDA, because the Vulkan
  build counts as a GPU build.
- Log file: `<home>/logs/llama-server.log`. The native and Vulkan builds share this name, so a log from one is overwritten by
  the other on the next run.
- Engine line: `terrabeam: engine vulkan (llama.cpp Vulkan build on NVIDIA (usually slower than CUDA)), as asked` when forced.
- Readiness: `GET /health` on the internal port, up to 30 minutes. Failure messages are the llama.cpp ones.

## Options that matter

| Option | Effect |
|---|---|
| `--engine vulkan` | force this engine (alias `llama.cpp-vulkan`) |
| `--engine auto` | the default: the fastest that can run, measured first |
| `bench --engines llama.cpp,vulkan` | measure both and save the result in `engines.json` |
| `--llama-server <path>` | use another binary |
| `--quant`, `--ctx`, `--kv`, `--no-mtp`, `--cpu` | as for the native build |

## Commands

```sh
terrabeam engines unsloth/Qwen3-8B-GGUF                          # does vulkan run here, and why not
terrabeam run unsloth/Qwen3-8B-GGUF --engine vulkan --dry-run    # which engine and build, start nothing
terrabeam run unsloth/Qwen3-8B-GGUF --engine vulkan
terrabeam bench unsloth/Qwen3-8B-GGUF --engines llama.cpp,vulkan # measure both; auto then picks the faster
vulkaninfo --summary | grep deviceName                           # which devices Vulkan sees
```

## Debugging (for agents)

1. **Symptom:** `vulkan cannot run this model here: this machine's native build is already Vulkan (llama.cpp)`.
   **Check:** `terrabeam engines <model>`: the `llama.cpp` row says `Vulkan build, GGUF`.
   **Cause:** an AMD or Intel GPU. Its native build is Vulkan already.
   **Fix:** run with `--engine llama.cpp` (or no `--engine`).

2. **Symptom:** `vulkan cannot run this model here: no Vulkan loader (vulkaninfo)`.
   **Check:** `vulkaninfo --summary`. If it is missing, install the Vulkan tools. If it prints only `llvmpipe`, the driver is
   not loaded.
   **Cause:** no Vulkan loader or no GPU driver for it, even though CUDA is installed.
   **Fix:** install the Vulkan part of the NVIDIA driver package for your distribution, then run `vulkaninfo --summary`
   again.

3. **Symptom:** `vulkan cannot run this model here: no Vulkan GPU`.
   **Check:** `terrabeam engines` prints the hardware line.
   **Cause:** the machine has no NVIDIA GPU, and it is not an AMD or Intel Vulkan machine.
   **Fix:** nothing to do for this engine; use `--engine llama.cpp` or `--cpu`.

4. **Symptom:** `vulkan cannot run this model here: no GGUF quant fits` or `the looped model needs the CUDA fork build`.
   **Check:** `terrabeam engines <model>` and `--ctx`.
   **Fix:** a smaller `--quant` or `--ctx` for the first; for the second, use the default CUDA engine.

5. **Symptom:** `auto` picks `vulkan`, though CUDA is faster on this machine.
   **Check:** `cat <home>/engines.json` and look at the keys for this model. Only one engine measured.
   **Cause:** terrabeam ranks measured engines above unmeasured ones, even when the unmeasured one is faster. Benching only
   `vulkan` makes it win.
   **Fix:** bench both: `terrabeam bench <model> --engines llama.cpp,vulkan`. Then `terrabeam engines <model>` shows
   `[measured N tok/s]` for each.

6. **Symptom:** `terrabeam: <repo>@<tag> has no llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz; using llama-<tag>-bin-ubuntu-x64.tar.gz`.
   **Check:** the next lines in the log and `terrabeam engines` (no Vulkan build means the CPU build is in use).
   **Cause:** the release has no Vulkan asset for this platform. The CPU build cannot use the GPU.
   **Fix:** use a release that ships the Vulkan build, with `llama_cpp` in the manifest, or pass `--llama-server` with one.

7. **Symptom:** `vulkan exited (<status>) while loading; see <home>/logs/llama-server.log`.
   **Check:** `tail -n 60 <home>/logs/llama-server.log`. Look for `out of memory` or device errors.
   **Cause:** the model does not fit in VRAM with the Vulkan allocator, or the driver failed.
   **Fix:** lower `--ctx`, pick a smaller `--quant`, or run `--engine llama.cpp` to compare with the CUDA build.

8. **Symptom:** `vulkan did not become ready in 30 min; see <home>/logs/llama-server.log`.
   **Check:** `curl http://127.0.0.1:<internal>/health` (find the port with `ss -ltnp | grep llama-server`).
   **Fix:** as for the native build: check memory, lower the context, retry with `--dry-run` first.

## Status

- **Measured in the README bench table:** llama.cpp Vulkan (Q8_0) on an RTX A2000 12 GB, Qwen3-0.6B: 1,659 turn tok/s,
  against 2,109 for CUDA llama.cpp on the same card.
- **No separate end-to-end test record** for this engine in the tested list. Treat the table row as the measurement.
