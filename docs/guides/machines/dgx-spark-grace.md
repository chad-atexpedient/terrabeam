# NVIDIA DGX Spark (GB10) and Grace (Linux arm64)

On an NVIDIA DGX Spark (GB10) or a Grace system, terrabeam runs the CUDA 13 arm64 llama.cpp build. The GPU shares
system memory with the CPU, so there is no separate VRAM. terrabeam plans the model, the context and the KV cache against
one pool. This guide covers the NVIDIA side of Linux arm64. Jetson is in [jetson.md](jetson.md). Other arm64 Linux machines
are in [arm-cpu.md](arm-cpu.md).

## What terrabeam detects (how, and the exact line to look for)

terrabeam runs `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`. On a unified-memory
GPU, nvidia-smi prints `[N/A]` for memory. terrabeam then marks the GPU as unified: the name gets the suffix ` (unified)`,
and its size comes from system RAM. A discrete GPU in the same machine keeps its own numbers.

The CUDA version comes from the `CUDA Version:` text in the `nvidia-smi` header. If it is missing, terrabeam assumes 12.0.

The first stderr line of `terrabeam run` (or `terrabeam engines`) looks like this:

```
linux-aarch64 Cuda { cuda: (13, 0) }, NVIDIA GB10 (unified) <85% of RAM> GB RAM <RAM> GB
```

`(unified)` is the mark to look for. The `<85% of RAM>` figure is the total pool, not free memory. The
`Cuda { cuda: (13, 0) }` part is the driver's CUDA version.

If `nvidia-smi` does not run, the machine is `linux-aarch64 Cpu, no GPU`. See Debugging entry 1.

## Install (exact command)

```sh
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

`install.sh` chooses the `linux-aarch64` binary. The standard build needs glibc 2.38 or newer. On an older system it
installs the `-compat` build and prints `terrabeam: glibc <version>, using the compatible build`.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default. Each CUDA set includes a `cudart-` runtime archive.

| Driver CUDA | Preference order |
|---|---|
| 13.0 or newer | `llama-<tag>-bin-ubuntu-cuda-13.5-arm64.tar.gz`, `llama-<tag>-bin-ubuntu-cuda-13.4-arm64.tar.gz`, `llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz`, `llama-<tag>-bin-ubuntu-arm64.tar.gz` |
| older than 13.0 | `llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz`, `llama-<tag>-bin-ubuntu-arm64.tar.gz` |

The arm64 CUDA order is 13.5 first, then 13.4. There is no CUDA 12.8 arm64 build in the list. A driver older than 13.0
gets the Vulkan arm64 build, then the CPU build.

Engines that can rank (from `engine::rank`):

- **llama.cpp** (score 1.0, `CUDA build, GGUF`): always, when a GGUF quant fits the pool.
- **vulkan** (score 0.8, `llama.cpp Vulkan build on NVIDIA`): when `vulkaninfo` works. llama.cpp wins unless a benchmark
  says otherwise.
- **vLLM** and **SGLang**: when installed (`terrabeam engines install vllm` or `sglang`), the Hugging Face weights are
  named, and the weights plus the context fit the free pool. They need a GPU of compute capability 7.0 or newer.

`terrabeam engines <model>` lists the reason for each row.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- The pool total is 85% of RAM. Free is 85% of `MemAvailable` (read from `/proc/meminfo`).
- Budget = free pool x 95%, minus 1 GiB for the CUDA context and buffers.
- The fit note says `fitted to <N> GB free VRAM`. The word VRAM is used for the pool on this path.
- The whole model file counts against the pool. The KV cache comes from the same pool. Because the memory is shared, the
  manifest's `kv_host` (cache in system RAM) is not used on a unified GPU.
- `--ctx 32K`, `--ctx 2M` or `--ctx max` set the context. Without it, the longest context that fits is chosen.
- `--ssd` is for a model larger than the free RAM. Because no part of the model is on a separate GPU, the disk note appears
  when the model is larger than 90% of `MemAvailable`.
- `--kv-disk` keeps conversation caches on disk (llama.cpp only). `--kv` takes llama.cpp cache types; see
  [../turboterrakv.md](../turboterrakv.md) for TurboQuant caches.

## Commands (3-6 example commands)

```sh
terrabeam engines                                          # the GB10 line, then the engines and their reasons
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv   # the [N/A] values terrabeam reads
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run     # plan: engine, quant, assets, context
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --ctx 64K     # run with a fixed context
terrabeam run unsloth/Qwen3-8B-GGUF --engine llama.cpp     # force llama.cpp over vLLM or SGLang
```

## Debugging (for agents)

**1. `linux-aarch64 Cpu, no GPU` on a DGX Spark or Grace.**
- Check: `nvidia-smi`, and `echo "$CUDA_VISIBLE_DEVICES"`.
- Cause: `nvidia-smi` does not run, or `CUDA_VISIBLE_DEVICES` is empty (which hides every GPU).
- Fix: fix the driver install, or unset the variable. The CPU build is correct only when no GPU is wanted.

**2. The GPU is not marked `(unified)`, and its size is the card's own memory.**
- Check: the `nvidia-smi --query-gpu` output. A unified GPU prints `[N/A]` for memory.
- Cause: a discrete card is the one detected first (the line lists it), or the driver reports memory for this GPU.
- Fix: nothing if the card is discrete. On a GB10, if memory is reported, terrabeam uses it; report the output.

**3. The fit note shows a smaller free figure than expected.**
- Check: `grep -E 'MemTotal|MemAvailable' /proc/meminfo`. The pool uses `MemAvailable`, not `MemTotal`.
- Cause: other programs use memory (for example a desktop, a training job or another model server). The budget is read once
  at start.
- Fix: stop the other programs, then run again. Lower `--ctx` if it is still short.

**4. The Vulkan build is fetched instead of CUDA.**
- Check: `nvidia-smi | grep "CUDA Version"` and `terrabeam run <model> --dry-run` (the `llama.cpp` line).
- Cause: the driver's CUDA version is older than 13.0. The arm64 CUDA builds need 13.0 or newer.
- Fix: update the driver. Until then the Vulkan build is used, and it runs on the GPU only if Vulkan works there.

**5. `terrabeam: <repo>@<tag> has no llama-<tag>-bin-ubuntu-cuda-13.5-arm64.tar.gz; using llama-<tag>-bin-ubuntu-cuda-13.4-arm64.tar.gz`.**
- Check: the line. Then `ls $TERRABEAM_HOME/llama.cpp/` (default on Linux: `~/.cache/terrabeam/llama.cpp`).
- Cause: the release has no 13.5 arm64 build. The 13.4 build is the next set.
- Fix: none needed. Pin `llama_cpp` in the manifest if you need one release.

**6. `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`.**
- Check: `tail -n 60 ~/.cache/terrabeam/logs/llama-server.log`. Look for memory errors.
- Cause: the pool was short when llama-server loaded, because other programs took memory after the budget was read.
- Fix: a smaller `--ctx`, a smaller `--quant`, and close other programs.

**7. `terrabeam engines` ranks vLLM or SGLang first, and the answer is slow or fails to start.**
- Check: `terrabeam engines <model>` (the `measured` figures and the reasons). Then the log named on the `starting <engine>` line.
- Cause: vLLM and SGLang are ranked from their weights size, not from a benchmark, until `terrabeam bench` runs.
- Fix: `terrabeam run <model> --engine llama.cpp` to choose llama.cpp, or `terrabeam bench <model> --hf-repo <repo>` to measure.

**8. `terrabeam: <quant> needs X GB outside VRAM and Y GB of RAM is free: llama.cpp reads the other Z GB from the <disk> as it runs`.**
- Check: the numbers. On a unified GPU, the whole model counts as RAM.
- Cause: the model is larger than 90% of `MemAvailable`, so the file is read from disk as it runs.
- Fix: a smaller quant (`--quant`), or accept the slower run if the model is meant to be this large.

## Status

- Not run on real hardware: DGX Spark (GB10) or Grace. This is listed as not yet run.
- Built and tested in CI: Linux arm64 (`ubuntu-24.04-arm` runners) runs `cargo test` and builds the release. Those runners
  have no GB10 GPU, so the CUDA path is not exercised there.
- No speed number is claimed for DGX Spark or Grace.
