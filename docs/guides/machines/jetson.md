# NVIDIA Jetson (Thor and Orin)

On a Jetson, the GPU shares system memory with the CPU, as on DGX Spark. terrabeam plans the model, the context and the
KV cache against one pool. Jetson Thor runs on CUDA 13, so it gets the CUDA 13 arm64 build. Jetson Orin runs on CUDA 12,
which has no prebuilt CUDA arm64 build in the release, so it gets the Vulkan arm64 build, then the CPU build. Related
guides: [dgx-spark-grace.md](dgx-spark-grace.md) (the same unified-memory design) and [arm-cpu.md](arm-cpu.md).

## What terrabeam detects (how, and the exact line to look for)

Order of detection:

1. `nvidia-smi` runs and prints a GPU. If it does, that result is used, and it is parsed as on DGX Spark (`(unified)` when
   memory is `[N/A]`).
2. Otherwise, if `/etc/nv_tegra_release` exists, the Jetson path is used. This is the path on JetPack 5 and older, where
   `nvidia-smi` is not present. terrabeam's own comment says this.

On the Jetson path:

- The model name comes from `/proc/device-tree/model`, with the trailing NUL bytes removed. If that file cannot be read,
  the name is `NVIDIA Jetson`.
- The CUDA version comes from `/usr/local/cuda/version.json` (`cuda.version`, for example `12.6.68` gives 12.6). If the file
  is missing, the version is 12.0.
- The GPU is named `<model> (unified)`, and its size is the shared pool.

The first stderr line of `terrabeam run` (or `terrabeam engines`) looks like this:

```
linux-aarch64 Cuda { cuda: (12, 6) }, <model from /proc/device-tree/model> (unified) <85% of RAM> GB RAM <RAM> GB
```

If the line says `linux-aarch64 Cpu, no GPU`, see Debugging entry 1.

## Install (exact command)

```sh
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

`install.sh` picks the `linux-aarch64` binary. On glibc older than 2.38 it installs the `-compat` build and prints
`terrabeam: glibc <version>, using the compatible build`. Check the version with `ldd --version`.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default.

| Jetson | Preference order |
|---|---|
| CUDA 13.0 or newer (Thor) | `llama-<tag>-bin-ubuntu-cuda-13.5-arm64.tar.gz` (with `cudart-`), `llama-<tag>-bin-ubuntu-cuda-13.4-arm64.tar.gz`, `llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz`, `llama-<tag>-bin-ubuntu-arm64.tar.gz` |
| CUDA 12.x (Orin) | `llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz`, `llama-<tag>-bin-ubuntu-arm64.tar.gz` |
| CUDA 12.0 by default (no `version.json`) | the same as CUDA 12.x |

So a Jetson Orin on CUDA 12 never fetches a CUDA build. It runs llama.cpp's Vulkan build, and the CPU build is the last
choice.

Engines that can rank:

- **llama.cpp** (score 1.0). The label is `CUDA build, GGUF`, because the machine is CUDA. On Orin the fetched binary is
  the Vulkan build, so the label does not name the build that runs (see Debugging entry 4).
- **vulkan** (score 0.8): when `vulkaninfo` lists a device. llama.cpp is the default choice because it scores higher.
- **vLLM** and **SGLang**: when installed, the Hugging Face weights are named, and they fit the free pool.

`terrabeam engines <model>` lists the reason for each row.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- The pool total is 85% of RAM. Free is 85% of `MemAvailable` (from `/proc/meminfo`).
- Budget = free pool x 95%, minus 1 GiB for the CUDA context and buffers. The fit note says `fitted to <N> GB free VRAM`.
- The whole model file and the KV cache come from the one pool. The manifest's `kv_host` option is not used on a unified GPU.
- `--ctx 32K`, `--ctx 2M` or `--ctx max` set the context. Without it, the longest context that fits is chosen.
- `--ssd` matters only when the model is larger than 90% of `MemAvailable`. It is then read from disk as the model runs.
- `--kv-disk` (llama.cpp only) and `--kv` (llama.cpp cache types, and TurboQuant in [../turboterrakv.md](../turboterrakv.md))
  work as on the other machines.

## Commands (3-6 example commands)

```sh
terrabeam engines                                             # the Jetson line, then the engines
cat /proc/device-tree/model; cat /usr/local/cuda/version.json  # the name and the CUDA version terrabeam reads
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run        # plan: engine, quant, the assets it will fetch
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --ctx 32K        # run with a fixed context
terrabeam run <model> --engine llama.cpp                      # force llama.cpp over vulkan or the Python engines
```

## Debugging (for agents)

**1. `linux-aarch64 Cpu, no GPU` on a Jetson.**
- Check: `ls -l /etc/nv_tegra_release`, `cat /proc/device-tree/model`, and `nvidia-smi` (it may not exist on JetPack 5).
- Cause: the Tegra release file is missing, so the Jetson path did not run. The machine is not a JetPack system, or the file
  was removed.
- Fix: confirm the device is a Jetson with JetPack. If it is, reinstall the JetPack support packages that create the file.

**2. The CUDA version is `(12, 0)` on a Thor.**
- Check: `cat /usr/local/cuda/version.json`. The version is read from `cuda.version`.
- Cause: the file is missing (the 12.0 default is then used), so Thor gets the Vulkan build instead of CUDA 13.
- Fix: install the CUDA toolkit that matches the JetPack, so the file exists. Then run again.

**3. A Jetson Orin fetches the Vulkan build, not CUDA.**
- Check: `terrabeam run <model> --dry-run` (the `llama.cpp` line). It should name `llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz`.
- Cause: expected. Orin is CUDA 12, and the release has no CUDA arm64 build for CUDA 12.
- Fix: none needed. Check `vulkaninfo --summary` lists the GPU so the Vulkan build can use it.

**4. `terrabeam engines` says `CUDA build, GGUF`, but the llama-server log shows a Vulkan build.**
- Check: the `llama.cpp` line in `--dry-run` and the log at `~/.cache/terrabeam/logs/llama-server.log`.
- Cause: the ranking label comes from the machine's CUDA accelerator, and the asset comes from the CUDA version. These differ
  on Orin.
- Fix: treat the label as the machine class. The asset line is the build that runs.

**5. `terrabeam: <repo>@<tag> has no llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz; using llama-<tag>-bin-ubuntu-arm64.tar.gz`.**
- Check: the line, and `ls $TERRABEAM_HOME/llama.cpp/` (default on Linux: `~/.cache/terrabeam/llama.cpp`).
- Cause: the release has no Vulkan arm64 build, so the CPU build is used. That build does not use the GPU.
- Fix: a release that has the Vulkan arm64 build, or `--llama-server <path>` (or `TERRABEAM_LLAMA_SERVER`) to your own build.

**6. `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`.**
- Check: `tail -n 60 ~/.cache/terrabeam/logs/llama-server.log`. Look for memory and device errors.
- Cause: the shared pool was short when llama-server loaded, because other processes (the desktop, camera or inference jobs)
  took memory after the budget was read.
- Fix: a smaller `--ctx` or `--quant`. Stop other GPU and memory users, then run again.

**7. `fitted to <N> GB free VRAM` is much lower than the RAM on the board.**
- Check: `grep -E 'MemTotal|MemAvailable' /proc/meminfo`. The budget uses `MemAvailable` times 85%, then 95%, minus 1 GiB.
- Cause: this is the formula. The pool is shared with the whole system.
- Fix: free memory, or use a smaller model or context.

**8. `terrabeam engines` prints `vulkan` as `no` with `no Vulkan loader (vulkaninfo)`.**
- Check: `vulkaninfo --summary`.
- Cause: the Vulkan tools are not installed, so the `vulkan` engine does not rank. The Orin Vulkan asset is chosen by the
  CUDA version, not by `vulkaninfo`.
- Fix: install the distribution's Vulkan tools if you want the `vulkan` row. Then confirm the summary lists the GPU.

## Status

- Not run on real hardware: Jetson Thor or Jetson Orin. This is listed as not yet run.
- Not in CI: the CI runners are generic `ubuntu-24.04-arm` machines, not Jetson devices.
- No speed number is claimed for any Jetson.
