# Snapdragon on Linux (arm64)

On a Linux arm64 system with a Qualcomm Adreno GPU, terrabeam uses the Snapdragon llama.cpp build, which runs on Adreno
through OpenCL. The check is whether the Qualcomm KGSL driver node exists. The Adreno GPU shares system memory with the CPU,
so the model and cache are planned against one pool. Without the KGSL node (the upstream `msm` driver has no Qualcomm
OpenCL), terrabeam takes the Vulkan path, and then the CPU path. For Android phones, see [android-termux.md](android-termux.md).
For Snapdragon on Windows, see [windows-on-arm.md](windows-on-arm.md).

## What terrabeam detects (how, and the exact line to look for)

The detection order is: NVIDIA (`nvidia-smi`), then Jetson, then Adreno, then Vulkan, then CPU. On arm64 Linux, the Adreno
step is:

- `/dev/kgsl-3d0` exists: the accelerator is `Adreno`, and the GPU is named `Qualcomm Adreno (unified)`.
- The node is absent: no Adreno. The machine can still be Vulkan (turnip) if `vulkaninfo` lists a GPU, else CPU.

The first stderr line of `terrabeam run` (or `terrabeam engines`) looks like this:

```
linux-aarch64 Adreno, Qualcomm Adreno (unified) <85% of RAM> GB RAM <RAM> GB
linux-aarch64 Cpu, no GPU RAM <RAM> GB
```

`Adreno` and `(unified)` are the marks to look for. The `<85% of RAM>` figure is the total pool, not free memory.

## Install (exact command)

```sh
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

`install.sh` chooses the `linux-aarch64` binary. On glibc older than 2.38 it installs the `-compat` build and prints
`terrabeam: glibc <version>, using the compatible build`. Check with `ldd --version`.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default.

| Accelerator | Preference order |
|---|---|
| Adreno (KGSL node present) | `llama-<tag>-bin-linux-arm64-snapdragon.tar.gz`, then `llama-<tag>-bin-ubuntu-arm64.tar.gz` (CPU) |
| Vulkan (turnip, no KGSL node) | `llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz`, then `llama-<tag>-bin-ubuntu-arm64.tar.gz` |
| none | `llama-<tag>-bin-ubuntu-arm64.tar.gz` |

If the release lacks the Snapdragon build, the downloader prints
`terrabeam: <repo>@<tag> has no llama-<tag>-bin-linux-arm64-snapdragon.tar.gz; using llama-<tag>-bin-ubuntu-arm64.tar.gz`
and uses the CPU build.

Engines that can rank (from `engine::rank`):

- **llama.cpp** (score 1.0): `Adreno OpenCL build, GGUF` on the Adreno path. On the Vulkan path, `Vulkan build, GGUF`.
- **vulkan** (score 0.8): NVIDIA only, so it does not rank here.
- vLLM, SGLang and xe-serve: not here.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- Pool total = 85% of RAM. Free = 85% of `MemAvailable` (read from `/proc/meminfo`).
- Budget = free pool x 95%, minus 1 GiB. The fit note says `fitted to <N> GB free VRAM`, and the whole model file counts
  against the pool.
- `--ctx 32K`, `--ctx 2M` or `--ctx max` set the context. Without it, the longest context that fits is chosen.
- `--ssd` matters only when the model is larger than 90% of `MemAvailable`.
- `--kv-disk` and llama.cpp cache types work as on the other machines. The KV cache is not moved to system RAM
  separately, since the memory is one pool. See [../turboterrakv.md](../turboterrakv.md) for TurboQuant.

## Commands (3-6 example commands)

```sh
ls -l /dev/kgsl-3d0                                       # the node that selects the Adreno build
terrabeam engines                                         # the machine line, then the engines
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run    # plan: the Snapdragon asset and the context
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --ctx 32K    # run with a fixed context
terrabeam run <model> --cpu                               # use the arm64 CPU build, quant chosen for RAM
```

## Debugging (for agents)

**1. The machine line says `linux-aarch64 Cpu, no GPU` on a Snapdragon board.**
- Check: `ls -l /dev/kgsl-3d0`.
- Cause: the KGSL node is absent. This is the case on the upstream `msm` driver, which has no Qualcomm OpenCL. terrabeam
  then takes the Vulkan path if `vulkaninfo` finds a GPU, else CPU.
- Fix: if the node should exist, check the vendor's kernel and driver. If not, `vulkaninfo --summary` shows whether the
  Vulkan path can run. Nothing else is needed.

**2. `terrabeam: <repo>@<tag> has no llama-<tag>-bin-linux-arm64-snapdragon.tar.gz; using llama-<tag>-bin-ubuntu-arm64.tar.gz`.**
- Check: the line, and `terrabeam run <model> --dry-run`.
- Cause: the release has no Snapdragon Linux build. The CPU build is used, so the Adreno GPU is not used.
- Fix: a release that has the Snapdragon build, or `--llama-server <path>` (or `TERRABEAM_LLAMA_SERVER`) to your own build.

**3. `llama-server: error while loading shared libraries` (or a similar loader error) when you run llama-server by hand.**
- Check: `ls $TERRABEAM_HOME/llama.cpp/` (default on Linux: `~/.cache/terrabeam/llama.cpp`).
- Cause: terrabeam sets `LD_LIBRARY_PATH` for the server it starts, but not for your own shell.
- Fix: `export LD_LIBRARY_PATH=$HOME/.cache/terrabeam/llama.cpp/llama-<tag>-bin-linux-arm64-snapdragon:$LD_LIBRARY_PATH`, with the
  real `<tag>`.

**4. `terrabeam: engine llama.cpp (Adreno OpenCL build, GGUF)` is shown, but the run is slow.**
- Check: `tail -n 60 ~/.cache/terrabeam/logs/llama-server.log`. Look for OpenCL or device lines, and whether the GPU was used.
- Cause: the sources do not say which device llama.cpp picks at runtime. The log is the record of what it used.
- Fix: confirm the dry-run asset is the Snapdragon one, and record the speed before blaming the build. Try a smaller `--ctx`.

**5. `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`.**
- Check: the end of the log. Look for device or memory errors.
- Cause: possibly llama.cpp cannot open `/dev/kgsl-3d0` (permissions), or the pool was short. The log tells which.
- Fix: check the node's owner and group (`ls -l /dev/kgsl-3d0`) against the user running terrabeam. Or lower `--ctx` / `--quant`.

**6. `fitted to <N> GB free VRAM` is much smaller than the RAM you expect.**
- Check: `grep -E 'MemTotal|MemAvailable' /proc/meminfo`.
- Cause: the budget uses `MemAvailable` times 85%, then 95%, minus 1 GiB. Other processes reduce it.
- Fix: close memory users, then run again.

**7. `terrabeam engines` shows `vulkan` as `no` with `no Vulkan GPU`.**
- Check: `terrabeam engines` (the machine line). On Adreno this is expected.
- Cause: the `vulkan` engine ranks only on NVIDIA.
- Fix: none. The llama.cpp row is the one that runs.

## Status

- Not run on real hardware: Snapdragon on Linux (the Adreno KGSL path and the Vulkan path). This is listed as not yet run.
- Built only: the `linux-arm64-snapdragon` asset is fetched from the llama.cpp release. terrabeam's CI runs on generic
  `ubuntu-24.04-arm` runners, not on a Snapdragon board.
- No speed number is claimed for Snapdragon on Linux.
