# 64-bit ARM CPUs (Graviton, Ampere, Raspberry Pi 4 and 5, other arm64 Linux)

On a 64-bit ARM Linux machine without a usable GPU, terrabeam runs the arm64 CPU build of llama.cpp. The quant is chosen
for system RAM. A 32-bit operating system is not supported: the installer has no binary for it. Raspberry Pi 4 and 5 are
in this group, and so are cloud servers such as Graviton (AWS) and Ampere. Snapdragon boards are in
[snapdragon-linux.md](snapdragon-linux.md), and NVIDIA arm64 machines are in [dgx-spark-grace.md](dgx-spark-grace.md).

## What terrabeam detects (how, and the exact line to look for)

The arm64 Linux detection order is: NVIDIA (`nvidia-smi`), then Jetson (`/etc/nv_tegra_release`), then Snapdragon
(`/dev/kgsl-3d0`), then Vulkan (`vulkaninfo --summary` lists a GPU), then CPU. Most of these machines reach CPU.

The first stderr line of `terrabeam run` (or `terrabeam engines`) looks like this:

```
linux-aarch64 Cpu, no GPU RAM <RAM> GB
```

The RAM figure is `MemTotal` from `/proc/meminfo`. If a Vulkan device is listed (some Pi and ARM GPU driver stacks do this;
it is not tested here), the line reads `linux-aarch64 Vulkan, <device name> 0.0 GB RAM <RAM> GB`.

The operating system must be 64-bit. `uname -m` prints `aarch64` on a 64-bit system. A 32-bit system prints `armv7l` or
`armv6l`, and that case stops at install (see Debugging entry 1).

## Install (exact command)

```sh
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

`install.sh` picks the `linux-aarch64` binary. On glibc older than 2.38 it uses the `-compat` build and prints
`terrabeam: glibc <version>, using the compatible build`. Check your version with `ldd --version`. Ubuntu 22.04 is one of
the systems that takes this path. Without a GPU, `--cpu` is not needed; the CPU build is already chosen.

Other route: `cargo install --git https://github.com/chadstthomas-svg/terrabeam terrabeam` (needs Rust 1.85 or newer; on
glibc older than 2.38 the README says to add `--no-default-features`).

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default.

| Accelerator | Preference order |
|---|---|
| CPU (no GPU) | `llama-<tag>-bin-ubuntu-arm64.tar.gz` |
| Vulkan device | `llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz`, then `llama-<tag>-bin-ubuntu-arm64.tar.gz` |

If the release lacks the Vulkan archive, the downloader prints
`terrabeam: <repo>@<tag> has no llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz; using llama-<tag>-bin-ubuntu-arm64.tar.gz`.

Engines that can rank (from `engine::rank`):

- **llama.cpp** (score 0.3, `CPU build, GGUF`, or 1.0 with `Vulkan build, GGUF`).
- vLLM and SGLang need an NVIDIA GPU. xe-serve needs an Intel Arc GPU. vulkan (the engine) needs NVIDIA. None of them ranks here.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- CPU budget = 80% of `MemAvailable` (from `/proc/meminfo`), minus 2 GiB. The note says `fitted to <N> GB available RAM`.
- For a tablinum manifest, the best quant and context that fit that budget are chosen. A context of at least 16384
  tokens is required, and the native 131072 is preferred.
- For a plain GGUF repo (no manifest), the context is 32768 by default. Quant: Q4_K_M when the file is at most half of
  `MemTotal`, else the largest quant that fits half of `MemTotal`. Use `--quant` to override it.
- `--ctx 32K`, `--ctx 2M` or `--ctx max` change the context.
- `--ssd` lets a model larger than RAM run from storage. The note reads `needs X GB outside VRAM and Y GB of RAM is free: llama.cpp reads the other Z GB from the <disk> as it runs`. The disk type comes from sysfs (NVMe, SSD or hard disk). A hard disk gets the warning that it is far too slow.
- `--kv-disk` (llama.cpp only) keeps conversation caches on disk, up to `--kv-disk-gb` (default 64).

## Commands (3-6 example commands)

```sh
terrabeam engines                                         # the arm64 line, then the engines
uname -m && grep -E 'MemTotal|MemAvailable' /proc/meminfo # 64-bit check and RAM
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run    # plan: quant, context, asset
terrabeam run unsloth/Qwen3-8B-GGUF --ctx 16K             # a smaller context for a small board
terrabeam run <big-model> --ssd                           # a model larger than RAM, from storage (MoE models fare best)
```

## Debugging (for agents)

**1. `terrabeam: no prebuilt binary for Linux-armv7l; try: cargo install --git ...` (or `Linux-armv6l`).**
- Check: `uname -m`. A 32-bit value means a 32-bit OS.
- Cause: this is a 32-bit OS. There is no 32-bit terrabeam or llama.cpp build for it, and the installer refuses.
- Fix: install a 64-bit OS on the board (Raspberry Pi OS 64-bit, or a 64-bit Ubuntu). Then run the install again.

**2. `terrabeam: glibc <version>, using the compatible build` during the install.**
- Check: `ldd --version | head -1`.
- Cause: glibc is older than 2.38, so the `-compat` build is used. This is expected on older distributions.
- Fix: none needed. The compat build runs the same way.

**3. The machine line says `linux-aarch64 Cpu, no GPU` on a board with an accelerator.**
- Check: `vulkaninfo --summary` (the install of the Vulkan tools is needed for this check). For NVIDIA, `nvidia-smi`.
- Cause: no GPU is listed by any check. terrabeam does not look for other accelerators.
- Fix: this is correct for a CPU-only machine. Otherwise install the vendor's Vulkan driver and check the summary lists the GPU.

**4. `terrabeam: <repo>@<tag> has no llama-<tag>-bin-ubuntu-vulkan-arm64.tar.gz; using llama-<tag>-bin-ubuntu-arm64.tar.gz`.**
- Check: the line, and `terrabeam run <model> --dry-run`.
- Cause: the release has no Vulkan arm64 archive. The CPU archive is used.
- Fix: a release that has it, or `--llama-server <path>` (or `TERRABEAM_LLAMA_SERVER`) with your own build.

**5. `terrabeam: <N> tokens of context do not fit <N> GB available RAM next to <quant>; llama.cpp will keep part of the model in RAM (slower)`.**
- Check: the note, the `MemAvailable` line, and `--dry-run` for the quant.
- Cause: the requested context does not fit the CPU budget. llama.cpp then keeps part of the model in RAM and reads from storage.
- Fix: a smaller `--ctx`, or a smaller `--quant`. Stop other memory users.

**6. The `--ssd` note reads `a hard disk is far too slow for this (well under 1 token/s): put the model on an SSD (TERRABEAM_HOME)`.**
- Check: the disk type in the line (`... from the hard disk (<device>) as it runs`).
- Cause: `--ssd` is reading from a spinning disk, which is too slow for this.
- Fix: set `TERRABEAM_HOME` to a folder on an SSD or NVMe drive, then run again.

**7. `llama.cpp did not become ready in 30 min; see <log>`.**
- Check: `tail -n 60 ~/.cache/terrabeam/logs/llama-server.log`.
- Cause: a slow first load on a small board, or a model too large for the RAM (the server swaps or stalls).
- Fix: a smaller model or quant, a smaller `--ctx`, then retry.

**8. `llama.cpp exited (<status>) while loading; see <log>`.**
- Check: the end of the log, and the `MemAvailable` value.
- Cause: the process was stopped, usually for memory.
- Fix: `--quant` smaller, `--ctx` smaller, and close other programs.

**9. `--ssd` reports a disk type of `disk` (unknown).**
- Check: `df -h <model folder>` and the device name in the line.
- Cause: the disk type is read from the block device's `queue/rotational` flag in `/sys/class/block`. If sysfs has no such
  flag for the device, the type is unknown and the note says `disk`.
- Fix: treat the note's speed advice as general. Measure the read speed before a long run.

## Status

- Built and tested in CI: Linux arm64 (`ubuntu-24.04-arm` runners) runs `cargo test` and the release build. Those runners
  are cloud machines, not Graviton or Ampere hardware.
- Not run on real hardware: Raspberry Pi 4 and Raspberry Pi 5 (listed as not yet run). No Graviton or Ampere run is recorded.
- Not supported: 32-bit operating systems (the installer refuses them).
- No speed number is claimed for any ARM CPU.
