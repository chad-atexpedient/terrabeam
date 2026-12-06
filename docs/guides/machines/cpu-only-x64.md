# x64 CPU only (no GPU, or --cpu)

On an x64 machine with no GPU, terrabeam runs the x64 CPU build of llama.cpp. The quant and the context are fitted to
system RAM, not VRAM. The same happens with `--cpu` on a machine that has a GPU: the GPU is ignored and the CPU build is
used. This guide covers Linux, Windows and Intel Macs. For the GPU paths, see the other machine guides.

## What terrabeam detects (how, and the exact line to look for)

terrabeam finds no GPU when `nvidia-smi` gives no rows and `vulkaninfo --summary` lists no device other than `llvmpipe`.
Then the machine is `Cpu`. With `--cpu`, terrabeam clears the GPU list and sets the accelerator to `Cpu`, even when a GPU
is present.

The first stderr line of `terrabeam run` (or `terrabeam engines`) looks like this:

```
linux-x86_64 Cpu, no GPU RAM 157 GB
windows-x86_64 Cpu, no GPU RAM <RAM> GB
macos-x86_64 Cpu, no GPU RAM <RAM> GB
```

`Cpu, no GPU` is the mark to look for. With `--cpu` on a GPU machine, the same line appears, so check the command line
too. The RAM figure is the total RAM. On Linux, the budget uses `MemAvailable` (see Memory).

## Install (exact command)

Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.ps1 | iex
```

macOS on Intel uses the same `install.sh` command. On Linux, the installer uses the `-compat` build on glibc older than 2.38.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default. Each platform has one asset, and no fallback:

| Platform | Asset |
|---|---|
| Linux x64 | `llama-<tag>-bin-ubuntu-x64.tar.gz` |
| Windows x64 | `llama-<tag>-bin-win-cpu-x64.zip` |
| macOS Intel | `llama-<tag>-bin-macos-x64.tar.gz` |

With `--cpu` on an NVIDIA machine, the CUDA assets are not used. The Linux CPU archive is the one above.

Engines that can rank (from `engine::rank`):

- **llama.cpp** (score 0.3, `CPU build, GGUF`). This is the one that runs.
- vLLM and SGLang need NVIDIA; they do not rank with `--cpu`, because the accelerator is `Cpu`.
- vulkan: `no Vulkan GPU` (or `this machine's native build is already Vulkan` on a Vulkan machine).
- xe-serve: its ranking reads the Arc GPUs directly, not through `--cpu`. On a machine with an Arc card, `--cpu` does not
  stop xe-serve from ranking. Use `--engine llama.cpp` to force the CPU run.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- Budget = 80% of available RAM, minus 2 GiB. On Linux, available RAM is `MemAvailable`. On Windows and macOS, total RAM is
  used, because the available figure is not read there. The fit note says `fitted to <N> GB available RAM`.
- Tablinum manifests: the best quant and context that fit the budget are chosen. The best quant that reaches 131072 tokens
  wins; the context must be at least 16384 tokens.
- A plain GGUF repo (no manifest): context 32768 by default. The quant is Q4_K_M when the file is at most half of total RAM,
  else the largest quant that fits half of total RAM.
- `--quant` fixes the quant. `--kv` sets the cache type (`f16` by default, or `q8_0`). The TurboQuant cache types need a
  llama.cpp build that has them; see [../turboterrakv.md](../turboterrakv.md).
- `--ctx 32K`, `--ctx 2M` or `--ctx max` set the context. For a plain GGUF repo, `max` is also its 32768 default.
- `--ssd` runs a model larger than RAM from storage. It picks Q4_K_M unless `--quant` is given. MoE models are the best fit,
  because each token reads only its active experts.
- `--kv-disk` keeps long conversation caches on disk (llama.cpp only), up to `--kv-disk-gb` (default 64).

## Commands (3-6 example commands)

```sh
terrabeam engines                                          # the Cpu line, then the engines and their reasons
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run     # plan: quant, context, the CPU asset
terrabeam run unsloth/Qwen3-8B-GGUF --quant Q4_K_M --ctx 32K   # a fixed quant and context for this RAM
terrabeam run unsloth/Qwen3-8B-GGUF --cpu --save           # force the CPU build and keep the choices
terrabeam run <big-model> --ssd                            # a model larger than RAM, streamed from storage
```

## Debugging (for agents)

**1. The machine line says `Cpu, no GPU`, but the machine has a GPU.**
- Check: the command for `--cpu`. Then `nvidia-smi` and `echo "$CUDA_VISIBLE_DEVICES"` (on Windows, `echo $env:CUDA_VISIBLE_DEVICES`).
- Cause: `--cpu` was given, or `nvidia-smi` gives no rows, or `CUDA_VISIBLE_DEVICES` is empty and hides every GPU.
  (`--save` keeps only `--ctx`, `--quant` and `--kv`, not `--cpu`.)
- Fix: remove `--cpu`, unset the variable, or fix the driver. Check `terrabeam engines` again.

**2. The fit note picks a small quant, and you want a larger one.**
- Check: `terrabeam: fitted to <N> GB available RAM: <quant> with <ctx> tokens of context, <kv> KV cache`.
- Cause: the budget is 80% of available RAM minus 2 GiB, so the largest quant with a useful context is chosen.
- Fix: `--quant <name>` (the name in the `quants:` line of `--dry-run`), then check the fit with the note. Use `--save` to keep it.

**3. `terrabeam: <N> tokens of context do not fit <N> GB available RAM next to <quant>; llama.cpp will keep part of the model in RAM (slower)`.**
- Check: the note, and `free -h` (Linux) for the memory that is available.
- Cause: no quant and cache type fits the requested context in the budget, so llama.cpp keeps part of the model on disk.
- Fix: a smaller `--ctx` or a smaller `--quant`. Stop other memory users.

**4. The `--ssd` note ends with `--mlock / --no-mmap / --direct-io load the whole file into memory: drop them to stream from the disk`.**
- Check: the `--` extra arguments on the command line.
- Cause: a flag was passed after `--` that loads the whole model, which conflicts with `--ssd` streaming.
- Fix: remove the flag if you want the model streamed.

**5. `terrabeam: <quant> needs X GB outside VRAM and Y GB of RAM is free: llama.cpp reads the other Z GB from the hard disk (<device>) as it runs`.**
- Check: the device in brackets (for example `/dev/sda2`), and the model size.
- Cause: the model is larger than the free RAM, and it is on a spinning disk, which is far too slow.
- Fix: move the model to an SSD or NVMe drive by setting `TERRABEAM_HOME` to a folder on it, or use a smaller model.

**6. `terrabeam engines` ranks `xe-serve` above llama.cpp on a machine run with `--cpu`.**
- Check: `terrabeam engines <model>` and the `xe-serve` row.
- Cause: the xe-serve ranking reads the Arc GPUs directly, not through `--cpu`.
- Fix: `--engine llama.cpp` to run the CPU build.

**7. `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`.**
- Check: `tail -n 60 ~/.cache/terrabeam/logs/llama-server.log` on Linux, or `%LOCALAPPDATA%\terrabeam\logs\llama-server.log` on Windows.
- Cause: the process was stopped, usually for memory, or the model failed to load.
- Fix: a smaller `--ctx` or `--quant`, and close other large programs.

**8. `llama.cpp did not become ready in 30 min; see <log>`.**
- Check: the log, and whether the model is on a slow disk (a `--ssd` note names the disk).
- Cause: the first load of a large model from slow storage, or a stalled process.
- Fix: retry once, with a smaller model or quant.

## Status

- Tested on real hardware: Linux x64 CPU (listed as tested). The same build is used by `--cpu` on GPU machines.
- Built and tested in CI: Linux x64 (`ubuntu-24.04` runners run `cargo test`).
- Built only: Windows x64 CPU (`release.yml`) and macOS Intel CPU (`release.yml`). Neither is run in CI.
- No speed number is claimed for CPU-only machines in these sources.
