# AMD and Intel GPUs (Vulkan, Linux and Windows)

On a machine with an AMD or Intel GPU, terrabeam uses the llama.cpp Vulkan build. It finds the GPU with
`vulkaninfo --summary`. Vulkan does not report the VRAM size in that summary, so terrabeam does not budget VRAM here. The
quant is chosen from system RAM, and the context is the model's own default. llama-server decides how many layers go to
the GPU. Intel Arc Xe2 cards can also use xe-serve; see [intel-arc.md](intel-arc.md).

## What terrabeam detects (how, and the exact line to look for)

The detection order is: NVIDIA (`nvidia-smi`), then Jetson, then Snapdragon, then Vulkan, then CPU. A machine reaches the
Vulkan step only when `nvidia-smi` gives no GPU.

terrabeam runs `vulkaninfo --summary` and reads each `deviceName` line. Software renderers (`llvmpipe`) are dropped.
If one or more devices remain, the machine is Vulkan. Integrated Intel graphics count too, because they are listed the
same way.

The first line of `terrabeam run` or `terrabeam engines` looks like this:

```
linux-x86_64 Vulkan, AMD Radeon RX 7900 XTX 0.0 GB RAM 64 GB
linux-x86_64 Vulkan, Intel(R) Arc(TM) Pro B70 Graphics 0.0 GB RAM 64 GB
```

`Vulkan` is the accelerator. The `0.0 GB` is expected: VRAM is not known on this path. Two devices are joined by ` + `.
If the line says `Cpu, no GPU` on a machine with a GPU, see Debugging entry 1.

## Install (exact command)

Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.ps1 | iex
```

The GPU needs a working Vulkan driver (Mesa for AMD and Intel on Linux) and the `vulkaninfo` tool. terrabeam does not
install either.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default.

| Platform | Preference order |
|---|---|
| Linux x64 | `llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz`, then `llama-<tag>-bin-ubuntu-x64.tar.gz` (CPU) |
| Windows x64 | `llama-<tag>-bin-win-vulkan-x64.zip`, then `llama-<tag>-bin-win-cpu-x64.zip` (CPU) |

The CPU build is the fallback when the Vulkan asset is missing. The downloader prints
`terrabeam: <repo>@<tag> has no llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz; using llama-<tag>-bin-ubuntu-x64.tar.gz`
in that case, so the run is then a CPU run.

Engines: llama.cpp ranks as `Vulkan build, GGUF` (score 1.0). The `vulkan` engine does not rank here, because this
machine's native build is already Vulkan. vLLM and SGLang need NVIDIA. xe-serve ranks only on Intel Arc Xe2 (PCI IDs
0xE2xx).

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- VRAM budget is 0, because the GPU's memory size is unknown. So no `fitted to` line is printed.
- The context is the model's manifest `context`. A GGUF repo without a manifest uses 32768 tokens. Use `--ctx` to change it.
- The quant comes from RAM only. On a tablinum manifest, the first quant (in manifest order) that is at most half of total
  RAM is used, with Q4_K_M preferred when it fits. A plain GGUF repo uses Q4_K_M when it fits in half of total RAM, else
  the largest quant that does.
- `--quant` fixes the quant. `--kv` sets the cache type. `--save` keeps the choices.
- `--ssd`: the disk note counts the whole model as RAM on these GPUs, because VRAM is unknown. The note can appear for
  a model that fits the GPU. See Debugging entry 5.
- `--kv-disk` keeps conversation caches on disk. It works with llama.cpp only, and that is the engine used here.
- Cache types beyond f16 and q8_0 are described in [../turboterrakv.md](../turboterrakv.md).

## Commands (3-6 example commands)

```sh
vulkaninfo --summary | grep deviceName      # the devices terrabeam will see
terrabeam engines                           # machine line, then engines
terrabeam run unsloth/Qwen3-8B-GGUF --dry-run     # shows the llama.cpp asset and the context
terrabeam run unsloth/Qwen3-8B-GGUF --ctx 32K     # run with a fixed context
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --cpu  # force the CPU build (no Vulkan)
```

## Debugging (for agents)

**1. The machine shows `Cpu, no GPU` on a machine with an AMD or Intel GPU.**
- Check: `vulkaninfo --summary` (on Windows, run it in PowerShell; it must be on PATH).
- Cause: `vulkaninfo` is missing, the Vulkan driver is not installed, or only `llvmpipe` (software) is listed.
- Fix: install the Vulkan tools and the GPU's Vulkan driver. On Windows, add the `vulkaninfo` folder to PATH and open a
  new terminal.

**2. A device is listed, but the wrong one is used (for example the integrated Intel GPU).**
- Check: `vulkaninfo --summary` and the machine line. The machine line lists every device that is not `llvmpipe`.
- Cause: terrabeam has no device selector for Vulkan. llama.cpp picks the device.
- Fix: pass the device option of your llama.cpp build after `--`. Check `llama-server --help` for the name in your build.
  Do not guess a flag.

**3. No `fitted to` line appears, and the context is not the one you expected.**
- Check: `terrabeam run <model> --dry-run` (the `context:` line) and the machine line (`0.0 GB`).
- Cause: this is expected. Vulkan gives no VRAM size, so the budget is 0. The context is the manifest's `context`, or 32768
  for a plain GGUF repo.
- Fix: set `--ctx` yourself, for example `--ctx 16K`. If llama-server then fails, lower it.

**4. `terrabeam: engine llama.cpp (Vulkan build, GGUF)` is shown, but the speed is like a CPU run.**
- Check: `tail -n 40 ~/.cache/terrabeam/logs/llama-server.log` (Windows: `%LOCALAPPDATA%\terrabeam\logs\llama-server.log`). Look for
  the device name and the number of layers on the GPU.
- Cause: llama-server put few or no layers on the GPU, or the CPU build was used by fallback (Debugging entry 6).
- Fix: use `--ctx` a bit smaller so the cache fits, and check the dry-run asset line shows the `vulkan` asset.

**5. `terrabeam: ... needs X GB outside VRAM and Y GB of RAM is free: llama.cpp reads the other Z GB from the ...`**
- Symptom: the note says the model streams from disk even though it may fit the GPU.
- Check: the model size in the note and the GPU's memory from the vendor's tool.
- Cause: terrabeam counts VRAM as 0 on this path, so the whole model is treated as RAM.
- Fix: ignore the note if the model fits the GPU. Use `--ssd` only for a model that is really larger than RAM.

**6. `terrabeam: <repo>@<tag> has no llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz; using llama-<tag>-bin-ubuntu-x64.tar.gz`**
- Check: the line, then `terrabeam run <model> --dry-run` (the `llama.cpp` line).
- Cause: the release has no Vulkan build (a fork with fewer targets). The CPU build is used.
- Fix: install a release that has the Vulkan build, or pass `--llama-server <path>` (or `TERRABEAM_LLAMA_SERVER`) to a Vulkan build you built yourself.

**7. `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`**
- Check: the end of the log. Look for Vulkan or device errors.
- Cause: the driver failed to create the device, or the model does not fit the device memory (terrabeam cannot check this
  up front, because the VRAM size is unknown).
- Fix: retry with `--ctx` lower, or `--quant` smaller. Update the GPU driver if the log names a driver error.

**8. `terrabeam engines` lists `xe-serve` as `no` with `no Intel Arc Xe2 GPU` on an Intel Arc card.**
- Check: `terrabeam engines` and `ls /sys/class/drm/card*/device/device`. The PCI ID must start with `0xe2`.
- Cause: the card is not a Xe2 (Battlemage) card, or sysfs is not readable.
- Fix: this is the Intel Arc guide's topic. Read [intel-arc.md](intel-arc.md).

## Status

- Tested on real hardware: llama.cpp's Vulkan build on an NVIDIA RTX A2000 12 GB (README benchmark). That exercises the
  same llama.cpp Vulkan path, but it is not an AMD or Intel test.
- Not run: AMD GPUs and Intel GPUs (integrated or discrete), on Linux or Windows.
- Built only: the Vulkan assets are fetched from the llama.cpp release. terrabeam's CI does not run them on a GPU.
- No speed number is claimed for AMD or Intel GPUs.
