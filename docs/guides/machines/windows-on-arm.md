# Windows on ARM (Snapdragon X)

On a Windows on ARM PC (Snapdragon X), terrabeam is built as a native arm64 program, and it fetches arm64 llama.cpp builds.
The Adreno GPU runs through llama.cpp's OpenCL backend. Without Adreno, terrabeam uses Vulkan, CUDA (for an NVIDIA GPU
in the same machine) or the arm64 CPU build. It does not run the x64 build of llama.cpp under emulation.

## What terrabeam detects (how, and the exact line to look for)

terrabeam asks Windows about the machine, not about itself. It runs one PowerShell command that prints the processor's
`Architecture` (`12` means ARM64) and the display adapter names. Because it asks the machine, an x64 terrabeam running under
emulation also sees `ARM64` and fetches the arm64 llama.cpp builds. terrabeam does not check for emulation as a separate step.

- Architecture 12 (ARM64): the arch is `aarch64`.
- A display adapter whose name contains `Adreno`: the accelerator is `Adreno` (OpenCL). This is checked only when no NVIDIA
  GPU is found first.
- Otherwise: Vulkan if `vulkaninfo` lists a GPU, else the CPU.

The first stderr line of `terrabeam run` (or `terrabeam engines`) looks like this:

```
windows-aarch64 Adreno, <adapter name from Win32_VideoController> (unified) <85% of RAM> GB RAM <RAM> GB
windows-aarch64 Cpu, no GPU RAM <RAM> GB
```

`windows-aarch64` is the mark to look for. `(unified)` means the Adreno GPU shares system memory.

## Install (exact command)

PowerShell:

```powershell
irm https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.ps1 | iex
```

`install.ps1` downloads the `aarch64-pc-windows-msvc` zip when the release has it, and the x64 zip only when it does not.
If the release has no ARM build it prints `terrabeam: <tag> has no Windows ARM build; using the x64 build (emulated)`.
The program goes to `%LOCALAPPDATA%\terrabeam`, and that folder is added to the user PATH. Open a new terminal after the install.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default.

| Accelerator found | Preference order |
|---|---|
| Adreno | `llama-<tag>-bin-win-opencl-adreno-arm64.zip`, `llama-<tag>-bin-win-cpu-arm64.zip`, `llama-<tag>-bin-win-cpu-x64.zip` |
| NVIDIA (CUDA) | `llama-<tag>-bin-win-cuda-13.5-arm64.zip` (with `cudart-`), `llama-<tag>-bin-win-vulkan-arm64.zip`, `llama-<tag>-bin-win-cpu-arm64.zip`, `llama-<tag>-bin-win-cpu-x64.zip` |
| Vulkan | `llama-<tag>-bin-win-vulkan-arm64.zip`, `llama-<tag>-bin-win-cpu-arm64.zip`, `llama-<tag>-bin-win-cpu-x64.zip` |
| none | `llama-<tag>-bin-win-cpu-arm64.zip`, `llama-<tag>-bin-win-cpu-x64.zip` |

The x64 CPU zip is last. It runs only when the release has no arm64 build at all. The CUDA line always asks for the 13.5
arm64 build, whatever the driver's version.

Engines that can rank (from `engine::rank`):

- **llama.cpp** (score 1.0): `Adreno OpenCL build, GGUF` on an Adreno machine, `CUDA build, GGUF` on NVIDIA,
  `Vulkan build, GGUF` on Vulkan, `CPU build, GGUF` (score 0.3) otherwise.
- **vulkan** (score 0.8): NVIDIA only. On Adreno it says `no Vulkan GPU`.
- vLLM and SGLang: NVIDIA only.
- xe-serve: not here (Intel Arc only).

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- Adreno (unified): the pool is 85% of RAM. On Windows the free figure is not read, so the free pool is also 85% of total RAM.
  Budget = that x 95%, minus 1 GiB. The fit note says `fitted to <N> GB free VRAM`.
- NVIDIA on Windows ARM: the VRAM budget rules in [nvidia-x64.md](nvidia-x64.md) apply. The asset differs: it is always the
  13.5 arm64 CUDA build here, not chosen by driver version.
- CPU: 80% of total RAM minus 2 GiB. The quant comes from the RAM rule.
- `--ctx`, `--quant`, `--kv` and `--save` work as in the other guides. `--kv-disk` is a llama.cpp feature, and llama.cpp
  is used here. For the TurboQuant caches, see [../turboterrakv.md](../turboterrakv.md).
- `--ssd` reads the model from disk as it runs. The disk note is printed when the model is larger than 90% of RAM.

## Commands (3-6 example commands)

```powershell
terrabeam engines                                          # the windows-aarch64 line, then engines
Get-CimInstance Win32_Processor | Select-Object Architecture   # 12 means ARM64
Get-CimInstance Win32_VideoController | Select-Object Name     # an Adreno name means the OpenCL path
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run     # plan: the assets the arm64 build will fetch
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --ctx 32K     # run with a fixed context
terrabeam run <model> --cpu                                # ignore the Adreno GPU, use the arm64 CPU build
```

## Debugging (for agents)

**1. The machine line says `windows-x86_64` on a Snapdragon PC.**
- Check: the `Architecture` command above. It must print `12`.
- Cause: PowerShell is not available to terrabeam, so the ARM check did not run and the binary's own architecture is used.
- Fix: make sure `powershell` runs from a plain terminal (`powershell -NoProfile -Command "1+1"`). Then run again.

**2. The install printed `terrabeam: <tag> has no Windows ARM build; using the x64 build (emulated)`.**
- Check: `terrabeam engines`. It still says `windows-aarch64` when the machine is ARM.
- Cause: the release has no arm64 zip. terrabeam runs as x64 under emulation, but it still fetches arm64 llama.cpp builds,
  because the machine is detected, not the binary.
- Fix: none needed for llama.cpp. Wait for a release with an ARM build to get a native terrabeam.

**3. The machine line says `windows-aarch64 Cpu, no GPU`, but the PC has an Adreno GPU.**
- Check: the `Win32_VideoController` command. An `Adreno` name must appear in the output.
- Cause: the Adreno driver is not installed, or the name does not contain `Adreno`. The check is for that text.
- Fix: install the Qualcomm graphics driver from the PC maker, then run `terrabeam engines` again.

**4. `terrabeam: <repo>@<tag> has no llama-<tag>-bin-win-opencl-adreno-arm64.zip; using llama-<tag>-bin-win-cpu-arm64.zip`.**
- Check: the line, and `terrabeam run <model> --dry-run` (the `llama.cpp` line).
- Cause: the release has no Adreno build. The fallback is the arm64 CPU build, not Vulkan.
- Fix: use a release with the Adreno build, or `--llama-server <path>` (or `TERRABEAM_LLAMA_SERVER`) to your own build.

**5. The engine line reads `terrabeam: engine llama.cpp (CPU build, GGUF)` on a PC with Adreno.**
- Check: the machine line and `Get-CimInstance Win32_VideoController`.
- Cause: the Adreno check did not match (entry 3), or `--cpu` was given.
- Fix: correct the driver, or remove `--cpu`.

**6. The CUDA build fails on an NVIDIA GPU in the Snapdragon PC.**
- Check: the dry-run line (`win-cuda-13.5-arm64.zip`) and the log at `%LOCALAPPDATA%\terrabeam\logs\llama-server.log`.
- Cause: the CUDA build is always the 13.5 arm64 asset on this path, so an older driver may not run it.
- Fix: update the NVIDIA driver. As a test, `--engine vulkan` uses the Vulkan arm64 build (it needs `vulkaninfo`).

**7. `llama.cpp exited (<status>) while loading; see <home>\logs\llama-server.log`.**
- Check: the end of `%LOCALAPPDATA%\terrabeam\logs\llama-server.log`.
- Cause: the pool was short, because memory is budgeted from total RAM on Windows (other programs' use is not subtracted).
- Fix: a smaller `--ctx` or `--quant`, and close other programs.

**8. `terrabeam engines` prints `vulkan` as `no` with `no Vulkan GPU` on an Adreno PC.**
- Check: the Adreno line in `terrabeam engines`.
- Cause: this is expected. The `vulkan` engine ranks only on NVIDIA, and Adreno uses OpenCL.
- Fix: none. Use the llama.cpp row.

## Status

- Built in CI: `windows-11-arm` in `release.yml` (the native arm64 zip) and `ci.yml` (`cargo test`, runs on an ARM Windows runner).
- Not run on a Snapdragon X device. Adreno, Vulkan and CUDA on arm64 are not tested on real hardware.
- No speed number is claimed for Windows on ARM.
