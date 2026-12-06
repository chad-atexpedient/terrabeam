# NVIDIA GPUs on Linux and Windows (x64)

terrabeam finds the NVIDIA GPUs with `nvidia-smi`, reads the CUDA version the driver supports, and fetches the llama.cpp
CUDA build that matches it. Model, context and KV cache are fitted to the free VRAM of all the GPUs together. The
engine ranking can also offer vLLM, SGLang and xe-serve, but only when they are installed and the model has the right
weights. For the TurboQuant KV caches, see [../turboterrakv.md](../turboterrakv.md).

## What terrabeam detects (how, and the exact line to look for)

terrabeam runs `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`. Each row is one GPU.
The CUDA version comes from the `CUDA Version:` text in the plain `nvidia-smi` header. If that text is missing, terrabeam
assumes CUDA 12.0.

If `CUDA_VISIBLE_DEVICES` is a list of indices, terrabeam keeps only those GPUs. An empty value hides every GPU. A UUID
or a value that is not a plain index is ignored, so every GPU is kept.

The first stderr line of `terrabeam run` (or `terrabeam engines`) shows the result:

```
terrabeam: Qwen3-0.6B-Q8_0 | linux-x86_64 Cuda { cuda: (13, 0) }, NVIDIA RTX A2000 12GB 12.0 GB RAM 157 GB
linux-x86_64 Cuda { cuda: (13, 0) }, NVIDIA RTX A2000 12GB 12.0 GB + NVIDIA GeForce RTX 2060 6.0 GB RAM 157 GB
```

`Cuda { cuda: (13, 0) }` means CUDA 13.0 from the driver. Two GPUs show as two names joined by ` + `. A line that says
`Cpu, no GPU` means terrabeam found no usable GPU (see Debugging).

## Install (exact command)

Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.ps1 | iex
```

The Linux installer uses the standard build on glibc 2.38 or newer, and the `-compat` build on older systems.
`install.ps1` puts `terrabeam.exe` in `%LOCALAPPDATA%\terrabeam` and adds that folder to the user PATH.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag: `b13002` by default, or the one the model's manifest pins. Each set is tried in order
and the first set the release carries is downloaded. A CUDA set includes a `cudart-` runtime archive as well.

Linux x64, by driver CUDA version:

| Driver CUDA | Preference order |
|---|---|
| 13.4 or newer | `llama-<tag>-bin-ubuntu-cuda-13.4-x64.tar.gz`, `...-cuda-13.5-x64.tar.gz`, `...-cuda-12.8-x64.tar.gz`, `llama-<tag>-bin-ubuntu-x64.tar.gz` |
| 13.0 to 13.3 | `...-cuda-12.8-x64.tar.gz`, `...-cuda-13.5-x64.tar.gz`, `llama-<tag>-bin-ubuntu-x64.tar.gz` |
| older than 13.0 | `...-cuda-12.8-x64.tar.gz`, `llama-<tag>-bin-ubuntu-x64.tar.gz` |

Windows x64, by driver CUDA version:

| Driver CUDA | Preference order |
|---|---|
| 13.4 or newer | `llama-<tag>-bin-win-cuda-13.4-x64.zip`, `...-win-cuda-13.5-x64.zip`, `llama-<tag>-bin-win-cpu-x64.zip` |
| 13.0 to 13.3 | `llama-<tag>-bin-win-cuda-12.4-x64.zip`, `...-win-cuda-13.5-x64.zip`, `...-win-cpu-x64.zip` |
| older than 13.0 | `llama-<tag>-bin-win-cuda-12.4-x64.zip`, `...-win-cpu-x64.zip` |

On Windows the 12.4 build is the first choice below 13.4, not 12.8. A driver between 13.0 and 13.3 takes 12.4 first.

The Vulkan build is used only when `nvidia-smi` does not report a GPU (see the AMD and Intel guide). Engines: llama.cpp
(CUDA build) ranks whenever a GGUF quant fits. The `vulkan` engine ranks only on NVIDIA, and then it uses the
Vulkan asset. vLLM and SGLang rank when they are installed, the GPUs are compute capability 7.0 or newer, and the
Hugging Face weights fit in VRAM. xe-serve does not rank here.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

Budget = (free VRAM of all GPUs x 95%) minus 1 GiB per GPU. The 1 GiB per GPU is kept for CUDA context and compute
buffers. The fit note starts `terrabeam: fitted to <N> GB free VRAM: <quant> with <ctx> tokens of context, <kv> KV cache`.

- The GPU's free memory is read at start. Other programs' use is excluded.
- For each quant, the context is the longest that fits the budget (in 64K steps, up to the model's longest). The best
  quant that reaches the native 128K context wins. The KV cache is f16 when that fits, else q8_0.
- `--ctx 32K`, `--ctx 2M` or `--ctx max` asks for a size. If nothing fits it, terrabeam keeps the size and llama.cpp
  keeps part of the model in system RAM.
- A plain GGUF repo (no `tablinum.json`) has no per-token memory figure. Its context is 32768 by default, and its quant is
  the first (largest) one that fits 85% of the total VRAM minus 1.5 GB.
- `--quant` fixes the quant. `--kv` fixes the cache type. `--save` keeps the choices for the next run.
- `--ssd` is for a model bigger than RAM. It takes Q4_K_M unless `--quant` is given.
- `--kv-disk` keeps long conversations' caches in `<home>/kv`. It works with llama.cpp only.
- Multi-GPU: the VRAM of all GPUs is added together. terrabeam does not pass a GPU split flag. llama-server chooses how to
  spread the layers. Pass one after `--` if you need it.

## Commands (3-6 example commands)

```sh
terrabeam engines                                   # this machine's line, then the engines
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run   # the plan only: engine, quant, llama.cpp assets, context
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF        # download, start llama-server, serve on 127.0.0.1:8080
terrabeam run unsloth/Qwen3-8B-GGUF --ctx 64K --save # keep this context for the model
terrabeam bench unsloth/Qwen3-8B-GGUF --hf-repo Qwen/Qwen3-8B   # measure the engines so the ranking uses real speeds
```

## Debugging (for agents)

Use these checks before changing flags. Quote the `terrabeam:` line you are matching.

**1. The machine shows `Cpu, no GPU` on a machine with an NVIDIA GPU.**
- Check: `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits` and `echo "$CUDA_VISIBLE_DEVICES"`
- Cause: `nvidia-smi` fails or prints no rows, or `CUDA_VISIBLE_DEVICES` is empty (which hides every GPU).
- Fix: unset the variable or set it to GPU indices (`0`, `0,1`). Fix the driver if `nvidia-smi` fails.

**2. The wrong CUDA build is fetched.**
- Check: `nvidia-smi | grep "CUDA Version"` and `terrabeam run <model> --dry-run`, which prints `llama.cpp <repo>@<tag> (<assets>)`.
- Cause: the driver's CUDA version picks the first set (see the tables above). No `CUDA Version:` text means 12.0.
- Fix: install a newer driver to get 13.x builds, or pass `--llama-server <path>` (or `TERRABEAM_LLAMA_SERVER`) to use your own build.

**3. `terrabeam: <repo>@<tag> has no <asset>; using <asset>`**
- Symptom: a fallback was used. The line is printed only when the GitHub release API answers.
- Check: the line itself. Then `ls $TERRABEAM_HOME/llama.cpp/` (on Linux the default is `~/.cache/terrabeam/llama.cpp`).
- Cause: the release is missing the preferred set (a fork with fewer targets). The fallback is the next set in the order above.
- Fix: none needed if the fallback runs. Pin `llama_cpp` in the model's manifest for a known release.

**4. `terrabeam: warning: --ctx N is past the M tokens <model> supports`**
- Symptom: the context asked for is larger than the model's manifest allows. It runs as asked.
- Check: the warning and the `--ctx` value. Compare with `terrabeam run <model> --dry-run` (the `context:` line).
- Fix: lower `--ctx`, or use `--ctx max`.

**5. `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`**
- Check: `tail -n 60 ~/.cache/terrabeam/logs/llama-server.log` (on Windows: `%LOCALAPPDATA%\terrabeam\logs\llama-server.log`). Look for memory and CUDA errors.
- Cause: the context or quant does not fit the free VRAM, or another program took memory after the budget was read.
- Fix: `--ctx 32K` or a smaller `--quant`, and close other GPU programs.

**6. `llama.cpp did not become ready in 30 min; see <log>`**
- Check: the log's last lines, and `nvidia-smi` to see whether the GPU is busy.
- Cause: the first load of a large model is slow, or the server is stuck.
- Fix: retry once. If it repeats, shrink the context.

**7. The engine line reads `terrabeam: engine vulkan (llama.cpp Vulkan build on NVIDIA (usually slower than CUDA))` instead of llama.cpp.**
- Check: `terrabeam engines <model>` and read the ranking. A `measured` figure on the vulkan row means `terrabeam bench` found it faster.
- Cause: the bench result, or `--engine vulkan` on the command line (the line then ends `, as asked`).
- Fix: `--engine llama.cpp` to force CUDA, or re-run `terrabeam bench` after a driver change.

**8. `terrabeam engines` prints `Vulkan loader: no`.**
- Check: `vulkaninfo --summary`
- Cause: the Vulkan loader is missing. This only affects the `vulkan` engine and the Vulkan fallback.
- Fix: install the distribution's Vulkan tools and the NVIDIA driver's Vulkan part.

**9. A multi-GPU machine shows only one GPU.**
- Check: `terrabeam engines` and the machine line. Compare the list with `nvidia-smi -L`.
- Cause: `CUDA_VISIBLE_DEVICES` selects a subset, or it is a UUID list (which keeps all GPUs in terrabeam).
- Fix: set the indices you want, or remove the variable. terrabeam assumes `nvidia-smi`'s order matches CUDA's. Report a card in the wrong place.

## Status

- Tested on real hardware: Linux x64 with an NVIDIA RTX A2000 12 GB and an L40S (single GPU, the README benchmarks).
- Built only: Windows x64 CUDA (release.yml). CI has no Windows x64 test job.
- Not run: multi-GPU sets (the code sums the GPUs; no multi-GPU run is recorded here).
- No speed number is claimed for any other NVIDIA GPU.
