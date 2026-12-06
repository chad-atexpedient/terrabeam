# Intel Arc (Xe2)

On an Intel Arc Xe2 GPU (Battlemage: B570, B580, Pro B50, B60, B65, B70), terrabeam can run two engines. The first is
llama.cpp on the Vulkan build, which works like any AMD or Intel GPU. The second is xe-serve, a native Xe2 server that
reads XeBit weights and can use two Arc GPUs with tensor parallelism. xe-serve ranks above llama.cpp when it is built
and the model has XeBit weights. Engine details are in [../engines/xe-serve.md](../engines/xe-serve.md).

## What terrabeam detects (how, and the exact line to look for)

Arc is found like any non-NVIDIA GPU: `vulkaninfo --summary` lists the device, and the machine is `Vulkan`. Arc cards
are then recognized as Xe2 separately, by their PCI device ID. The ID must be vendor `0x8086` and device `0xE2xx`.

- With xe-serve built, terrabeam runs `xe-serve --list-devices` and reads each line for the name and `VRAM=<n> GiB`.
- Without it, terrabeam reads `/sys/class/drm/card*/device` on Linux. Those entries show only the PCI ID, with no VRAM size.
  This sysfs path is Linux only.

The first line of `terrabeam run` or `terrabeam engines` looks like this:

```
linux-x86_64 Vulkan, Intel(R) Arc(TM) Pro B70 Graphics 0.0 GB RAM 64 GB
```

`0.0 GB` is expected: the Vulkan path does not report VRAM. `terrabeam engines` also prints one more line when an Arc GPU
is found:

```
Intel Arc: Intel Arc Xe2 GPU (PCI <device-id>); xe-serve: not built (terrabeam engines install xe-serve)
```

Without xe-serve the GPU name comes from sysfs and has no VRAM size. With xe-serve built, the name is followed by its
VRAM in GiB. The line is printed only when an Arc GPU is found or xe-serve is built. When xe-serve is built but no Arc
GPU is found, the line reads `Intel Arc: no Xe2 GPU`. xe-serve is found in this order: `TERRABEAM_XE_SERVE` (a binary
path), then `<home>/engines/xe-serve/build/xe-serve`, then `xe-serve` on PATH.

## Install (exact command)

Install terrabeam first (see [nvidia-x64.md](nvidia-x64.md) for the command). Then build xe-serve:

```sh
terrabeam engines install xe-serve
```

This clones the xe-serve repository at tag `v0.4.2` into `<home>/engines/xe-serve`, then runs its `install.sh` (a CMake
build with the Xe2 kernels). It needs `git` and `bash`, and the Level Zero packages, which the script names when they are
missing. A different tag can be given: `terrabeam engines install xe-serve <tag>`. A successful build ends with:

```
terrabeam: xe-serve <version> built in <dir> (<GPU names>; terrabeam engines <model> now ranks it)
```

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

Arc GPUs use the Vulkan asset, the same as other GPUs:

| Platform | Preference order |
|---|---|
| Linux x64 | `llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz`, then `llama-<tag>-bin-ubuntu-x64.tar.gz` |
| Windows x64 | `llama-<tag>-bin-win-vulkan-x64.zip`, then `llama-<tag>-bin-win-cpu-x64.zip` |

Engines that can rank (from `engine::rank`):

- **xe-serve** (score 1.5): needs an Arc GPU, an installed xe-serve, and weights. The weights come from a manifest entry
  `engines` `"xe-serve"`, or `--hf-repo`. Looped models are refused, and so is a context past the model's native window.
- **llama.cpp** (score 1.0, `Vulkan build, GGUF`): the fallback, and the choice for GGUF files.
- vLLM and SGLang do not run here (they need NVIDIA).

`terrabeam engines <model>` shows the reason for each row. `--engine xe-serve` forces it. `--engine llama.cpp` forces llama.cpp.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- For llama.cpp, the VRAM budget is 0 (the Vulkan path does not report it). The context is the manifest's, and the quant is
  chosen from system RAM. See [amd-intel-gpu.md](amd-intel-gpu.md) for the rule.
- For xe-serve, terrabeam knows the Arc VRAM when xe-serve reports it. It sums the weights, the f16 KV cache for the
  context, and about 1.07 GB per GPU for buffers. The sum must fit the smallest Arc GPU's VRAM times the GPU count used.
  The message gives both numbers: `<X> GB of weights + context needed, <Y> GB of VRAM on <N> Arc GPU(s)`.
- Two Arc GPUs are used with tensor parallelism (`tp 2`). One is used otherwise.
- `--ctx` sets the context. xe-serve refuses a context stretch (`no context stretch on xe-serve`).
- `--kv-disk` and the TurboQuant KV caches are llama.cpp features. xe-serve keeps its own caches (see
  [../turboterrakv.md](../turboterrakv.md) for the llama.cpp cache types).

## Commands (3-6 example commands)

```sh
terrabeam engines                                                  # the Intel Arc line and xe-serve state
terrabeam engines install xe-serve                                 # build xe-serve for the Xe2 GPUs
terrabeam engines Qwen3-8B --hf-repo Qwen/Qwen3-8B                 # ranking; add --json for the machine-readable form
terrabeam run unsloth/Qwen3-8B-GGUF --engine llama.cpp --ctx 32K   # llama.cpp on the Vulkan build
terrabeam run <model-with-XeBit-weights> --engine xe-serve         # xe-serve, when the model has XeBit weights
```

## Debugging (for agents)

**1. `Intel Arc: no Xe2 GPU` on a machine with an Arc card.**
- Check: `ls /sys/class/drm/card*/device/device` and `cat /sys/class/drm/card0/device/vendor` (substitute the card number). The
  device ID must start with `0xe2`.
- Cause: the card is not Xe2, the sysfs entries are not readable, or it is not Linux (the sysfs path is Linux only).
- Fix: if xe-serve is built, its `--list-devices` output is used instead. Otherwise check the card model.

**2. `xe-serve: not built (terrabeam engines install xe-serve)`.**
- Check: `terrabeam engines`. Then `ls <home>/engines/xe-serve/build/xe-serve` (default home: `~/.cache/terrabeam`).
- Cause: xe-serve was never built, or the build was removed.
- Fix: `terrabeam engines install xe-serve`.

**3. `terrabeam engines install xe-serve` fails.**
- Check: the message. `install.sh finished but <dir>/build/xe-serve does not run` means the build did not produce a
  working binary. `git ... failed` or `bash ... failed` means a missing tool.
- Cause: missing `git`, `bash`, CMake, or the Level Zero packages named by xe-serve's install script.
- Fix: install the named packages, then run the install again. Check `<home>/engines/xe-serve/build/xe-serve --version`.

**4. `xe-serve` row shows `no XeBit weights for it (manifest `engines` entry "xe-serve", or --hf-repo)`.**
- Check: `terrabeam engines <model>`. The model needs a XeBit repo.
- Cause: the manifest has no `xe-serve` entry, and no `--hf-repo` was given.
- Fix: pass `--hf-repo <XeBit repo>`, or use `--engine llama.cpp` with a GGUF file.

**5. `xe-serve` row shows `no context stretch on xe-serve (<N> tokens asked, native <M>)`.**
- Check: the `--ctx` value and the model's native context.
- Cause: xe-serve does not stretch the context, and llama.cpp is used for longer contexts.
- Fix: use `--ctx <M>` or less, or accept the llama.cpp row.

**6. `<X> GB of weights + context needed, <Y> GB of VRAM on <N> Arc GPU(s)`.**
- Check: the two numbers in the row. Compare with `terrabeam engines` (the `Intel Arc:` line shows each card's GiB).
- Cause: the weights and the cache do not fit the Arc VRAM. A single GPU is used unless two are present.
- Fix: a smaller context (`--ctx 32K`), a smaller model, or two Arc GPUs in the machine.

**7. `terrabeam: starting xe-serve <version> (<repo>, tensor parallel <N>, <ctx> tokens), log <path>` and then `xe-serve exited (<status>) while loading; see <path>`.**
- Check: the log named on the `log` line (default `<home>/logs/xe-serve.log`). The last lines show the loader error.
- Cause: the weights could not be loaded (the log shows why). Also possible: the installed xe-serve is a different version
  from the one terrabeam was written against (`v0.4.2`).
- Fix: rebuild with `terrabeam engines install xe-serve`, or use `--engine llama.cpp`.

**8. xe-serve is slower than expected, or the Arc card is idle.**
- Check: `terrabeam engines <model>`. A `measured <N> tok/s` figure on a row means `terrabeam bench` measured it. Look at the
  `engine` line: it says `, as asked` when a forced engine was used.
- Cause: the rule of thumb ranked a row that a benchmark would rank lower, or llama.cpp was forced.
- Fix: `terrabeam bench <model> --hf-repo <repo>` to measure both engines on this machine.

**9. `the looped model runs on the llama.cpp loop runtime only`.**
- Check: the model's manifest declares a loop. This is expected.
- Fix: run it with `--engine llama.cpp`. xe-serve cannot run looped models.

## Status

- Not run on real hardware: Intel Arc Xe2 (Vulkan or xe-serve). This is listed as not yet run.
- Built only: the Vulkan asset is fetched from the llama.cpp release. The xe-serve build is run by `terrabeam engines install
  xe-serve`, which was not run for this guide.
- No speed number is claimed for any Arc GPU.
