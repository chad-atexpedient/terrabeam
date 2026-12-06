# Apple Silicon and Intel Macs

On a Mac, terrabeam fetches the macOS llama.cpp build and runs it. On Apple Silicon (arm64) the build uses Metal, and the
GPU shares the unified memory with the CPU. terrabeam treats 70% of that memory as the GPU budget. On Intel Macs
(x86_64) there is no GPU to use, so terrabeam plans for the CPU. Intel Macs also get the macOS x64 build.

## What terrabeam detects (how, and the exact line to look for)

terrabeam reads the architecture of the binary (`std::env::consts::ARCH`) and the RAM with `sysctl -n hw.memsize`.

- arm64 (Apple Silicon): the accelerator is `Metal`. One GPU is reported, named `Apple GPU (unified)`, sized at 70% of RAM.
- x86_64 (Intel Mac): the accelerator is `Cpu` and no GPU is reported.

The first stderr line of `terrabeam run` (or `terrabeam engines`) looks like this:

```
macos-aarch64 Metal, Apple GPU (unified) <70% of RAM> GB RAM <RAM> GB
macos-x86_64 Cpu, no GPU RAM <RAM> GB
```

The `(unified)` suffix means the GPU shares system memory. On macOS, terrabeam does not read the free-memory figure, so
total RAM is used everywhere in the budget.

## Install (exact command)

```sh
curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

`install.sh` maps `Darwin-arm64` to the arm64 binary and `Darwin-x86_64` to the x64 binary. It reads `uname -m`, so a
terminal running under Rosetta installs the x64 binary. Other installs: `cargo install --git https://github.com/chadstthomas-svg/terrabeam terrabeam`.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default.

| Mac | Asset (the only one; there is no fallback) |
|---|---|
| Apple Silicon (arm64) | `llama-<tag>-bin-macos-arm64.tar.gz` |
| Intel (x86_64) | `llama-<tag>-bin-macos-x64.tar.gz` |

Engines that can rank:

- **llama.cpp** (score 1.0 on Apple Silicon, `Metal build, GGUF`; 0.3 on Intel, `CPU build, GGUF`). This is the one that ranks.
- vLLM and SGLang: not here (`NVIDIA GPUs only here (ROCm and Apple not set up)`).
- vulkan: not here (`no Vulkan GPU`), and xe-serve is not here either.
- MLX (`--engine mlx`, with MLX weights from the manifest's `engines.mlx` or `--hf-repo`) and the other runtimes start only when
  asked for, and are not ranked.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

Apple Silicon:

- GPU total = 70% of RAM. Free = total (macOS does not report free GPU memory here). Budget = 95% of that, minus 1 GiB.
- The fit note says `fitted to <N> GB total VRAM` on this path. That is the 70% pool, not free memory.
- The whole file counts against the pool, because the GPU shares it. The KV cache takes the rest.
- `--ctx 32K`, `--ctx 2M` or `--ctx max` set the context. Without `--ctx`, the longest context that fits is used.
- `--ssd` is rarely needed on a Mac. The disk note appears only when the model is larger than about 90% of RAM.
- `--kv-disk` works with llama.cpp only. `--kv` takes llama.cpp's cache types. TurboQuant caches are described in
  [../turboterrakv.md](../turboterrakv.md).

Intel Mac:

- No GPU budget. The CPU budget is 80% of total RAM minus 2 GiB. The quant is chosen by the RAM rule.
- `--cpu` on an Apple Silicon Mac only changes terrabeam's planning (RAM rule, no GPU budget). The asset is the same macOS
  build, so do not read `--cpu` as turning Metal off.

## Commands (3-6 example commands)

```sh
terrabeam engines                                          # this Mac's line, then engines
uname -m && sysctl -n hw.memsize                           # arm64 or x86_64, and RAM in bytes
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run     # plan: engine, quant, llama.cpp asset, context
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --ctx 32K     # serve on 127.0.0.1:8080 with a fixed context
terrabeam run <model> --engine mlx --hf-repo <mlx-repo>    # Apple's MLX runtime, when you want it
```

## Debugging (for agents)

**1. An Apple Silicon Mac shows `macos-x86_64 Cpu, no GPU`.**
- Check: `uname -m`. `x86_64` on an Apple Silicon Mac means the shell runs under Rosetta.
- Cause: the terminal (or the app that started terrabeam) is an x86_64 process, so the x64 binary and build were used.
- Fix: open a native arm64 terminal, reinstall with the install command, and check that `terrabeam engines` shows `macos-aarch64`.

**2. `fitted to <N> GB total VRAM` shows a smaller number than the RAM you expected.**
- Check: `sysctl -n hw.memsize` (bytes). The budget is 70% of that, times 95%, minus 1 GiB. Compare with the GB figure.
- Cause: this is the formula, not a fault. The model, the KV cache and buffers must all fit in that figure.
- Fix: a smaller `--ctx` or `--quant`. Close other memory-heavy apps, because the OS keeps the rest of RAM.

**3. `terrabeam: <N> tokens of context do not fit <N> GB total VRAM next to <quant>; llama.cpp will keep part of the model in RAM (slower)`.**
- Check: the note, and `terrabeam run <model> --dry-run` for the quant.
- Cause: the asked-for context does not fit the 70% pool. llama.cpp then keeps part of the model in RAM, which is slower.
- Fix: a smaller `--ctx` (for example `--ctx 32K`), or a smaller `--quant`.

**4. `Metal build; no quant fits at <N> tokens` in `terrabeam engines <model>`.**
- Check: the ranking row and `--ctx`.
- Cause: no GGUF quant of this model fits the context on this Mac. llama.cpp then shows as `no`.
- Fix: a smaller `--ctx`, or a smaller model.

**5. A download error for `llama-<tag>-bin-macos-arm64.tar.gz` (or `-x64.tar.gz`).**
- Check: `SHA256 mismatch` or `got <N> bytes, expected <S> (kept ... to resume)` in the output. Then re-run.
- Cause: a broken or interrupted download. A partial file is kept to resume, and a bad file is removed.
- Fix: run the command again. Apple builds have no fallback asset, so an absent release asset is an error, not a CPU run.

**6. `terrabeam: --kv-disk is a llama.cpp feature; mlx keeps its caches itself`.**
- Check: the `--engine` value.
- Cause: `--kv-disk` was given, and the engine is not llama.cpp. This is a notice, not a failure.
- Fix: remove `--kv-disk` for MLX, or use `--engine llama.cpp`.

**7. `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`.**
- Check: `tail -n 60 ~/Library/Caches/terrabeam/logs/llama-server.log`. Look for memory errors.
- Cause: the model or context does not fit the Mac's memory, or the process was stopped for memory pressure.
- Fix: `--ctx` lower, `--quant` smaller, and close other large apps.

**8. `llama.cpp did not become ready in 30 min; see <log>`.**
- Check: the log's last lines, and Activity Monitor for the process.
- Cause: a very large first load, or a stuck process.
- Fix: retry once, with a smaller context if it repeats.

**9. `terrabeam engines` shows llama.cpp as `CPU build` on an Apple Silicon Mac.**
- Check: `terrabeam engines` first line. It must say `macos-aarch64 Metal`.
- Cause: `--cpu` was given, or the machine was detected as x86_64 (entry 1).
- Fix: remove `--cpu`. Fix the architecture as in entry 1.

## Status

- Built and tested in CI: macOS 15 on arm64 (`ci.yml` runs `cargo test` there). That job runs the unit tests only, and
  no model is started in it.
- Built only: macOS x64 (Intel), built by `release.yml` on `macos-15-intel`. It is not in the CI test job.
- Not run on a Mac for speed in these sources. No speed number is claimed.
- iOS: apps cannot start other programs, so terrabeam will come to iPhone and iPad as a library inside an app (planned).
