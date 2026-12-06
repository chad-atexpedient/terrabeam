# Android phones and tablets (Termux)

On an Android phone or tablet, terrabeam runs inside Termux as an arm64 program. It uses the Android llama.cpp build. On
a Qualcomm chip with an Adreno GPU it uses the Snapdragon build, which runs on the GPU through OpenCL. Otherwise it runs
on the CPU. Memory is the phone's RAM, shared by the system and every app, so budgets are tight. For Snapdragon on
desktop Linux, see [snapdragon-linux.md](snapdragon-linux.md).

## What terrabeam detects (how, and the exact line to look for)

terrabeam reads the OS as `android`. The Adreno check is one `getprop` call:

- `getprop ro.soc.manufacturer` prints a name containing `QTI` or `Qualcomm`: the accelerator is `Adreno`, and the GPU is
  named `Qualcomm Adreno (unified)`.
- Otherwise, or when `getprop` cannot be run: the machine is the CPU, unless `vulkaninfo` finds a GPU. The Vulkan case still
  fetches the Android build (no separate Vulkan asset exists for Android).

RAM comes from `/proc/meminfo`. The first stderr line of `terrabeam run` (or `terrabeam engines`) looks like this:

```
android-aarch64 Adreno, Qualcomm Adreno (unified) <85% of RAM> GB RAM <RAM> GB
android-aarch64 Cpu, no GPU RAM <RAM> GB
```

`android-aarch64` is the mark to look for. `Adreno` with `(unified)` means the Snapdragon path.

## Install (exact command)

In Termux:

```sh
pkg install curl && curl -fsSL https://raw.githubusercontent.com/chadstthomas-svg/terrabeam/master/install.sh | sh
```

`install.sh` detects Termux with `uname -o` (`Android`) and maps `aarch64` to the `aarch64-linux-android` release archive.
The binary goes to `$HOME/.local/bin` (override with `TERRABEAM_BIN`). If that folder is not on PATH, the installer prints
`add it to your PATH:  export PATH="$BIN:$PATH"`. Add that line to your Termux shell profile.

Other 32-bit or non-aarch64 Android devices stop with
`terrabeam: no prebuilt binary for Android-<arch>; try: cargo install --git https://github.com/chadstthomas-svg/terrabeam terrabeam`.
That is not a supported path here.

## What runs (the llama.cpp asset names in preference order from llama_asset_prefs, the engines that can rank)

`<tag>` is the llama.cpp release tag, `b13002` by default.

| Accelerator | Preference order |
|---|---|
| Adreno (Qualcomm) | `llama-<tag>-bin-android-arm64-snapdragon.tar.gz`, then `llama-<tag>-bin-android-arm64.tar.gz` |
| CPU, or anything else | `llama-<tag>-bin-android-arm64.tar.gz` |

If the release lacks the Snapdragon archive, the downloader prints
`terrabeam: <repo>@<tag> has no llama-<tag>-bin-android-arm64-snapdragon.tar.gz; using llama-<tag>-bin-android-arm64.tar.gz`.

Engines that can rank (from `engine::rank`):

- **llama.cpp** (score 1.0): `Adreno OpenCL build, GGUF` on the Snapdragon path, or `CPU build, GGUF` (score 0.3) on the CPU.
- vulkan, vLLM, SGLang and xe-serve do not rank on Android.

## Memory (how VRAM / unified memory / RAM are budgeted; what --ctx, --kv, --ssd, --kv-disk do here)

- Snapdragon (Adreno, unified): the pool is 85% of RAM. Free is 85% of `MemAvailable`. Budget = free x 95%, minus 1 GiB. The
  fit note says `fitted to <N> GB free VRAM`.
- CPU: the budget is 80% of available RAM, minus 2 GiB. The note says `fitted to <N> GB available RAM`. The quant is chosen
  from RAM (see the CPU guide, [cpu-only-x64.md](cpu-only-x64.md)).
- `--ctx` sets the context. When the fit note shows the pool is short, ask for less than the default (`--ctx 8K` is an
  example of a value to try).
- `--ssd` reads the model from storage as it runs. The disk note is printed when the model is larger than the RAM budget
  allows, and the disk type it names may be `disk` (unknown) on Android.
- `--kv-disk` keeps long conversations' caches in `<home>/kv`. `--kv-disk-gb` caps that space (default 64).

Storage: there is no storage limit in terrabeam's code. Models and llama.cpp builds live under `TERRABEAM_HOME`. Termux's
`$HOME` is inside the app's private storage. Set `TERRABEAM_HOME` to a folder on a disk with room if the default is full.

## Commands (3-6 example commands)

```sh
terrabeam engines                                          # the android line, then engines
uname -m && getprop ro.soc.manufacturer                    # aarch64, and the SoC maker (QTI or Qualcomm means Adreno)
df -h "$HOME"                                              # free space before a download
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --dry-run     # plan: the asset, the quant, the context
terrabeam run tablinum/Moon-Beam-8B-A1B-GGUF --ctx 8K --cpu  # a small context on the CPU build
```

## Debugging (for agents)

**1. `terrabeam: no prebuilt binary for Android-<arch>; try: cargo install ...` at install time.**
- Check: `uname -m`.
- Cause: the phone's userland is 32-bit (for example `armv7l` or `armv8l`), or the arch is not `aarch64`.
- Fix: this device is not supported. Use a 64-bit Termux, or skip terrabeam on this phone.

**2. The machine line says `android-aarch64 Cpu, no GPU` on a Qualcomm phone.**
- Check: `getprop ro.soc.manufacturer`. The output must contain `QTI` or `Qualcomm`.
- Cause: the output does not match, or `getprop` is not on the PATH inside Termux, so the check could not run.
- Fix: run `getprop` by its full path (usually `/system/bin/getprop`) to confirm the value. If the value is correct, check that
  the `getprop` path is on PATH, then run again.

**3. `terrabeam: <repo>@<tag> has no llama-<tag>-bin-android-arm64-snapdragon.tar.gz; using llama-<tag>-bin-android-arm64.tar.gz`.**
- Check: the line, and `terrabeam run <model> --dry-run`.
- Cause: the release has no Snapdragon Android archive. The CPU archive is used.
- Fix: use a release with the Snapdragon archive, or `--llama-server <path>` (or `TERRABEAM_LLAMA_SERVER`) to your own build.

**4. `error while loading shared libraries` when you run llama-server by hand.**
- Check: `ls $HOME/.cache/terrabeam/llama.cpp/` (the default under `$HOME/.cache`; the `log` line printed when the model
  starts shows the real path, so use that).
- Cause: terrabeam sets `LD_LIBRARY_PATH` for the server it starts, not for your shell.
- Fix: `export LD_LIBRARY_PATH=<llama.cpp folder for the asset>:$LD_LIBRARY_PATH` (the folder is the asset name without
  `.tar.gz`, for example `llama-<tag>-bin-android-arm64`).

**5. A download stops with `<file>: got <N> bytes, expected <S> (kept ... to resume)`.**
- Check: free space (`df -h "$HOME"`) and the network.
- Cause: the download was interrupted, or storage is full. The partial file is kept, so the next run resumes it.
- Fix: free space, then run the same command again.

**6. `llama.cpp exited (<status>) while loading; see <home>/logs/llama-server.log`.**
- Check: `tail -n 60` of that log. Look for memory errors.
- Cause: Android stopped the process, or the model and context did not fit the RAM the system gave Termux.
- Fix: a smaller `--ctx` (`--ctx 8K`), a smaller `--quant`, and keep Termux in the foreground while the model loads.

**7. `add it to your PATH:  export PATH="$BIN:$PATH"` after the install.**
- Check: `command -v terrabeam`.
- Cause: the install folder is not on PATH in this shell.
- Fix: add the export line to your Termux shell profile, then open a new session.

**8. `terrabeam engines` shows `vulkan` and `vLLM` rows as `no`.**
- Check: `terrabeam engines` (the machine line).
- Cause: this is expected. Those engines are for NVIDIA GPUs, and the Adreno path uses llama.cpp.
- Fix: none. Use the llama.cpp row.

## Status

- Built in CI: the `aarch64-linux-android` archive is built by `release.yml` with the Android NDK, and `ci.yml` runs an NDK
  build of the same target. No test runs on a phone.
- Not run on an Android phone or tablet. Snapdragon (Adreno) and CPU paths are both listed as not yet run.
- No speed number is claimed for Android.
- iOS: apps cannot start other programs, so terrabeam will come to iPhone and iPad as a library inside an app (planned).
