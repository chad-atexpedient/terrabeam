# xe-serve

xe-serve (github.com/SergiioB/xe-serve) is a native Level Zero inference engine for Intel Arc Xe2 (Battlemage) GPUs. It
serves XeBit checkpoints: Hugging Face weights in xe-serve's own quantized format, not GGUF and not the ordinary
safetensors. terrabeam installs it, starts `xe-serve serve`, and fronts it with the proxy. On an Arc Xe2 machine it ranks
above llama.cpp's Vulkan build when it can run the model.

Status: **not yet run on Arc hardware** by terrabeam's tests. See the Status section at the end.

## When terrabeam uses it

xe-serve is ranked on machines with an Intel Arc Xe2 GPU (PCI device IDs 0xE2xx: Arc B570, B580, Pro B50, B60, B65, B70, per
the README). Its rule-of-thumb score is 1.5, above llama.cpp's Vulkan build (0.8) and the native llama.cpp build (1.0), so
it is picked by `auto` when it can run the model.

The checks run in this order. The first one that fails is the reason shown by `terrabeam engines <model>`:

| Reason | Meaning |
|---|---|
| `the looped model runs on the llama.cpp loop runtime only` | Tablinum loop model |
| `no Intel Arc Xe2 GPU` | no Battlemage device found |
| `no XeBit weights for it (manifest `engines` entry "xe-serve", or --hf-repo)` | the weights are not known |
| `no context stretch on xe-serve (<n> tokens asked, native <m>)` | a context past the native window was asked |
| `not installed (terrabeam engines install xe-serve, or TERRABEAM_XE_SERVE=<binary>)` | no xe-serve binary |
| `X GB of weights + context needed, Y GB of VRAM on N Arc GPU(s)` | does not fit |
| `xe-serve <version>, <repo> on N Arc GPU(s), X of Y GB` | runs |
| `xe-serve <version>, <repo> on N Arc GPU(s), size not known (xe-serve checks it when loading)` | runs; `--hf-repo` size unknown |

Weights: the manifest's `engines` entry with the key `xe-serve`, or `--hf-repo`. The `hf` entry used by vLLM and SGLang is
not used, because those are not XeBit weights.

Fit: weights + f16 KV for the context + about 1.07 GB per GPU must fit in the VRAM of the GPUs used. Tensor parallelism is 2
with two or more Arc GPUs, else 1.

Force it with `--engine xe-serve` (aliases `xe`, `xeserve`, `arc`). When it cannot run, the error is
`xe-serve cannot run this model here: <reason>`.

## Install / requirements

- An Intel Arc Xe2 GPU, with its Level Zero (oneAPI) packages. terrabeam's build step names the missing packages.
- git, bash, and the CMake toolchain that xe-serve's `install.sh` needs.
- Build terrabeam's own copy:

```sh
terrabeam engines install xe-serve          # tag v0.4.2 (the release terrabeam was written against)
terrabeam engines install xe-serve <tag>    # another tag
```

What the install does: clones the tag (`git clone --depth 1 --branch <tag>`) into `<home>/engines/xe-serve`, runs
`bash install.sh` there (CMake build and the Xe2 kernels), then checks that `<home>/engines/xe-serve/build/xe-serve` runs.
On success it prints `terrabeam: xe-serve <version> built in <dir> (<GPU names or "no Intel Arc Xe2 GPU found">;
terrabeam engines <model> now ranks it)`.

Binary lookup order: `TERRABEAM_XE_SERVE` (the binary), then `<home>/engines/xe-serve/build/xe-serve`, then `xe-serve` on PATH.
The version is the second word of `xe-serve --version`.

GPU lookup: `xe-serve --list-devices` lines (name, VRAM in GiB), else `/sys/class/drm` on Linux (vendor 0x8086, device
0xE2xx, no VRAM figure).

## How terrabeam starts it

```
<xe-serve> serve --model <weights dir> --host 127.0.0.1 --port <internal> --served-model-name <model name>
  --max-seq <ctx> --no-update-check [--tp 2] <args from the manifest's engines entry> <args after -->
```

- The weights are a Hugging Face snapshot in the terrabeam cache, or the folder itself when `--hf-repo` is a directory.
- The context is `--ctx` when given; otherwise the model's context, capped at 131072.
- No `--kv` flag is passed to xe-serve, and no context stretch. A context past the native window is refused by the ranking.
- Log: `<home>/logs/xe-serve.log`. Launch line: `terrabeam: starting xe-serve <version> (<repo>, tensor parallel N, <ctx>
  tokens), log <path>`.
- Readiness: `GET /health` on the internal port, up to 180 minutes.
- The proxy rewrites each request's `model` to the manifest's model name. The process group stops on exit.

## Options that matter

| Option | Effect |
|---|---|
| `--engine xe-serve` | force the engine |
| `--hf-repo <repo or folder>` | the XeBit checkpoint |
| `--ctx <n>` | the context xe-serve loads with (`--max-seq`) |
| `-- <args>` | appended after terrabeam's flags (`--no-update-check` is already passed; do not repeat it) |
| env `TERRABEAM_XE_SERVE` | the xe-serve binary to use |

`--kv` and `--kv-disk` do not apply: terrabeam prints `--kv-disk is a llama.cpp feature; xe-serve keeps its caches itself`.

## Commands

```sh
terrabeam engines                                                         # prints the Intel Arc line when xe-serve is built or an Arc GPU is found
terrabeam engines expedient-ai/CTRL-35B-A3B-XeBit4 --hf-repo expedient-ai/CTRL-35B-A3B-XeBit4
terrabeam engines install xe-serve
terrabeam run <model> --engine xe-serve --hf-repo expedient-ai/CTRL-35B-A3B-XeBit4 --dry-run
TERRABEAM_XE_SERVE=/opt/xe-serve/build/xe-serve terrabeam run <model> --engine xe-serve --hf-repo <XeBit repo>
terrabeam bench <model> --engines xe-serve,vulkan --hf-repo <XeBit repo>
```

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models`. Internal port: `ss -ltnp | grep xe-serve`, then
`curl http://127.0.0.1:<internal>/health`. Device check: `xe-serve --list-devices`, or
`cat /sys/class/drm/card*/device/device` (Xe2 cards show `0xe2..`).

1. **Symptom:** `xe-serve cannot run this model here: no Intel Arc Xe2 GPU`.
   **Check:** `terrabeam engines` prints `Intel Arc: no Xe2 GPU` when xe-serve is built but no GPU is found (with neither
   xe-serve nor an Arc GPU, it prints no Arc line). Compare the device ID in sysfs.
   **Cause:** no Battlemage device, or a device with another PCI ID.
   **Fix:** nothing to do on other hardware; use the Vulkan or native llama.cpp engine.

2. **Symptom:** `xe-serve cannot run this model here: no XeBit weights for it (manifest `engines` entry "xe-serve", or --hf-repo)`.
   **Fix:** pass `--hf-repo <XeBit repo>`, or add an `engines` entry with the key `xe-serve` to the manifest. A vLLM or
   SGLang repo is not valid here.

3. **Symptom:** `xe-serve cannot run this model here: not installed (...)`.
   **Check:** `ls <home>/engines/xe-serve/build/xe-serve`; `xe-serve --version`.
   **Fix:** `terrabeam engines install xe-serve`, or set `TERRABEAM_XE_SERVE`.

4. **Symptom:** `install.sh finished but <home>/engines/xe-serve/build/xe-serve does not run`.
   **Check:** the output of `bash install.sh` in `<home>/engines/xe-serve` (run it there by hand to see the error); the
   Level Zero packages it names when they are missing.
   **Fix:** install the packages it names, then run `terrabeam engines install xe-serve` again.

5. **Symptom:** `git failed (...)` or `bash failed (...)` during `terrabeam engines install xe-serve`.
   **Check:** the command printed above the failure (`terrabeam: git clone --depth 1 --branch <tag> ...`).
   **Fix:** fix the network or the tools, then run it again. A second run fetches the tag into the existing clone.

6. **Symptom:** `xe-serve cannot run this model here: <GB> GB of weights + context needed, <GB> GB of VRAM on N Arc GPU(s)`.
   **Check:** the `--list-devices` VRAM figures.
   **Fix:** a smaller `--ctx`, a smaller XeBit checkpoint, or a second Arc GPU (two GPUs use tensor parallelism 2).

7. **Symptom:** `no context stretch on xe-serve (<n> tokens asked, native <m>)`.
   **Fix:** use `--ctx` at or below the native window, or run the model on another engine (`--engine llama.cpp`).

8. **Symptom:** `xe-serve exited (<status>) while loading; see <home>/logs/xe-serve.log`.
   **Check:** `tail -n 80 <home>/logs/xe-serve.log`. Look for device or memory errors.
   **Fix:** lower `--ctx`; confirm the weights folder is complete (re-run to fetch it again).

9. **Symptom:** `xe-serve did not become ready in 180 min; see <home>/logs/xe-serve.log`.
   **Fix:** check the log for progress; if it is idle, stop and retry.

## Status

- **Not yet run:** xe-serve on Intel Arc hardware. The ranking, the install steps and the command line are written from the
  sources (terrabeam 0.7, xe-serve tag v0.4.2), and no speed figure is published for it.
- Treat every step above as unverified on a real Arc machine until a run is recorded here.
