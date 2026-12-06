# SGLang

SGLang serves Hugging Face weights (safetensors) on NVIDIA GPUs through its OpenAI-compatible server, with a radix cache
for prefixes. Like vLLM, it is a Python engine: terrabeam starts `sglang.launch_server` from a Python install, and SGLang
downloads the weights on the first run. It is the first choice among the Python engines on NVIDIA GPUs from compute
capability 8.0, so it is ranked above vLLM when both can run.

## When terrabeam uses it

The checks are the same as for vLLM (see [vllm.md](vllm.md)), and they run in the same order. The reasons `terrabeam engines
<model>` can show for SGLang are these:

| Reason | Meaning |
|---|---|
| `the looped model runs on the llama.cpp loop runtime only` | Tablinum loop model |
| `NVIDIA GPUs only here (ROCm and Apple not set up)` | no NVIDIA GPU |
| `compute capability X.Y is below 7.0` | GPU too old |
| `no Hugging Face weights for it (manifest `engines` entry or --hf-repo)` | add `--hf-repo` |
| `not installed (terrabeam engines install sglang, or TERRABEAM_SGLANG=<python>)` | no SGLang install found |
| `X GB of weights + context needed, Y GB of VRAM on N GPU(s)` | does not fit |
| `sglang <version> installed; weight size unknown (set bytes in the manifest)` | no size for the weights |
| `sglang <version>, <repo> on N GPU(s), a of b GB` | runs |

Fit rule: weights + f16 KV for the context + 1.5 GB per GPU must fit in **85%** of the smallest free VRAM among the GPUs used
(vLLM uses 90%). Tensor parallelism is the largest power of two at most the number of visible GPUs.

Score: 1.4 on compute capability 8.0 and up (1.0 below), times GGUF size / weight size when the weights are larger than the
GGUF. A measurement from `terrabeam bench` replaces the score.

Force it with `--engine sglang`. When it cannot run, the error is `sglang cannot run this model here: <reason>`.

## Install / requirements

- NVIDIA GPU, compute capability 7.0 or newer (8.0 for the top rank), and a driver that runs the CUDA build of PyTorch.
- Hugging Face weights: the manifest's `engines` entry (key `sglang`, or `hf`), or `--hf-repo`.
- A SGLang install. Use terrabeam's own:

```sh
terrabeam engines install sglang          # sglang[all] into <home>/engines/sglang
terrabeam engines install sglang <version> # sglang==<version>
```

The install is the same as vLLM's: `uv` when it is on PATH, else `python3 -m venv` and pip. Or set `TERRABEAM_SGLANG=<python>`.
Detection order: `TERRABEAM_SGLANG`, then `<home>/engines/sglang/bin/python`, then `python3` on PATH.

## How terrabeam starts it

```
<python> -m sglang.launch_server --model-path <repo> [--revision <rev>]
  --host 127.0.0.1 --port <internal> --served-model-name <model name>
  --context-length <ctx> --tp <tp> --mem-fraction-static 0.85
  [--kv-cache-dtype fp8_e5m2]                    only with --kv q8_0
  [--json-model-override-args <json>]            only past the native window (YaRN in the model's RoPE entry)
  [--disable-custom-all-reduce]                  when tp > 1 and no GPU is an H100, H200, A100, B200 or GB200
  <args from the manifest's engines entry> <args after -->
```

- The `--disable-custom-all-reduce` rule exists because the custom all-reduce needs NVLink or peer access. PCIe cards
  (L40S, RTX) hang or fail without it. Multi-GPU runs on PCIe cards therefore get the flag.
- Log: `<home>/logs/sglang.log`. Launch line: `terrabeam: starting sglang <version> (<repo>, tensor parallel N, <ctx>
  tokens), log <path>`.
- Readiness: `GET /health` on the internal port, up to 180 minutes.
- The proxy rewrites every request's `model` to the manifest's model name.
- The process group is stopped on exit: SIGTERM, then SIGKILL after 20 seconds.

## Options that matter

| Option | Effect |
|---|---|
| `--hf-repo <repo or folder>` | the Hugging Face weights |
| `--ctx <n>` | sets `--context-length`; past the native window, the stretch goes in `--json-model-override-args` |
| `--kv q8_0` | `--kv-cache-dtype fp8_e5m2` (other `--kv` values are not passed on; TurboQuant types stop the run) |
| manifest `engines` entry `revision` | adds `--revision <rev>` |
| `-- <args>` | appended after terrabeam's flags. Do not repeat a flag terrabeam already sets (`--tp`, `--context-length`, `--mem-fraction-static`) |

## Commands

```sh
terrabeam engines unsloth/Qwen3-8B-GGUF --hf-repo Qwen/Qwen3-8B        # ranking, including sglang and why
terrabeam run unsloth/Qwen3-8B-GGUF --engine sglang --hf-repo Qwen/Qwen3-8B --ctx 32K
terrabeam run unsloth/Qwen3-8B-GGUF --engine sglang --hf-repo Qwen/Qwen3-8B --dry-run
TERRABEAM_SGLANG=/opt/venvs/sglang/bin/python terrabeam engines <model> --hf-repo <repo>
terrabeam bench unsloth/Qwen3-8B-GGUF --hf-repo Qwen/Qwen3-8B --engines sglang,llama.cpp
```

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models`. Internal SGLang port: `ss -ltnp | grep python` (Linux), then
`curl http://127.0.0.1:<internal>/health`. To see the exact launch line, use `ps -o args= -p <pid>`.

1. **Symptom:** `sglang cannot run this model here: not installed (terrabeam engines install sglang, or TERRABEAM_SGLANG=<python>)`.
   **Fix:** `terrabeam engines install sglang`, or set `TERRABEAM_SGLANG` to a Python that has `sglang`.

2. **Symptom:** `sglang cannot run this model here: ... GB of weights + context needed, ... GB of VRAM on N GPU(s)`.
   **Check:** `nvidia-smi` for free memory. Note the 85% budget: a card that vLLM fits may not fit SGLang.
   **Fix:** lower `--ctx`, use a smaller model, or free the GPU.

3. **Symptom:** the run hangs after `starting sglang` on a multi-GPU PCIe machine.
   **Check:** `ps -o args= -p <pid>` for the launch line; it must end with `--disable-custom-all-reduce`. The flag is only added
   when no GPU name contains H100, H200, A100, B200 or GB200.
   **Fix:** terrabeam adds the flag itself on multi-GPU runs without an NVLink-class GPU. If it is missing, the run has one
   GPU (tensor parallel 1) or the GPU name matched the list. Do not add it again by hand on a run where the launch line
   already has it. If the hang continues on a multi-GPU PCIe machine, use `--engine llama.cpp` for this model.

4. **Symptom:** `sglang exited (<status>) while loading; see <home>/logs/sglang.log`.
   **Check:** `tail -n 80 <home>/logs/sglang.log`; search for `memory` and `Error`.
   **Cause:** out of memory, a bad `--json-model-override-args` (past the native window), or a missing package.
   **Fix:** lower `--ctx`; for a missing module, reinstall with `terrabeam engines install sglang`.

5. **Symptom:** `sglang did not become ready in 180 min; see <home>/logs/sglang.log`.
   **Check:** the log is still moving (downloads, compilation) or it is idle.
   **Fix:** if idle, stop and retry with `--dry-run` first. Test network access to Hugging Face with
   `curl -sI https://huggingface.co/<repo>`.

6. **Symptom:** `<ctx> tokens need the yarn stretch, which needs <repo>'s config.json`.
   **Fix:** restore access to the repo, or request a context inside the native window.

7. **Symptom:** `sglang <version> installed; weight size unknown (set bytes in the manifest)`.
   **Fix:** add `"bytes": <size>` to the manifest's `engines` entry for `sglang` (or `hf`).

8. **Symptom:** `the <kv> KV cache is a llama.cpp cache type; sglang has no TurboQuant caches (run with --engine llama.cpp)`.
   **Fix:** use `--engine llama.cpp` for TurboQuant (see ../turboterrakv.md), or `--kv q8_0` with SGLang.

9. **Symptom:** `start sglang with <python>: <OS error>`.
   **Check:** `ls -l <python>`; the path is `TERRABEAM_SGLANG` or `<home>/engines/sglang/bin/python`.
   **Fix:** reinstall or correct the variable.

## Status

- **Tested end to end:** SGLang on NVIDIA.
- **Measured in the README bench table:** SGLang (BF16, 16.4 GB) for Qwen3-8B on one L40S 48 GB: 643 turn tok/s, prefill
  10,457 tok/s, decode 45.6 tok/s, follow-up first token 0.12 s. llama.cpp CUDA (Q8_0, 8.7 GB) on the same card: 955 turn
  tok/s. With BF16 weights twice the size of the GGUF, llama.cpp decodes faster on this card.
- The SGLang version used for that row is not recorded in the README.
