# vLLM

vLLM serves Hugging Face weights (safetensors) on NVIDIA GPUs through its OpenAI-compatible server. It is a Python engine:
terrabeam starts `vllm.entrypoints.openai.api_server` from a Python install, and the weights are downloaded by vLLM itself
on the first run. terrabeam picks it when the weights and the context fit in VRAM and vLLM is faster than llama.cpp on this
machine (by measurement, or by the rule of thumb in `terrabeam engines`).

## When terrabeam uses it

vLLM is ranked for every model. The checks run in this order, and the first failing one is the reason shown:

| Reason shown by `terrabeam engines <model>` | Meaning |
|---|---|
| `the looped model runs on the llama.cpp loop runtime only` | a Tablinum loop model |
| `NVIDIA GPUs only here (ROCm and Apple not set up)` | no NVIDIA GPU |
| `compute capability X.Y is below 7.0` | GPU too old |
| `no Hugging Face weights for it (manifest `engines` entry or --hf-repo)` | pass `--hf-repo` or add an `engines` entry |
| `not installed (terrabeam engines install vllm, or TERRABEAM_VLLM=<python>)` | no vLLM install found |
| `X GB of weights + context needed, Y GB of VRAM on N GPU(s)` | does not fit (see the budget below) |
| `vllm <version> installed; weight size unknown (set bytes in the manifest)` | no size for the weights |
| `vllm <version>, <repo> on N GPU(s), a of b GB` | runs |

Fit rule: weights + KV cache at the context asked (f16 bytes per token x context) + 1.5 GB per GPU must fit in 90% of the
smallest free VRAM among the GPUs used. Tensor parallelism is the largest power of two that is at most the number of
visible GPUs.

Score: 1.3 on compute capability 8.0 and up (1.1 below). It is multiplied by GGUF size / weight size when the weights are
larger than the GGUF, so BF16 weights twice the size of a Q8_0 file rank below llama.cpp. A measurement from
`terrabeam bench` replaces the score.

Force it with `--engine vllm`. When it cannot run, the error is `vllm cannot run this model here: <reason>`.

## Install / requirements

- NVIDIA GPU, compute capability 7.0 or newer, and a driver that runs the CUDA build of PyTorch that vLLM installs.
- Hugging Face weights for the model: the manifest's `engines` entry (key `vllm`, or `hf`), or `--hf-repo <repo or folder>`.
- A vLLM install. Use terrabeam's own:

```sh
terrabeam engines install vllm            # latest, into <home>/engines/vllm
terrabeam engines install vllm <version>  # a specific version
```

The install uses `uv` when it is on PATH (venv with Python 3.12, then `uv pip install`), else `python3 -m venv` and pip.
The package brings its own CUDA PyTorch. Or point terrabeam at an existing install with `TERRABEAM_VLLM=<python>`.
Detection order: `TERRABEAM_VLLM`, then `<home>/engines/vllm/bin/python`, then `python3` on PATH. The version comes from the
package metadata.

## How terrabeam starts it

```
<python> -m vllm.entrypoints.openai.api_server --model <repo> [--revision <rev>]
  --host 127.0.0.1 --port <internal> --served-model-name <model name>
  --max-model-len <ctx> --tensor-parallel-size <tp> --gpu-memory-utilization 0.90 --enable-prefix-caching
  [--kv-cache-dtype fp8]              only with --kv q8_0
  [--hf-overrides <json>]             only past the native window (the model's RoPE entry with YaRN)
  <args from the manifest's engines entry> <args after -->
```

- Log: `<home>/logs/vllm.log` (`<home>` is `TERRABEAM_HOME`, else `~/.cache/terrabeam` on Linux).
- Launch line: `terrabeam: starting vllm <version> (<repo>, tensor parallel N, <ctx> tokens), log <path>`.
- Readiness: `GET /health` on the internal port, up to 180 minutes (the first run downloads the weights).
- The proxy rewrites every request's `model` to the manifest's model name, so clients can send any name.
- The process group is stopped on exit: SIGTERM, then SIGKILL after 20 seconds.
- Prefix caching is on, so follow-up turns reuse the prompt cache.

## Options that matter

| Option | Effect |
|---|---|
| `--hf-repo <repo or folder>` | the Hugging Face weights to serve |
| `--ctx <n>` | sets `--max-model-len`; past the native window, the manifest's stretch is applied from the repo's `config.json` |
| `--kv q8_0` | `--kv-cache-dtype fp8` (other `--kv` values are not passed on; TurboQuant types stop the run) |
| `--engine-model` | not used by vLLM; the proxy serves the manifest's name |
| `-- <args>` | appended to vLLM, e.g. `-- --enforce-eager` |
| manifest `engines` entry `revision` | adds `--revision <rev>` to vLLM |

## Commands

```sh
terrabeam engines unsloth/Qwen3-8B-GGUF --hf-repo Qwen/Qwen3-8B      # what vLLM says, and why not
terrabeam run unsloth/Qwen3-8B-GGUF --engine vllm --hf-repo Qwen/Qwen3-8B --ctx 32K
terrabeam run unsloth/Qwen3-8B-GGUF --engine vllm --hf-repo Qwen/Qwen3-8B -- --enforce-eager
TERRABEAM_VLLM=/opt/venvs/vllm/bin/python terrabeam engines <model> --hf-repo <repo>
terrabeam bench unsloth/Qwen3-8B-GGUF --hf-repo Qwen/Qwen3-8B --engines vllm
```

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models` (proxy). Internal vLLM port: `ss -ltnp | grep python` (Linux) or
`lsof -iTCP -sTCP:LISTEN -nP | grep python`, then `curl http://127.0.0.1:<internal>/health`.

1. **Symptom:** `vllm cannot run this model here: not installed (terrabeam engines install vllm, or TERRABEAM_VLLM=<python>)`.
   **Check:** `terrabeam engines install vllm` if you have not; `TERRABEAM_VLLM` if you have one; `python3 -c "import vllm"`.
   **Fix:** install it, or point `TERRABEAM_VLLM` at the Python that has vllm.

2. **Symptom:** `vllm cannot run this model here: no Hugging Face weights for it (manifest `engines` entry or --hf-repo)`.
   **Fix:** add `--hf-repo <repo>`. The repo must hold the safetensors weights, not GGUF files.

3. **Symptom:** `... GB of weights + context needed, ... GB of VRAM on N GPU(s)`.
   **Check:** `nvidia-smi` (free memory on each GPU) and `--ctx`.
   **Fix:** lower `--ctx`, use a smaller model, or free the GPU. A KV cache at f16 is sized from the manifest; `--kv q8_0`
   does not lower this check, since the fit uses the f16 figure.

4. **Symptom:** `vllm <version> installed; weight size unknown (set bytes in the manifest)`.
   **Check:** the manifest's `engines` entry has no `bytes`, and there is no BF16 or F16 GGUF to size from.
   **Fix:** add `"bytes": <size in bytes>` to the `engines` entry for vllm in the manifest.

5. **Symptom:** `vllm exited (<status>) while loading; see <home>/logs/vllm.log`.
   **Check:** `tail -n 80 <home>/logs/vllm.log`; search it for `memory` and `Error`.
   **Cause:** out of memory on load, a bad repo name, or a missing package in the venv (`ModuleNotFoundError`).
   **Fix:** for a missing module, reinstall with `terrabeam engines install vllm`. For memory, lower `--ctx` or use a
   smaller model.

6. **Symptom:** `vllm did not become ready in 180 min; see <home>/logs/vllm.log`.
   **Check:** the log's last lines. If it is still downloading (progress bars for the safetensors files), it is not stuck.
   **Fix:** if the log is idle, stop the run and retry. Check the network first: `curl -sI https://huggingface.co/<repo>`.

7. **Symptom:** `start vllm with <python>: No such file or directory` (or a similar OS error).
   **Check:** `ls -l <python>`; the path comes from `TERRABEAM_VLLM` or `<home>/engines/vllm/bin/python`.
   **Fix:** reinstall with `terrabeam engines install vllm`, or fix `TERRABEAM_VLLM`.

8. **Symptom:** `<ctx> tokens need the yarn stretch, which needs <repo>'s config.json`.
   **Check:** `curl -sI https://huggingface.co/<repo>/resolve/main/config.json`.
   **Cause:** a context past the native window was asked, and the config could not be read.
   **Fix:** restore access to the repo, or ask for a context within the native window.

9. **Symptom:** `the <kv> KV cache is a llama.cpp cache type; vllm has no TurboQuant caches (run with --engine llama.cpp)`.
   **Fix:** run with `--engine llama.cpp` for TurboQuant, or use `--kv q8_0` with vLLM. See ../turboterrakv.md.

10. **Symptom:** `terrabeam: --kv-disk is a llama.cpp feature; vllm keeps its caches itself`.
    **Cause:** `--kv-disk` is ignored for this engine. This is information, not a failure.

## Status

- **Tested end to end:** vLLM 0.34 on NVIDIA.
- **Measured in the README bench table:** vLLM 0.34, Qwen3-0.6B BF16 on one RTX A2000 12 GB: 1,917 turn tok/s, prefill
  16,900 tok/s, decode 145 tok/s, follow-up first token 0.05 s (llama.cpp CUDA on the same card: 2,109 turn tok/s).
