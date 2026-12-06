# TensorRT-LLM (trtllm-serve)

TensorRT-LLM is NVIDIA's engine for building and serving optimized LLMs. Its `trtllm-serve` command serves an
OpenAI-compatible API from Hugging Face weights. terrabeam runs it as a preset: `terrabeam run <model> --engine trtllm`
starts `trtllm-serve` on an internal port, waits until it answers, and puts the engram, memory and ledger proxy in front
of it.

Status: **not yet run** by terrabeam's tests. See the Status section at the end.

## When terrabeam uses it

TensorRT-LLM is never chosen by `auto`. Use `--engine trtllm`. The aliases `tensorrt-llm`, `tensorrt`, `trt-llm` and
`trtllm-serve` also work. In `terrabeam engines <model>` it appears under "other runtimes":

| Line | Meaning |
|---|---|
| `trtllm found (<path>): NVIDIA TensorRT-LLM (trtllm-serve), Hugging Face weights` | `trtllm-serve` is on PATH or in `<home>/engines/trtllm/bin` |
| `trtllm not installed (trtllm-serve): NVIDIA TensorRT-LLM (trtllm-serve), Hugging Face weights` | not found |

The preset does not check for an NVIDIA GPU. It is meant for NVIDIA machines.

## Install / requirements

- An NVIDIA GPU, and a TensorRT-LLM install that provides `trtllm-serve`. Follow NVIDIA's TensorRT-LLM instructions for
  your platform. terrabeam does not install it.
- Put `trtllm-serve` on PATH, or at `<home>/engines/trtllm/bin/trtllm-serve`.
- Hugging Face weights for the model: the manifest's `engines` entry with the key `trtllm` (or `hf`), or `--hf-repo <repo or
  folder>`. Without one, the run stops with `trtllm runs Hugging Face weights and <model> names none: --hf-repo <repo or folder>`.

No GGUF is downloaded for this preset, since its template has no `{model}`.

## How terrabeam starts it

Template (from `runtime.rs`):

```
trtllm-serve {hf} --host 127.0.0.1 --port {port} --max_seq_len {ctx}
```

- `{hf}` is the repo id or folder. `{ctx}` is the context terrabeam asked for: `--ctx`, else the model's context, capped at
  131072.
- No environment is set. Served name: `{hf}`. Every request's `model` is rewritten to the repo id.
- Log: `<home>/logs/trtllm.log`. Launch line: `terrabeam: starting trtllm: <path> <args>, log <path>`.
- Readiness: `GET /health`, then `GET /v1/models`, every 500 ms, up to 180 minutes. A first run can compile the engine for a
  long time, so the limit is long.
- Arguments after `--` are appended.
- The process group is stopped when terrabeam stops: SIGTERM, then SIGKILL after 20 seconds.

## Options that matter

| Option | Effect |
|---|---|
| `--engine trtllm` | use the preset |
| `--hf-repo <repo or folder>` | the Hugging Face weights |
| `--ctx <n>` | sets `--max_seq_len` |
| `--engine-model <name>` | rewrite requests to a name other than the repo id |
| `--engine-cmd "<line>"` | your own command, with `{hf}`, `{port}`, `{ctx}` filled in |
| `-- <args>` | appended to `trtllm-serve` |

## Commands

```sh
terrabeam engines <model> --hf-repo <repo>                           # trtllm under other runtimes
terrabeam run <model> --engine trtllm --hf-repo <repo> --dry-run     # the engine line; no start
terrabeam run <model> --engine trtllm --hf-repo <repo> --ctx 32K
terrabeam run <model> --engine-cmd "trtllm-serve {hf} --host 127.0.0.1 --port {port}" --hf-repo <repo>
```

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models`. Internal port: `ss -ltnp | grep trtllm` (Linux), then
`curl http://127.0.0.1:<internal>/health`. Check the program with `which trtllm-serve`.

1. **Symptom:** `trtllm runs Hugging Face weights and <model> names none: --hf-repo <repo or folder>`.
   **Fix:** pass `--hf-repo <repo or folder>`, or add the `trtllm` (or `hf`) entry to the manifest's `engines`.

2. **Symptom:** `start trtllm (trtllm-serve): install it, or give its command line with --engine-cmd`.
   **Check:** `which trtllm-serve`; `trtllm-serve --help` in the environment where TensorRT-LLM is installed.
   **Fix:** put the program on PATH, link it into `<home>/engines/trtllm/bin/`, or use `--engine-cmd` with its full path.

3. **Symptom:** `trtllm exited (<status>) while loading; see <home>/logs/trtllm.log`.
   **Check:** `tail -n 120 <home>/logs/trtllm.log`. Look for the first error line (`grep -n -i error <log>`).
   **Cause:** the weights are not a format TensorRT-LLM reads, the GPU is too small, or a driver or CUDA version mismatch.
   **Fix:** test the repo with `trtllm-serve <repo>` by hand; check `nvidia-smi` for free memory; lower `--ctx`.

4. **Symptom:** `trtllm did not become ready in 180 min; see <home>/logs/trtllm.log`.
   **Check:** whether the log still shows engine build or download progress. A first build is slow.
   **Fix:** let it finish if progress continues; otherwise stop and retry with a smaller `--ctx`.

5. **Symptom:** a request fails because `model` does not match.
   **Check:** the proxy rewrites `model` to `{hf}`, so the client may send any name. A custom `--engine-cmd` without a
   served name keeps the client's name.
   **Fix:** use `--engine-model <name>` with `--engine-cmd`, or check the name with `curl http://127.0.0.1:<port>/v1/models`.

6. **Symptom:** `<ctx> tokens` is refused by the server, or the context is short.
   **Cause:** terrabeam only passes `--max_seq_len`. Any other limit comes from the server, which reports it in its log.
   **Fix:** read the limit from the log (`grep -n -i "max" <home>/logs/trtllm.log`), and set the engine's own options with
   `-- <args>` or `--engine-cmd`.

7. **Symptom:** `terrabeam: warning: --ctx <n> is past the <m> tokens <model> supports`.
   **Fix:** a smaller `--ctx`, or `--ctx max`.

## Status

- **Not yet run:** the trtllm preset. Its command line comes from `runtime.rs` and has not been exercised by terrabeam's
  tests on NVIDIA hardware.
- No speed figure is published for TensorRT-LLM through terrabeam.
