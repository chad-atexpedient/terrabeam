# MLX (mlx-lm)

MLX is Apple's array framework. `mlx-lm` ships `mlx_lm.server`, an OpenAI-compatible server for MLX weights on Apple
Silicon. terrabeam runs it as a preset: `terrabeam run <model> --engine mlx` starts `mlx_lm.server` on an internal port,
waits until it answers, and puts the engram, memory and ledger proxy in front of it. The weights are MLX weights (a
Hugging Face repo or a local folder), not GGUF.

Status: **not yet run** by terrabeam's tests. See the end of this guide.

## When terrabeam uses it

MLX is never chosen by `auto`. Use `--engine mlx` (or `--engine mlx-lm`, `--engine mlx_lm`). `terrabeam engines <model>` lists
it under "other runtimes":

| Line | Meaning |
|---|---|
| `mlx found (<path>): Apple MLX (mlx-lm) on Apple Silicon; MLX weights from the manifest's engines.mlx, else --hf-repo` | `mlx_lm.server` is on PATH or in `<home>/engines/mlx/bin` |
| `mlx not installed (mlx_lm.server): ...` | not found |

The preset does not check the platform. It is meant for Apple Silicon Macs.

## Install / requirements

- A Mac with Apple Silicon.
- `mlx-lm` installed so that `mlx_lm.server` runs. terrabeam does not install it. Install it into any Python environment
  and put that environment's `bin` on PATH, or link the `mlx_lm.server` program into `<home>/engines/mlx/bin/`.
- MLX weights for the model: the manifest's `engines` entry with the key `mlx` (or `hf`), or `--hf-repo <repo or folder>`.
  Without any of these, the run stops at once with `mlx runs Hugging Face weights and <model> names none: --hf-repo <repo or folder>`.

terrabeam does not download a GGUF for this preset, since the command line has no `{model}` placeholder.

## How terrabeam starts it

Template (from `runtime.rs`):

```
mlx_lm.server --model {hf} --host 127.0.0.1 --port {port}
```

- `{hf}` is the repo id or folder from `--hf-repo` or the manifest.
- The template has no `{ctx}`, so `--ctx` is not passed to `mlx_lm.server`. Add context options with `--engine-cmd` if your
  build has them.
- No environment is set.
- Served name: `{hf}`. Every request's `model` is rewritten to the repo id, so clients can send any name.
- Log: `<home>/logs/mlx.log`. Launch line: `terrabeam: starting mlx: <path> <args>, log <path>`.
- Readiness: `GET /health`, then `GET /v1/models`, every 500 ms, up to 180 minutes.
- Arguments after `--` are appended.

## Options that matter

| Option | Effect |
|---|---|
| `--engine mlx` | use the preset |
| `--hf-repo <repo or folder>` | the MLX weights (a local folder is used as is) |
| `--engine-cmd "<line>"` | your own command line; `{hf}` and `{port}` are filled in the same way |
| `--engine-model <name>` | a different served name than the repo id |
| `-- <args>` | appended to `mlx_lm.server` |

## Commands

```sh
terrabeam engines <model> --hf-repo mlx-community/<repo>            # mlx listed under other runtimes
terrabeam run <model> --engine mlx --hf-repo mlx-community/<repo> --dry-run
terrabeam run <model> --engine mlx --hf-repo mlx-community/<repo>
terrabeam run <model> --engine-cmd "mlx_lm.server --model {hf} --host 127.0.0.1 --port {port}" --hf-repo <repo>
```

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models`. Internal port: `lsof -iTCP -sTCP:LISTEN -nP | grep mlx` (macOS), then
`curl http://127.0.0.1:<internal>/health`. Check the program first: `which mlx_lm.server`.

1. **Symptom:** `mlx runs Hugging Face weights and <model> names none: --hf-repo <repo or folder>`.
   **Fix:** pass `--hf-repo <repo or folder>`, or add an `engines` entry with the key `mlx` to the manifest.

2. **Symptom:** `start mlx (mlx_lm.server): install it, or give its command line with --engine-cmd`.
   **Check:** `which mlx_lm.server`, and `python -m mlx_lm.server --help` in the environment where you installed `mlx-lm`.
   **Fix:** put `mlx_lm.server` on PATH, link it into `<home>/engines/mlx/bin/`, or use `--engine-cmd` with its full path.

3. **Symptom:** `mlx exited (<status>) while loading; see <home>/logs/mlx.log`.
   **Check:** `tail -n 80 <home>/logs/mlx.log`.
   **Cause:** the repo id is wrong, the weights did not download, or `mlx-lm` is too old for the model.
   **Fix:** test the repo with `mlx_lm.server --model <repo>` on its own; update `mlx-lm`.

4. **Symptom:** `mlx did not become ready in 180 min; see <home>/logs/mlx.log`.
   **Check:** whether the log still shows downloads. A first run downloads the weights.
   **Fix:** let the download finish or stop; check `curl -sI https://huggingface.co/<repo>` for network access.

5. **Symptom:** the context is shorter than `--ctx` asked for.
   **Cause:** `--ctx` is not part of the template, so `mlx_lm.server` uses its own default.
   **Fix:** add the context option your `mlx_lm.server` version takes with `--engine-cmd` (check `mlx_lm.server --help`).

6. **Symptom:** a request is answered for a different model.
   **Check:** the proxy rewrites each request's `model` to `{hf}`. Only one model is served per run.
   **Fix:** run one model per `terrabeam run`.

7. **Symptom:** `mlx` is listed as found, but the run fails at the start with a Python traceback in the log.
   **Check:** the log's first lines. The error comes from `mlx-lm` itself, not from terrabeam.
   **Fix:** reinstall `mlx-lm` in the environment that owns `mlx_lm.server`.

## Status

- **Not yet run:** the mlx preset. Its command line and its served name come from `runtime.rs`; they have not been exercised
  on an Apple Silicon machine by terrabeam's tests.
- No speed figure is published for MLX.
