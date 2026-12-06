# Ollama

Ollama is a model server with its own model store. terrabeam runs its own `ollama serve` on an internal port, imports the
GGUF that it downloaded into that store, and puts the engram, memory and ledger proxy in front of it. Ollama's store keeps a
copy of the file, so the GGUF is stored twice (once in terrabeam's cache, once in Ollama's).

Status: **not yet run** by terrabeam's tests. See the Status section at the end.

If you already run an Ollama service, do not use this preset. Put the proxy in front of that service with
`terrabeam proxy --upstream http://127.0.0.1:11434` (see [proxy-existing-server.md](proxy-existing-server.md)).

## When terrabeam uses it

Ollama is never chosen by `auto`. Use `--engine ollama`. In `terrabeam engines <model>` it appears under "other runtimes":

| Line | Meaning |
|---|---|
| `ollama found (<path>): Ollama: its own server on terrabeam's port, the GGUF imported into its store (a copy)` | `ollama` is on PATH or in `<home>/engines/ollama/bin` |
| `ollama not installed (ollama): ...` | not found |

## Install / requirements

- Ollama installed, with the `ollama` program on PATH, or at `<home>/engines/ollama/bin/ollama`. terrabeam does not install it.
- The GGUF for the model (terrabeam downloads it).
- Disk space for Ollama's copy of the weights, in addition to the cache.

## How terrabeam starts it

Steps, in order:

1. Downloads the GGUF (the quant terrabeam picked, or `--quant`).
2. Writes a Modelfile to `<home>/runtimes/<served name>.Modelfile`:

   ```
   FROM <path to the GGUF>
   PARAMETER num_ctx <ctx>
   ```

   `<ctx>` is the context that fits with an f16 KV cache on this machine (or `--ctx`, if it fits).
3. Starts the server:

   ```
   ollama serve
   ```

   with the environment `OLLAMA_HOST=127.0.0.1:<internal port>` and `OLLAMA_CONTEXT_LENGTH=<ctx>`.
4. Waits until the server answers (`GET /health`, then `GET /v1/models`, every 500 ms, up to 180 minutes).
5. Imports the model, the same way every run:

   ```
   ollama create tb-<slug> -f <path to the Modelfile>
   ```

   terrabeam prints the command as `terrabeam: ollama create tb-<slug> -f <path>`. Its output is appended to the log.
6. Serves. Every request's `model` is rewritten to `tb-<slug>`.

- `<slug>` is the manifest's model name in lower case, with every character other than letters, digits, `.` and `-`
  replaced by `-`, and the ends trimmed. For example `CTRL-35B-A3B` gives `tb-ctrl-35b-a3b`.
- `--engine-model <name>` replaces the served name, and the name used in `ollama create`.
- Log: `<home>/logs/ollama.log`. Launch line: `terrabeam: starting ollama: ollama serve, log <path>`.
- Stopping: the process group gets SIGTERM, then SIGKILL after 20 seconds.

## Options that matter

| Option | Effect |
|---|---|
| `--engine ollama` | use the preset |
| `--quant <name>` | the GGUF quant to import |
| `--ctx <n>` | the `num_ctx` in the Modelfile and `OLLAMA_CONTEXT_LENGTH` |
| `--engine-model <name>` | the name requests are rewritten to, and the name imported |
| `--engine-cmd "<line>"` | replace `ollama serve`; the import step still runs with the Modelfile |
| `-- <args>` | appended to `ollama serve` |

## Commands

```sh
terrabeam engines unsloth/Qwen3-8B-GGUF                          # ollama under other runtimes
terrabeam run unsloth/Qwen3-8B-GGUF --engine ollama --dry-run    # engine line only
terrabeam run unsloth/Qwen3-8B-GGUF --engine ollama --ctx 32K
terrabeam run unsloth/Qwen3-8B-GGUF --engine ollama --engine-model qwen3-8b
cat <home>/runtimes/tb-qwen3-8b-gguf.Modelfile                   # what was imported (name depends on the model)
```

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models`. Internal port: `ss -ltnp | grep ollama` (Linux). Ollama's store
is the one `ollama list` shows on the same machine, with the `tb-<slug>` name after a successful import.

1. **Symptom:** `start ollama (ollama): install it, or give its command line with --engine-cmd`.
   **Fix:** install Ollama, put `ollama` on PATH, or link it into `<home>/engines/ollama/bin/`.

2. **Symptom:** `ollama create tb-<slug> -f <modelfile> failed (exit status: <n>); see <home>/logs/ollama.log`.
   **Check:** `tail -n 60 <home>/logs/ollama.log` (the import output is at the end). `cat <modelfile>` to see the path and
   the context.
   **Cause:** the GGUF path is not readable, the disk is full, or the Ollama version rejects the Modelfile.
   **Fix:** check `df -h` for the store's disk; run the `ollama create` line by hand to see its error; update Ollama.

3. **Symptom:** `ollama exited (<status>) while loading; see <home>/logs/ollama.log`.
   **Check:** `tail -n 80 <home>/logs/ollama.log`. Ollama's own messages are there.
   **Cause:** `ollama serve` failed at start (for example, another process already holds the internal port, or its config
   is bad).
   **Fix:** read the first error in the log; retry the run, since the internal port is chosen fresh each time.

4. **Symptom:** `ollama did not become ready in 180 min; see <home>/logs/ollama.log`.
   **Check:** `curl http://127.0.0.1:<internal>/v1/models` (after `ss -ltnp | grep ollama`). If it answers, the import
   step may be stuck: look for `ollama create` in the log.
   **Fix:** stop the run; retry. If the import hangs, run the `ollama create` line by hand to see where.

5. **Symptom:** the context is shorter than `--ctx`.
   **Check:** `cat <home>/runtimes/<served>.Modelfile`. The `num_ctx` line is what the import used.
   **Cause:** the fitting logic picked a smaller context for an f16 cache; `--ctx` only applies if it fits.
   **Fix:** lower `--ctx` only if you want less; check `terrabeam engines <model>` for what fits.

6. **Symptom:** requests get `model not found`, or go to a different model.
   **Check:** `ollama list` on the machine, for the `tb-<slug>` name. The proxy rewrites requests to the served name.
   **Fix:** use the name from the `terrabeam: ollama create` line, or `--engine-model` to choose one.

7. **Symptom:** a model is already running in your own Ollama service, and this run does not use it.
   **Cause:** the preset starts its own `ollama serve`. It does not use the service on 11434.
   **Fix:** use `terrabeam proxy --upstream http://127.0.0.1:11434` for the running service.

8. **Symptom:** `terrabeam: warning: --ctx <n> is past the <m> tokens <model> supports`.
   **Fix:** a smaller `--ctx`, or `--ctx max` for the model's longest window.

## Status

- **Not yet run:** the ollama preset. The Modelfile, the environment, the readiness check and the import step come from
  `runtime.rs` and `run.rs`. terrabeam's tests have not run them against an Ollama server.
- No speed figure is published for Ollama through terrabeam.
