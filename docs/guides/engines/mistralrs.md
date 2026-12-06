# mistral.rs

mistral.rs is a Rust inference engine with an OpenAI-compatible server (EricLBuehler/mistral.rs). terrabeam runs its
`mistralrs-server` as a preset: `terrabeam run <model> --engine mistralrs` downloads the GGUF, starts the server on an
internal port, waits until it answers, and puts the engram, memory and ledger proxy in front of it.

Status: **not yet run** by terrabeam's tests. The command line below is the one terrabeam uses; check it against your build
before you rely on it (see the Status section at the end).

## When terrabeam uses it

mistral.rs is never chosen by `auto`. Use `--engine mistralrs` (or `--engine mistral.rs`, `--engine mistral-rs`). In
`terrabeam engines <model>` it appears under "other runtimes":

| Line | Meaning |
|---|---|
| `mistralrs found (<path>): mistral.rs, the GGUF` | `mistralrs-server` is on PATH or in `<home>/engines/mistralrs/bin` |
| `mistralrs not installed (mistralrs-server): mistral.rs, the GGUF` | not found |

## Install / requirements

- A mistral.rs build that includes the `mistralrs-server` program with the `gguf` subcommand. terrabeam does not install it.
- Put `mistralrs-server` on PATH, or at `<home>/engines/mistralrs/bin/mistralrs-server` (Windows: `Scripts` in place of `bin`).
- The GGUF for the model (terrabeam downloads it).

## How terrabeam starts it

Template (from `runtime.rs`):

```
mistralrs-server --port {port} gguf -m {model_dir} -f {model_file}
```

- `{model_dir}` is the folder that holds the GGUF terrabeam downloaded, and `{model_file}` is its file name. The folder and
  the file are passed separately, so a path with spaces stays one argument.
- The template has no `--host` and no `{ctx}`. terrabeam does not pass the context to this server. Add the flags your build
  needs with `--engine-cmd`.
- No environment is set. Served name: none (the client's `model` is forwarded unchanged).
- Log: `<home>/logs/mistralrs.log`. Launch line: `terrabeam: starting mistralrs: <path> <args>, log <path>`.
- Readiness: `GET /health`, then `GET /v1/models` on `127.0.0.1:<internal>`, every 500 ms, up to 180 minutes. If the server
  listens on another address, readiness never succeeds. The log shows where it listens.
- Arguments after `--` are appended.

## Options that matter

| Option | Effect |
|---|---|
| `--engine mistralrs` | use the preset |
| `--quant <name>` | which GGUF quant to download |
| `--engine-cmd "<line>"` | your own command line; `{model}`, `{model_dir}`, `{model_file}`, `{port}`, `{ctx}` are filled in |
| `--engine-model <name>` | rewrite every request's `model` to this name |
| `-- <args>` | appended to `mistralrs-server` |

## Commands

```sh
terrabeam engines unsloth/Qwen3-8B-GGUF                         # mistralrs under other runtimes
terrabeam run unsloth/Qwen3-8B-GGUF --engine mistralrs --dry-run
terrabeam run unsloth/Qwen3-8B-GGUF --engine mistralrs --quant Q4_K_M
terrabeam run unsloth/Qwen3-8B-GGUF --engine-cmd "mistralrs-server --port {port} gguf -m {model_dir} -f {model_file}"
```

To add flags the preset does not pass, read `mistralrs-server --help` for the names your build uses, then give the whole
line with `--engine-cmd`.

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models`. Internal port: `ss -ltnp | grep mistralrs` (Linux) or
`lsof -iTCP -sTCP:LISTEN -nP | grep mistral` (macOS). Check the program with `which mistralrs-server`.

1. **Symptom:** `start mistralrs (mistralrs-server): install it, or give its command line with --engine-cmd`.
   **Fix:** install the program, put it on PATH, or give the full path in `--engine-cmd`.

2. **Symptom:** `mistralrs exited (<status>) while loading; see <home>/logs/mistralrs.log`.
   **Check:** `tail -n 80 <home>/logs/mistralrs.log`. Look for the subcommand or flag errors, and for memory errors.
   **Cause:** a flag the build does not take (the preset's `gguf` subcommand or `-f`), or a model that does not load.
   **Fix:** run `mistralrs-server --help` and `mistralrs-server gguf --help`, then fix the line with `--engine-cmd`.

3. **Symptom:** `mistralrs did not become ready in 180 min; see <home>/logs/mistralrs.log`, with the process still running.
   **Check:** the log names the address it listens on. Use `ss -ltnp | grep mistral` to see its real port and address.
   **Cause:** the server listens on an address or port that does not answer `/health` or `/v1/models` on `127.0.0.1:<port>`.
   **Fix:** add the host and port flags your build takes, with `--engine-cmd`, keeping `{port}`.

4. **Symptom:** the run loads, but the context is not the one `--ctx` asked for.
   **Cause:** `--ctx` is not in the template, so the context is the server's own default.
   **Fix:** add the context option your build takes with `--engine-cmd`.

5. **Symptom:** `terrabeam: warning: --ctx <n> is past the <m> tokens <model> supports`.
   **Fix:** a smaller `--ctx` (or `--ctx max`).

6. **Symptom:** a request fails because of its `model` name.
   **Check:** the preset sets no served name, so the client's name is forwarded.
   **Fix:** pass `--engine-model <name>`, which rewrites every request to that name.

7. **Symptom:** the server says the model file is not found.
   **Check:** `ls <model_dir>` for the folder terrabeam printed in the launch line, and the file name after `-f`.
   **Cause:** the download was interrupted, or the `-f` value in a custom `--engine-cmd` does not match the file.
   **Fix:** run again so terrabeam fetches the GGUF, or quote a path with spaces inside `--engine-cmd` as a shell would.

## Status

- **Not yet run:** the mistralrs preset. Its command line comes from `runtime.rs` and has not been exercised by terrabeam's
  tests, on any platform.
- No speed figure is published for this engine.
