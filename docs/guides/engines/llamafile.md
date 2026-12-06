# llamafile

llamafile (Mozilla-Ocho/llamafile) packages llama.cpp as a portable executable. terrabeam runs it as a preset:
`terrabeam run <model> --engine llamafile` downloads the GGUF, starts `llamafile --server` on an internal port, waits until
it answers, and puts the engram, memory and ledger proxy in front of it. The weights are the GGUF quant terrabeam picks.

Tested: llamafile 0.10.7, CPU.

## When terrabeam uses it

llamafile is never chosen by `auto`. Use `--engine llamafile` (or `--engine-cmd` with its command line). In
`terrabeam engines <model>` it appears under "other runtimes":

| Line | Meaning |
|---|---|
| `llamafile found (<path>): Mozilla llamafile, the GGUF` | found on PATH or in `<home>/engines/llamafile/bin` |
| `llamafile not installed (llamafile): Mozilla llamafile, the GGUF` | not found |

The native llama.cpp engine is the better choice when you can use it. llamafile is for a machine where its portable binary
is the one you run.

## Install / requirements

- llamafile 0.10 or newer. The command line in terrabeam uses the 0.10 llama-server options. Version 0.9 and older also took
  `--nobrowser`, which 0.10 no longer accepts. terrabeam does not pass it.
- Put the `llamafile` program on PATH, or at `<home>/engines/llamafile/bin/llamafile`. terrabeam does not download it.
- The GGUF for the model (terrabeam downloads it).

## How terrabeam starts it

Template (from `runtime.rs`):

```
llamafile --server -m {model} --host 127.0.0.1 --port {port} -c {ctx}
```

- `{model}` is the GGUF terrabeam downloaded. `{ctx}` is the context that fits with an f16 KV cache on this machine.
- No environment is set. Use `NAME=value` words at the start of `--engine-cmd` to add some.
- Arguments after `--` are appended.
- Log: `<home>/logs/llamafile.log`. Launch line: `terrabeam: starting llamafile: <path> <args>, log <path>`.
- Readiness: `GET /health`, then `GET /v1/models`, every 500 ms, up to 180 minutes.
- Served name: none. The client's `model` is forwarded unchanged (`--engine-model` rewrites it).

### The shell retry

An Actually Portable Executable (APE) can be refused by the kernel with `ENOEXEC` (OS error 8) when no APE loader is
registered. terrabeam then starts the same file through `sh <path> ...`, the way a shell would run it. You do not need to do
anything for this. If the retry also fails, the error is `start llamafile (<path>): install it, or give its command line
with --engine-cmd`.

## Options that matter

| Option | Effect |
|---|---|
| `--engine llamafile` | use the preset |
| `--engine-cmd "<line>"` | replace the command line (the log stays `llamafile.log` for the preset) |
| `--quant <name>` | which GGUF quant to download |
| `--ctx <n>` | the context asked; llamafile gets the f16-fitted figure |
| `--cpu` | choose the quant for RAM |
| `--engine-model <name>` | rewrite every request's `model` to this name |
| `-- <args>` | appended to the llamafile command line (for example `-- -np 2`, if the build accepts it) |

## Commands

```sh
terrabeam engines unsloth/Qwen3-8B-GGUF                            # llamafile under other runtimes
terrabeam run unsloth/Qwen3-8B-GGUF --engine llamafile --cpu --quant Q4_K_M
terrabeam run unsloth/Qwen3-8B-GGUF --engine llamafile --engine-model qwen3-8b
terrabeam run unsloth/Qwen3-8B-GGUF --engine-cmd "./llamafile --server -m {model} --port {port} -c {ctx}"
```

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models`. Internal port: `ss -ltnp | grep llamafile` (Linux), then
`curl http://127.0.0.1:<internal>/health`.

1. **Symptom:** `start llamafile (llamafile): install it, or give its command line with --engine-cmd`.
   **Check:** `which llamafile`; `ls <home>/engines/llamafile/bin/`; `llamafile --version`.
   **Fix:** put the program on PATH, or pass `--engine-cmd` with the full path to the file.

2. **Symptom:** the log shows an unknown option error for a flag you passed after `--`, such as `--nobrowser`.
   **Check:** `tail -n 40 <home>/logs/llamafile.log`; `llamafile --help` lists the options this build takes.
   **Cause:** llamafile 0.10 removed `--nobrowser`.
   **Fix:** remove the flag after `--`, or use a 0.9 build if you need it.

3. **Symptom:** `llamafile exited (<status>) while loading; see <home>/logs/llamafile.log`.
   **Check:** `tail -n 80 <home>/logs/llamafile.log`.
   **Cause:** the model does not load (memory, a bad file), or the binary failed to start.
   **Fix:** lower `--ctx`; pick a smaller `--quant`. Run `sh <path-to-llamafile> --version` to test the binary directly.

4. **Symptom:** `llamafile did not become ready in 180 min; see <home>/logs/llamafile.log`.
   **Check:** whether the log moves. A long CPU load on a large model can take a while.
   **Fix:** stop, then retry with a smaller `--ctx` or `--quant`. Check `free -h` for swapping.

5. **Symptom:** a request is refused for its `model` name.
   **Fix:** run with `--engine-model <name>` so the proxy rewrites the name to the one llamafile expects.

6. **Symptom:** `llamafile` runs from the shell but terrabeam fails with the start error.
   **Check:** run the exact file path with `ls -l` (the execute bit) and try `sh <path> --version`.
   **Cause:** a file without the execute bit, or a PATH entry that points at a different file.
   **Fix:** `chmod +x <path>`, or give the full path with `--engine-cmd`.

7. **Symptom:** `terrabeam: warning: --ctx <n> is past the <m> tokens <model> supports`.
   **Fix:** a smaller `--ctx`, or `--ctx max` for the model's longest.

## Status

- **Tested end to end:** llamafile 0.10.7 on CPU, through `--engine llamafile`, including the shell retry for the portable
  executable.
- **Not tested:** llamafile on GPUs, and llamafile 0.9 and older.
