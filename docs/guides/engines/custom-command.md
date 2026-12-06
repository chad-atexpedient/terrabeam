# Custom command (`--engine-cmd`)

`--engine-cmd "<command line>"` starts any program that serves the OpenAI API, with terrabeam's proxy in front of it. You
give the command; terrabeam fills in the placeholders, starts it on an internal port, waits until it answers, and serves
the engram, memory and ledger through the proxy. It is how you run another llama.cpp build (for example ik_llama.cpp), a
runtime without a preset, or a runtime with flags the presets do not pass.

The environment variable `TERRABEAM_ENGINE_CMD` sets the same value.

## When terrabeam uses it

- `--engine-cmd` alone implies `--engine custom`. terrabeam does not rank custom commands; they are never picked by `auto`.
- With `--engine <preset>`, the line replaces the preset's command line. The preset's name, log file and served name stay.
- `--engine custom` without `--engine-cmd` stops with `--engine custom needs --engine-cmd "<command line>"`.

`terrabeam engines <model>` shows the other runtimes it found, and the hint `any other: --engine-cmd "<command line>"`.

## Install / requirements

Nothing for terrabeam to install. The program in the command must exist:

- a name on PATH (for example `llama-server`), or
- a path (`/opt/ik_llama.cpp/llama-server`), or
- a program in `<home>/engines/custom/bin/` (terrabeam looks there first for the first word).

If the program cannot be started, the error is `start custom (<program>): install it, or give its command line with
--engine-cmd`. With a preset the name in the message is the preset's name.

## How terrabeam starts it

1. **Split the line like a shell.** Single quotes keep text as is; double quotes group; a backslash escapes outside single
   quotes. Nothing is expanded: `$HOME`, `~` and globs stay as typed.
2. **Fill placeholders** in each word (see the table below). Braces that are not placeholders stay, so JSON such as
   `'{"enable_thinking":false}'` passes through.
3. **Take leading `NAME=value` words** as the program's environment, as in a shell. Example:
   `CUDA_VISIBLE_DEVICES=1 llama-server ...`. A line with only such words is an error.
4. **Append** the arguments after `--` on the terrabeam command line.
5. **Start it** with its own process group. A program the kernel refuses with `ENOEXEC` (a portable executable) is started
   through `sh`, as for llamafile.
6. **Wait** for `GET /health`, then `GET /v1/models`, every 500 ms, up to 180 minutes.
7. **Serve.** The proxy rewrites each request's `model` to `--engine-model` if you gave one, else to the preset's served
   name, else it forwards the client's name.

terrabeam adds nothing else. For a llama-server command there are no `--jinja`, sampling, KV or YaRN flags unless you put
them in the line (terrabeam's own llama.cpp engine adds them). Only GGUF runtimes get a context fitted to this machine, and
that is the number `{ctx}` gives.

| Placeholder | Value |
|---|---|
| `{model}` | the GGUF terrabeam downloaded (downloads it when the line uses this) |
| `{model_dir}` | the folder of that GGUF |
| `{model_file}` | the file name of that GGUF |
| `{hf}` | the Hugging Face repo or folder: `--hf-repo`, else the manifest's `engines` entry (key `custom`, or `hf`). Without one, the run stops |
| `{port}` | the internal port terrabeam expects the server on |
| `{ctx}` | for a GGUF: the context that fits with an f16 cache; for Hugging Face weights: `--ctx`, else the model's context (at most 131072) |
| `{name}` | the manifest's model name |
| `{slug}` | the model name in lower case, with other characters as `-` |
| `{served}` | `--engine-model`, else the preset's served name. Empty for a custom line: pass `--engine-model` if you use it |
| `{modelfile}` | only set by the Ollama preset |

Log: `<home>/logs/custom.log` (or `<preset>.log` when a preset is named). Launch line: `terrabeam: starting custom: <program>
<args>, log <path>`. `<home>` is `TERRABEAM_HOME`, else `~/.cache/terrabeam` on Linux.

## Options that matter

| Option | Effect |
|---|---|
| `--engine-cmd "<line>"` | the command line |
| `--engine-model <name>` | the model name requests are rewritten to |
| `--hf-repo <repo or folder>` | fills `{hf}` |
| `--quant <name>` | which GGUF to download for `{model}` |
| `--ctx <n>` | fills `{ctx}` |
| `--kv-disk` | not applied: terrabeam says `--kv-disk is a llama.cpp feature; custom keeps its caches itself` |
| `-- <args>` | appended to the line |

## Examples

```sh
# llama.cpp's llama-server, from the README's own example
terrabeam run unsloth/Qwen3-8B-GGUF --engine-cmd "llama-server -m {model} --port {port} -c {ctx}"

# ik_llama.cpp, with one GPU chosen by environment (the path is yours; the README uses this form)
terrabeam run unsloth/Qwen3-8B-GGUF --engine-cmd "CUDA_VISIBLE_DEVICES=1 /opt/ik_llama.cpp/llama-server -m {model} --port {port} -c {ctx}"

# a Hugging Face runtime: the repo goes in {hf}
terrabeam run <model> --engine-cmd "my-server --model {hf} --port {port} --max-len {ctx}" --hf-repo <repo> --engine-model <name>

# a preset with a different line
terrabeam run unsloth/Qwen3-8B-GGUF --engine koboldcpp --engine-cmd "koboldcpp --model {model} --port {port} --contextsize {ctx} --quiet"

# extra flags after --
terrabeam run unsloth/Qwen3-8B-GGUF --engine-cmd "llama-server -m {model} --port {port} -c {ctx}" -- --no-webui
```

The arguments after `--` are added to the end of the line, so use only flags your program accepts.

## Debugging (for agents)

Front port: `curl http://127.0.0.1:<port>/v1/models`. Internal port: `ss -ltnp` (Linux) or `lsof -iTCP -sTCP:LISTEN -nP`
(macOS). The command that ran is on the `terrabeam: starting custom:` line. `terrabeam run <model> --dry-run` prints
`engine:   custom (--engine-cmd <line>)` without starting.

1. **Symptom:** `--engine custom needs --engine-cmd "<command line>"`.
   **Fix:** add `--engine-cmd "<line>"`, or pick a preset with `--engine <name>`.

2. **Symptom:** `custom command line: no value for {served}` (or `{modelfile}`).
   **Cause:** the line uses a placeholder with no value. A custom line has no served name by default; `{modelfile}` is only
   set by the Ollama preset.
   **Fix:** pass `--engine-model <name>`, or remove the placeholder.

3. **Symptom:** `custom command line: an unclosed quote`, `a trailing backslash`, or `an empty command`.
   **Fix:** check the quotes in the line; quote the whole line in your shell so terrabeam receives it intact. A `$VAR` in
   the line is not expanded by terrabeam, so set the value in the shell or write it as `NAME=value`.

4. **Symptom:** `custom command line: no program after the NAME=value settings`.
   **Cause:** the line holds only environment settings.
   **Fix:** add the program name after them.

5. **Symptom:** `custom runs Hugging Face weights and <model> names none: --hf-repo <repo or folder>`.
   **Cause:** the line uses `{hf}`.
   **Fix:** pass `--hf-repo <repo or folder>`, or add the manifest's `engines` entry (key `custom`, or `hf`).

6. **Symptom:** `start custom (<program>): install it, or give its command line with --engine-cmd`.
   **Check:** `which <program>`; `ls -l <program>` (execute bit); `<program> --version`.
   **Fix:** correct the name or path, or put the program on PATH.

7. **Symptom:** `custom did not become ready in 180 min; see <home>/logs/custom.log`, with the process running.
   **Check:** the line's port. The most common cause is a fixed port such as `--port 8080` where `{port}` was needed:
   terrabeam polls its own internal port, so the server never answers there. `ss -ltnp` shows where it listens.
   **Fix:** use `--port {port}` and keep the other settings.

8. **Symptom:** `custom exited (<status>) while loading; see <home>/logs/custom.log`.
   **Check:** `tail -n 80 <home>/logs/custom.log`. The program's own error is there.
   **Fix:** correct the flag or the model path the log names; lower `--ctx` for memory errors.

9. **Symptom:** the server answers, but `/health` and `/v1/models` both fail, so the run never becomes ready.
   **Cause:** terrabeam checks those two paths only. A server with neither path never passes the check.
   **Fix:** use a server that has `/health` or `/v1/models`, which every OpenAI-compatible server has.

10. **Symptom:** a flag is ignored or the program rejects one it should take.
    **Check:** the `terrabeam: starting custom:` line shows the exact arguments after the split. Compare it with the line you
    wrote; a quote in the wrong place changes the words.
    **Fix:** quote the value that contains spaces, and keep JSON in single quotes.

## Status

- **Tested end to end:** `--engine-cmd` with llama.cpp's `llama-server` (the README's example). The KoboldCpp and llamafile
  presets, which use the same path with their own lines, are tested as listed in their guides.
- **Not tested by terrabeam:** ik_llama.cpp (the README shows it as an example; it is not in the tested list), and other
  programs.
