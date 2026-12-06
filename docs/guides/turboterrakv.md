# TurboTerraKV

TurboTerraKV is terrabeam's KV cache system. The KV cache is the memory a model keeps for the text it has already read.
It has three parts:

1. **TurboQuant cache types.** Low-bit caches (`tbq4_0` to `tbq1_0`, and grouped `tbqg2_0` / `tbqg1_0`). The attention
   kernels read them directly.
2. **The KV cache in system RAM.** For models whose manifest has `kv_host`, the cache lives in RAM and the GPU reads it in
   place. The GPU keeps only a small amount per token.
3. **Conversation caches on disk.** `--kv-disk` saves a long conversation's cache to a file, so it resumes without reading
   the whole prompt again.

`--ssd` moves model weights, not the KV cache (see [Weights on disk](#weights-on-disk)).

## Cache types

Set one with `--kv`. `K:V` gives the two halves different types, for example `--kv tbq1_0:tbq2_0`. A pair with one type on
both halves is written as that one type.

| Type | Bits per value | Memory per token vs f16 | Needs | Use it when |
|---|---|---|---|---|
| `f16` | 16 | 100% | nothing | the cache fits and you want no loss |
| `q8_0` | 8.5 | 53% | nothing | the cache is big and you want a safe step down |
| `q4_0` | 4.5 | 28% | nothing | a plain 4-bit cache is enough |
| `tbq4_0` | 4.125 | 26% | TurboQuant build | the safe low-bit choice (measured below) |
| `tbq3_0` | 3.125 | 20% | TurboQuant build | between 4-bit and 2-bit |
| `tbq2_0` | 2.125 | 13% | TurboQuant build | the longest context that still answers well |
| `tbq1_0` | 1.125 | 7% | TurboQuant build | copying text only; it adds numbers wrongly |
| `tbqg2_0` | 2.0625 | 13% | TurboQuant build and K/V bases | grouped 2-bit, for models with calibrated bases |
| `tbqg1_0` | 1.0625 | 7% | TurboQuant build and K/V bases | grouped 1-bit, for models with calibrated bases |

How well a model takes a low-bit cache depends on the model. Moon-Beam 3 keeps its recall at 2 bits (measured below); a
small model such as Qwen3-0.6B already drifts with `q8_0`. terrabeam picks TurboQuant caches on its own only for models whose
manifest lists them in `kv_auto`. With `--kv` on another model, check its answers (or its perplexity) first.

The percentage is the bit count divided by 16. The planner uses the manifest's own figure for a type when it has one
(`ctx_bytes_per_token`); otherwise it scales and adds 10% for TurboQuant types.

- A quantized cache needs flash attention. terrabeam adds `-fa on` unless you pass `-fa` or `--flash-attn`.
- The type becomes llama-server's `-ctk` (keys) and `-ctv` (values). A type given after `--` (for example
  `-- -ctk q8_0`) wins over `--kv`.
- Grouped types need the model's bases: `kv_basis` in the manifest, or `LLAMA_KV_BASIS` if you set it.

## How terrabeam picks a cache

The planner fits the model only when the manifest gives `ctx_bytes_per_token` with an `f16` figure. Without it, the cache is
what `--kv` says, or llama.cpp's default.

When fitting, it tries each candidate:

1. **The quant.** The auto quants, best first. Lite-Beam rungs (names with `LB`) come in only when no other quant reaches
   the native 128K.
2. **The cache type.** With `--kv`, only that type. Otherwise the manifest's `kv_auto` list, best first; default `f16`, `q8_0`.
   TurboQuant entries count only on an NVIDIA machine; elsewhere the list falls back to `f16`, `q8_0`.
3. **The place.** VRAM first. RAM (`kv_host`) only on an NVIDIA GPU that does not share system memory: only the CUDA
   backend reads host memory in place (on other GPUs the fork keeps the cache in VRAM and logs a warning).

The vision projector (`mmproj`) counts against VRAM when it will load; `--no-vision` plans without it.

It keeps the longest context, in 64K steps, within the native window unless you ask for a longer one (a stretch). On a tie
it takes the better quant, then the better cache type, then VRAM. Without `--ctx`, a fit under 16,384 tokens is not used.

The memory it plans with:

- **With a GPU:** free VRAM times 95%, less 1 GiB per GPU.
- **Without a GPU:** 80% of available RAM, less 2 GiB.
- **Cache in RAM:** 80% of available RAM, less 2 GiB, less the model's host tensors.

Startup prints one fit line. Read it first when the context is not what you asked for. Formats:

```
terrabeam: fitted to <n> GB free VRAM: <quant> with <tokens> tokens of context, <kv> KV cache (~<n> GB)
terrabeam: fitted to <n> GB free VRAM: <quant> with <tokens> tokens of context, <kv> KV cache in system RAM (~<n> GB RAM, ~<n> GB on the GPU)
terrabeam: <n> tokens of context do not fit <what> next to <quant>; llama.cpp will keep part of the model in RAM (slower); change with --ctx 2M|3M|max, --quant <name>, --kv f16|q8_0|q4_0|tbq4_0|tbq2_0|tbqg1_0:tbq1_0 (add --save to keep them)
terrabeam: <n> tokens of context are past what terrabeam plans for in <what> next to <quant> (it keeps ~1 GB spare); starting with the <kv> cache in system RAM anyway; if llama-server runs out of GPU memory, lower --ctx; change with ...
```

When nothing fits, terrabeam still starts the context you asked for, with the smallest quant above the Lite-Beam rungs and
the last (smallest) cache in the manifest's `kv_auto` list (`q8_0` without a list). With `kv_host` on an NVIDIA GPU the cache
goes to system RAM, and the second line above is printed: only ~200 bytes per token stay on the GPU, so the shortfall is
often just terrabeam's margin (5% of the VRAM plus 1 GB). Moon-Beam 3 `IQ1_S` at `--ctx 10M --no-vision` on a 12 GB RTX A2000
is such a case: it loads with 10,994 MiB of VRAM in use. A model whose manifest lists `host_tensors` is started with `-ot`,
and then llama.cpp does not move layers by itself: it loads, or fails with an out-of-memory error in the log.

`--save` keeps the `--ctx`, `--quant` and `--kv` you gave for that model. `terrabeam run <model> --save` with none of them
forgets the saved settings.

## The cache in system RAM

Models whose attention reads only a few thousand cache cells per query set `kv_host` in the manifest. Each manifest gives
its own values; this is the shape:

```json
"kv_host": {"gpu_bytes_per_token": 200, "env": {"LLAMA_KV_HOST": "1", "LLAMA_QSA_IDX_HOST": "1"}}
```

- The cache moves to RAM only when fitting, and only when the context does not fit in VRAM. Each token then costs
  `ctx_bytes_per_token` in RAM and `gpu_bytes_per_token` on the GPU. `env` is set on the llama-server process.
- Startup prints `terrabeam: KV cache in system RAM, read in place by the GPU (LLAMA_KV_HOST=1 LLAMA_QSA_IDX_HOST=1)`.
- It is never used on a machine whose GPU shares system memory (Apple Silicon, DGX Spark, Jetson, Snapdragon).

## Conversations on disk: --kv-disk

```sh
terrabeam run <model> --kv-disk
terrabeam run <model> --kv-disk --kv-disk-gb 128 --kv-disk-min 16384
```

| Flag | Default | Meaning |
|---|---|---|
| `--kv-disk` | off | turns the tier on (env `TERRABEAM_KV_DISK`) |
| `--kv-disk-min` | 8192 | keep a conversation whose prompt is at least this many tokens |
| `--kv-disk-gb` | 64 | most disk the saved caches may take, GB; the oldest go first |

How it works:

1. llama-server runs with `--slot-save-path` and `-np 1` (one slot), unless you pass `-np` or `--parallel`.
2. Before a request, if the slot holds another conversation and this one has a file, terrabeam loads the file into the slot.
3. After a request with a long enough prompt, terrabeam writes the slot to the conversation's file. It does this only while
   the slot still holds that conversation.
4. After each save, terrabeam deletes the oldest files until the folder is under the cap. The file just written is kept, so
   the folder can pass the cap by one conversation.

"Long enough" is counted in characters: at least `--kv-disk-min` times 3, a conservative estimate of tokens.

Files: `$TERRABEAM_HOME/kv/<model>-<quant>-<cache>-<context>/<key>.bin`. Characters other than letters, digits, `.`, `-` and
`_` become `-`. A saved cache loads only into the same model, quant, cache type and context size. The key hashes the tools
and the messages up to the first user turn, so every turn of one conversation uses the same file.

Log lines on stderr:

```
terrabeam: kv-disk: conversations from <min> tokens kept in <folder> (up to <gb> GB)
terrabeam: kv-disk: conversation <key> saved (<tokens> tokens, <GB> GB) in <s> s
terrabeam: kv-disk: conversation <key> back from disk (<tokens> tokens, <GB> GB) in <s> s
terrabeam: kv-disk: could not restore <key> (<error>); the prompt is read again
terrabeam: kv-disk: could not save <key>: <error>
```

The `saved` line comes after the answer is done. A missing `saved` line is not an error: the prompt was short, or the slot
had moved on to another conversation. With a non-llama engine, terrabeam prints
`terrabeam: --kv-disk is a llama.cpp feature; <engine> keeps its caches itself` and runs without it.

It helps when a long conversation comes back after another took the slot, or after a restart. A new conversation gains
nothing, because its first answer reads the whole prompt.

## Weights on disk

`--ssd` lets a model be larger than RAM: llama.cpp maps the file and reads what it needs. Without `--quant` it picks
Q4_K_M. Mixture-of-experts models suit it best. terrabeam warns when the disk is a hard disk.

## Measured results

Moon-Beam 3 (CTRL-35B-A3B, IQ1_S weights), one RTX A2000 12 GB, cache in host RAM, Staircase benchmark (a business
conversation that grows to the model's maximum; tasks are asked at each size).

8K-32K tokens:

| Cache | Ledger off | Ledger on | Sums | Tokens/s |
|---|---|---|---|---|
| q4_0 | 100% | 90% | 7/10 | 36 |
| tbq4_0 | 97% | 100% | 9/10 | 50 |
| tbq2_0 | 100% | 97% | 9/10 | 52 |
| tbq1_0 | 63% | 77% | 0/10 | 52 |

1M tokens:

| Cache | Ledger off | Ledger on | Sums | Tokens/s |
|---|---|---|---|---|
| tbq4_0 | 85% | 91% | 22/32 (same as q4_0 on an L40S) | 47.5 |
| tbq2_0 | 81% | 81% | 13/32 | 49 |

- 1M tokens, tbq1_0: copies the right numbers, adds them wrongly.
- 10M tokens with tbq2_0 on one L40S: 11.4 GB on the GPU.
- `--kv-disk`, 77,700-token conversation: first answer 110.8 s. Back after another conversation: 1.4 s (restored 0.79 GB in
  0.6 s, 21 new tokens read). After a server restart: 1.8 s. Answers were correct.

tbq4_0 is the safe low-bit choice. tbq2_0 keeps recall but loses arithmetic. tbq1_0 is for copying text, not numbers.

## Requirements

- **GPU:** the fast TurboQuant kernels are CUDA, for NVIDIA Turing (RTX 20 series) or newer. A CPU, Vulkan or Metal build of
  the same llama.cpp computes the types on its generic CPU paths: the same answers, slower. terrabeam then prints
  `terrabeam: note - <path> sees no CUDA GPU, so the <kv> KV cache runs on llama.cpp's CPU paths (same answers, slower); --kv q8_0 or f16 keeps the cache on this build's own kernels`.
- **llama.cpp build:** the manifest names it with `llama_repo` (for example `chadstthomas-svg/llama.cpp`). terrabeam runs
  `llama-server --help` and looks for `tbq` (or `tbqg` for grouped types); without it, terrabeam stops before starting the
  server. `--llama-server <path>` or `TERRABEAM_LLAMA_SERVER` points it at another build.
- **Grouped types:** the model's `kv_basis` file, or `LLAMA_KV_BASIS`.
- **Disk:** free space for `--kv-disk-gb` on the disk that holds `TERRABEAM_HOME`.
- **Also:** `kv_means` (a file of K/V means). For a quantized cache, terrabeam sets `LLAMA_KV_MEANS` and
  `LLAMA_KV_MEANS_WHICH` unless you set `LLAMA_KV_MEANS` yourself.

## Debugging

Each entry gives the symptom, the check, the cause and the fix.

1. **Build lacks TurboQuant types.** Symptom: `the tbq4_0 KV cache needs a llama.cpp build with TurboQuant caches; <path> has none (pass --llama-server, or set llama_repo in tablinum.json)`. Check: `<path> --help | grep tbq` prints nothing. Fix: `--llama-server <path>`, or a cache without `tbq` such as `--kv q8_0`.

2. **Fitting picks a TurboQuant cache and stops.** Symptom: the message in entry 1, with no `--kv` given. Check: the model's `kv_auto`. Cause: the planner checks only that the names are valid, not the build. Fix: `--kv q8_0`, or a build with the types.

3. **Grouped type without K/V bases.** Symptom: `the tbqg1_0 KV cache needs the model's K/V bases, and <model> lists none (kv_basis in tablinum.json, or set LLAMA_KV_BASIS); use tbq1_0 / tbq2_0 instead`. Check: `kv_basis` in `tablinum.json`. A pair such as `tbqg1_0:tbq1_0` is grouped too. Fix: `--kv tbq1_0` or `tbq2_0`.

4. **TurboQuant cache with another engine.** Symptom: `the <kv> KV cache is a llama.cpp cache type; <engine> has no TurboQuant caches (run with --engine llama.cpp)`. Check: `terrabeam engines <model>`. Fix: `--engine llama.cpp`, or drop `--kv`.

5. **Out of memory at a long context.** Symptom: `llama-server exited (<status>) while loading; see <log>`, or `llama-server exited: <status>` while serving. Check: `--dry-run` for the planned context, then the end of `$TERRABEAM_HOME/logs/llama-server.log`. Fix: a smaller `--ctx`, a lower-bit cache (`--kv tbq4_0`, then `tbq2_0`), or a smaller `--quant`.

6. **Shorter context than asked.** Symptom: the fit line has fewer tokens than `--ctx`, or the "do not fit" line appears. Check: the `context:` line of `--dry-run`; `using saved settings` in the output. Cause: the planner fits to free memory, and when nothing fits llama.cpp moves part of the model to RAM. Fix: a lower-bit cache, a smaller quant, or a smaller `--ctx`. A stale saved value: `terrabeam run <model> --save` with no settings forgets it.

7. **Conversation does not come back from disk.** Symptom: slow return, no `back from disk` line. Check: a `.bin` file in the folder under `$TERRABEAM_HOME/kv/`, and a `saved` line after the earlier turn. Cause, most likely first: the earlier prompt was under `--kv-disk-min`; the slot held another conversation at save time (silent skip); the model, quant, cache type or `--ctx` changed (another folder); or the restore failed (`could not restore`). Fix: the same model and flags as before; read the restore error.

8. **The kv-disk folder cannot be created.** Symptom: `Error: create <path>` at start, followed by `Caused by:` and the OS error. Check: the path, and whether `TERRABEAM_HOME` is writable. Fix: set `TERRABEAM_HOME` to a writable, mounted disk.

9. **Disk full while saving.** Symptom: `terrabeam: kv-disk: could not save <key>: <error>`, or an OS error about space. Check: `du -sh <home>/kv/*` and free space on the disk. Cause: the caches reached `--kv-disk-gb`, or other files filled the disk. Fix: lower `--kv-disk-gb`, delete old folders under `kv/`, or move `TERRABEAM_HOME`.

10. **Wrong sums at tbq1 or tbq2.** Symptom: right numbers copied, added wrongly; arithmetic fails on a long conversation. Check: the cache type in use. Cause: 1-bit and 2-bit caches lose precision for arithmetic. Fix: `--kv tbq4_0`; or keep the cache and use the ledger (`--ledger auto`), whose evidence part computes sums itself; or add `calc` to `--tools`.

11. **First answer on a long conversation is slow.** Symptom: minutes on the first answer (110.8 s at 77,700 tokens in the measurement). Check: the prompt length, and a `saved` line after that answer. Cause: the whole prompt is read once. Fix: expected for the first read. Use `--kv-disk` so the return is fast, or a smaller `--ctx`.

12. **Host RAM too small for the cache in RAM.** Symptom: `<quant> needs <n> GB outside VRAM and <m> GB of RAM is free: llama.cpp reads the other <k> GB from the <disk> as it runs`, or a fit far shorter than expected. Check: free memory when terrabeam starts (`free -g` on Linux); the note shows the RAM it counted. Cause: the cache in RAM is bigger than the RAM the planner may use. Fix: close other programs, use a lower-bit cache, or a smaller `--ctx`. Weights read from disk belong on NVMe or persistent memory, not a hard disk.

13. **A TurboQuant cache on a machine without CUDA.** Symptom: the `sees no CUDA GPU` note above, then slow answers. Check:
    `<path> --list-devices` lists no `CUDA0`. Cause: a CPU, Vulkan or Metal build (or no NVIDIA driver); the types run on
    CPU paths. Fix: `--kv q8_0` or `f16` for speed, or `--llama-server` with a CUDA build on an NVIDIA machine.

14. **Garbled answers with a low-bit cache on a model that is not listed for it.** Symptom: repeated or mixed-language text
    with `--kv tbq2_0` (or even `q8_0`) on a small model. Check: the same prompt with `--kv f16`. Cause: the model does not
    take that cache well. Fix: a higher-bit cache (`tbq4_0`, `q8_0`, `f16`); use the low-bit types on models that list them.
