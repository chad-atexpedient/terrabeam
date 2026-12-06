# terrabeam guides

These guides are for people and AI agents who run terrabeam on a machine they do not know yet, or who fix it when it
breaks. Each guide covers one thing. Read the one you need; do not read them all.

## How to use them

An agent that has to run, check or fix terrabeam should read them in this order:

1. **[debugging.md](debugging.md)** - the general playbook. Collect the facts first, then find the symptom in the
   decision tree and follow its checks.
2. **A machine guide** in `machines/` - the notes for the hardware you have (GPU vendor, OS, or chip). It says which
   llama.cpp build terrabeam fetches there, what memory it plans with, and what is known to work.
3. **An engine guide** in `engines/` - the notes for the runtime terrabeam starts (llama.cpp, vLLM, Ollama and so on):
   its install step, its log file, and its known failures.

For the KV cache (cache types, `--kv`, `--kv-disk`, `kv_host`), read **[turboterrakv.md](turboterrakv.md)**.

Run the commands from a shell on the machine in question. Do not guess flags: `terrabeam run --help` lists them all.

## Index

### Top level

| File | What it covers |
|---|---|
| [debugging.md](debugging.md) | The agent playbook: facts to collect, a symptom decision tree, how to stop processes, what goes in a bug report. |
| [turboterrakv.md](turboterrakv.md) | TurboTerraKV: the TurboQuant cache types, the KV cache in system RAM, `--kv-disk` conversation caches, and their debugging entries. |

### Machines (`machines/`)

| File | What it covers |
|---|---|
| [machines/nvidia-x64.md](machines/nvidia-x64.md) | x64 Linux or Windows with an NVIDIA GPU: CUDA builds by driver version. |
| [machines/amd-intel-gpu.md](machines/amd-intel-gpu.md) | x64 with an AMD or Intel GPU: the Vulkan build. |
| [machines/intel-arc.md](machines/intel-arc.md) | Intel Arc Xe2 GPUs: Vulkan, and xe-serve as an option. |
| [machines/apple-silicon.md](machines/apple-silicon.md) | Apple Silicon Macs: the Metal build and the unified memory budget. |
| [machines/dgx-spark-grace.md](machines/dgx-spark-grace.md) | NVIDIA DGX Spark (GB10), Grace and Jetson Thor: CUDA 13 arm64 builds with shared memory. |
| [machines/jetson.md](machines/jetson.md) | Jetson Thor and Orin: CUDA 13 arm64 on Thor; on Orin (CUDA 12) the Vulkan arm64 build, then CPU. |
| [machines/windows-on-arm.md](machines/windows-on-arm.md) | Windows on ARM (Snapdragon X): native arm64 builds, Adreno OpenCL. |
| [machines/snapdragon-linux.md](machines/snapdragon-linux.md) | Linux on Snapdragon: the Adreno build when the KGSL driver is present. |
| [machines/android-termux.md](machines/android-termux.md) | Android phones and tablets under Termux. |
| [machines/arm-cpu.md](machines/arm-cpu.md) | 64-bit ARM without a supported GPU: Graviton, Ampere, Raspberry Pi and similar. |
| [machines/cpu-only-x64.md](machines/cpu-only-x64.md) | x64 with no GPU: the CPU build and RAM-based fitting. |

### Engines (`engines/`)

| File | What it covers |
|---|---|
| [engines/llama-cpp.md](engines/llama-cpp.md) | llama.cpp (llama-server), terrabeam's default engine for GGUF files. |
| [engines/llama-cpp-vulkan.md](engines/llama-cpp-vulkan.md) | llama.cpp on the Vulkan build (AMD, Intel, and NVIDIA as an alternative). |
| [engines/vllm.md](engines/vllm.md) | vLLM: Hugging Face weights, installed in a private venv. |
| [engines/sglang.md](engines/sglang.md) | SGLang: Hugging Face weights, installed in a private venv. |
| [engines/xe-serve.md](engines/xe-serve.md) | xe-serve: XeBit checkpoints on Intel Arc Xe2 GPUs. |
| [engines/koboldcpp.md](engines/koboldcpp.md) | KoboldCpp, started by terrabeam on its own port (`--engine koboldcpp`). |
| [engines/llamafile.md](engines/llamafile.md) | llamafile, started by terrabeam (`--engine llamafile`). |
| [engines/mlx.md](engines/mlx.md) | Apple MLX (`mlx_lm.server`) on Apple Silicon. |
| [engines/mistralrs.md](engines/mistralrs.md) | mistral.rs, started by terrabeam (`--engine mistralrs`). |
| [engines/trtllm.md](engines/trtllm.md) | NVIDIA TensorRT-LLM (`trtllm-serve`), started by terrabeam (`--engine trtllm`). |
| [engines/ollama.md](engines/ollama.md) | Ollama on its own port; terrabeam imports the GGUF into Ollama's store. |
| [engines/custom-command.md](engines/custom-command.md) | Any server started with `--engine-cmd "<command line>"`. |
| [engines/proxy-existing-server.md](engines/proxy-existing-server.md) | A server you already run, put behind `terrabeam proxy --upstream <url>`. |

## Rules that apply to every guide

- Logs are in `$TERRABEAM_HOME/logs/`. The default home is the OS cache directory plus `/terrabeam` (on Linux,
  `~/.cache/terrabeam`).
- The first line that `terrabeam run` prints names the model and the machine. Put that line in every bug report.
- `terrabeam run <model> --dry-run` prints the plan and stops. Use it before you download or start anything big.
- `terrabeam engines <model>` ranks the engines that can serve the model here, and says why the others cannot.
- Guides describe what terrabeam does. When a guide and the output of the command disagree, trust the output and
  report the guide.
