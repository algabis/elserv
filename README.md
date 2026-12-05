# elserv

**A device-agnostic, model-tailored inference engine: the best performance at the lowest footprint.**

General engines treat every model the same and leave the tuning to you: layer counts to offload,
thread counts, cache sizes, quantization types. elserv goes the other way. Each supported model
gets an adapter written for its exact architecture, so every tensor shape, expert size and byte
per token is known ahead of time. That lets the engine plan placement, precision and scheduling
precisely for the machine it lands on, and run with no flags.

* **Model-tailored.** One adapter per model, on a shared core (kernels, thread pool, expert
  streaming and caching, tokenizer). See [docs/adding-a-model.md](docs/adding-a-model.md).
* **Small footprint.** Mixture-of-Experts weights stream from disk under a hard memory budget;
  any extra RAM becomes an expert cache. MiniCPM5-15B runs in 1.23 GB of RAM.
* **Exact.** Logits are checked against Transformers tensor for tensor, and output is
  byte-identical across thread counts, memory budgets and modes.
* **No dependencies.** C++17, no BLAS, no framework.

## Supported models

| model | adapter | status |
|---|---|---|
| [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | `minicpm5` | validated on real weights, CPU; Linux and Windows ([results](docs/models/minicpm5.md)) |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | `qwen36` | runs on real weights, CPU + CUDA; checked against Transformers on a reference model, quality vs bf16 not yet measured ([notes](docs/models/qwen36.md)) |

Highlights on a 4-vCPU Kaggle CPU with the real weights: bf16 matches the Transformers reference
on 99.84% of top-1 tokens; 4-bit experts with an 8-bit trunk (9.18 GB) score 93.1% against
llama.cpp Q4_K_M's 92.3% at the same size, and decode 2× faster (5.93 vs 2.96 tok/s).
llama.cpp Q8_0 is still faster there (6.89 tok/s), because that CPU is compute-bound; closing
that gap is what the roadmap below is for.

On a laptop (Core 7 240H, 32 GB DDR5-5600, Windows 11), CPU only, with no flags: **24 tok/s
decode** with the same 9.18 GB file. The planner keeps decode on the 6 performance cores, which it
measured faster than all 16 threads (25.0 vs 22.4 tok/s), and runs prefill on 10.

## Quick start (Linux)

```console
$ hf download openbmb/MiniCPM5-15B-A2.5B --local-dir MiniCPM5-15B-A2.5B
$ python3 tools/minicpm5/convert.py MiniCPM5-15B-A2.5B minicpm5-q4.mc5 --experts q4_0 --trunk q8_0
$ make
$ ./build/elserv -m minicpm5-q4.mc5 -p "Explain gated attention in two sentences."
$ ./build/elserv -m minicpm5-q4.mc5 --mem 2G -i      # chat, experts streamed under a 2 GB budget
$ ./build/elserv plan -m minicpm5-q4.mc5             # what it chose on this machine, and why
```

No flags are needed. The first run on a machine measures it (a few seconds) and times the real
model at a few thread counts (about 15 s); both are cached. Every run then plans memory mode,
context and threads from what is free at that moment. Any flag overrides just that choice.

The converter needs only numpy (it reads safetensors itself, one tensor at a time, in ~1.4 GB of
RAM). `make test` runs the adapter's end-to-end suite (needs Python with torch, transformers ≥ 5.25,
safetensors, numpy).

## Quick start (Windows)

Needs Visual Studio 2022 or newer with the C++ tools (no CMake required). With the CUDA
Toolkit installed, `build.bat` also builds the CUDA backend (Turing to Blackwell); the binary
still runs, on the CPU, on machines without an NVIDIA GPU.

```console
> build.bat vnni                      :: or plain `build.bat` on CPUs without AVX-VNNI
> build\elserv.exe -m minicpm5-q4.mc5 -p "Explain gated attention in two sentences."
```

The test suite runs under Git Bash: `PYTHON=path/to/python bash tests/minicpm5/run_tests.sh build/elserv.exe`.

On Windows, elserv opts out of power throttling at startup. Without that, Windows 11 can run a
process with no foreground window as background work, on the efficiency cores at low clocks:
decode measured 4.2 tok/s throttled and 22 tok/s not, on the same build at the same moment.

## Diagnostics

Every component reports to one place (`src/core/diag.h`), so a new measurement is one line:
`ELSERV_TIMED("op.name", bytes)` around a scope, `diag::gauge(...)` for a number, and
`diag::log("component", ...)` for an event.

```console
$ elserv -m model.mc5 -f prompt.txt --stats        # per-op table for prefill and decode
$ elserv ... --diag-json run.json                  # the same as JSON (tools/bench keeps it per run)
$ elserv ... --trace trace.json                    # timeline: open in ui.perfetto.dev
$ ELSERV_LOG=load,plan,store,mem elserv ...        # component logs (or --log all)
```

For prefill and decode separately, the report gives per op: calls, ms/token, bytes read per
token and the GB/s achieved, so each op can be compared with the memory bandwidth `elserv probe`
measured. It also gives the thread pool's straggler wait (time spent waiting for the slowest
thread), the expert store's hit, miss and I/O figures, router lookahead recall, and memory
snapshots (RSS, private bytes, page faults; VRAM once a GPU backend registers a reader). The
timers cost two clock reads per op, under 0.1% of a decode step.

## Roadmap

1. **Runtime CPU dispatch:** kernels chosen at startup (AVX2, AVX-VNNI, AVX-512, NEON) instead of at compile time.
2. **Onboarding with zero configuration** (CPU done). `elserv probe` detects the machine (instruction
   sets, performance vs efficiency cores, RAM, GPUs and free VRAM, PCIe link, disk) and times the
   engine's own kernels on the model's real shapes. `elserv plan` feeds that into a cost model of
   the adapter (its Footprint) and picks memory mode, context and threads, then confirms the
   thread counts by timing the real model, because micro-benchmarks miss what a token costs.
   Measurements are cached per machine; placement is re-planned on every run from free memory.
   GPU placement (attention, KV cache and hot experts in VRAM) is already in the cost model and
   is applied once a GPU backend lands.
3. **GPU backends**, chosen in this order: CUDA on NVIDIA, else Vulkan, else Metal, else CPU only.
   CUDA works, with no flags: the trunk and KV cache live in VRAM, and the rest of VRAM is an
   **adaptive expert cache** ([src/core/gpu_cache.h](src/core/gpu_cache.h)) that follows what the
   router picks, so with 69% of experts resident ~96% of expert work runs on the GPU (a fixed
   set, as `--n-cpu-moe`/`--fit` place them, serves 69%). Routing runs on the GPU; the CPU
   computes only the cache misses, and a decode step is one CUDA graph. For prefill, the
   experts the cache lacks are **streamed** to the GPU through a small VRAM ring while it
   computes, with tiled int8 tensor-core kernels; the step's scratch is borrowed from the cache
   and given back. Whether to stream, the ring size and the step size all follow from the
   probed PCIe, RAM and CPU rates and the model's shape
   ([design and parameters](docs/expert-streaming.md)).
   Laptop RTX 5050 8 GB vs llama.cpp `--fit`, same context, 24 / 947 / 3128-token prompts:

   | | prefill tok/s | decode tok/s |
   |---|---|---|
   | MiniCPM5-15B-A2.5B, elserv | **140 / 1140 / 1022** | **74.0 / 70.5 / 60.7** |
   | MiniCPM5-15B-A2.5B, llama.cpp | 64 / 764 / 991 | 55.0 / 59.8 / 55.5 |
   | Qwen3.6-35B-A3B (2.6× VRAM), elserv | **56 / 530 / 595** | **48.6 / 48.2 / 45.3** |
   | Qwen3.6-35B-A3B, llama.cpp | 31 / 245 / 309 | 30.8 / 36.6 / 38.9 |

   ([MiniCPM5](docs/results/minicpm5-laptop-gpu-stream-2026-12-05.md),
   [Qwen3.6](docs/results/qwen36-laptop-gpu-stream-2026-12-05.md); before streaming, prefill
   was 152 and 87 tok/s.) Next: Vulkan and Metal behind `src/core/gpu.h`.
4. **Model-aware compression.** 8-bit trunk, router kept at full precision, routed experts at
   4 bits with expert-balanced calibration, GPTQ-style rounding and a Hadamard rotation, plus
   per-expert bit allocation by usage and sensitivity.
5. **Batched prefill**, 8-bit KV cache, and an OpenAI-compatible server.

## Layout

```
src/core/                shared engine: kernels, thread pool, expert store, tokenizer, sampler,
                         probe and plan (onboarding), diag (diagnostics)
src/models/<name>/       one adapter per model: config checks, weight binding, forward pass
src/main.cpp             CLI
tools/<name>/            converter and reference generators for that model
tests/<name>/            end-to-end suite for that model; tests/*.cpp test the core
docs/models/<name>.md    architecture notes and measured results
```

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights are not
included and keep their own licenses.
