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

Highlights on a 4-vCPU Kaggle CPU with the real weights: bf16 matches the Transformers reference
on 99.84% of top-1 tokens; 4-bit experts with an 8-bit trunk (9.18 GB) score 93.1% against
llama.cpp Q4_K_M's 92.3% at the same size, and decode 2× faster (5.93 vs 2.96 tok/s).
llama.cpp Q8_0 is still faster there (6.89 tok/s), because that CPU is compute-bound; closing
that gap is what the roadmap below is for.

## Quick start (Linux)

```console
$ hf download openbmb/MiniCPM5-15B-A2.5B --local-dir MiniCPM5-15B-A2.5B
$ python3 tools/minicpm5/convert.py MiniCPM5-15B-A2.5B minicpm5-q4.mc5 --experts q4_0 --trunk q8_0
$ make
$ ./build/elserv -m minicpm5-q4.mc5 -p "Explain gated attention in two sentences."
$ ./build/elserv -m minicpm5-q4.mc5 --mem 2G -i      # chat, experts streamed under a 2 GB budget
```

`make test` runs the adapter's end-to-end suite (needs Python with torch, transformers ≥ 5.25,
safetensors, numpy).

## Quick start (Windows)

Needs Visual Studio 2022 or newer with the C++ tools (no CMake required).

```console
> build.bat vnni                      :: or plain `build.bat` on CPUs without AVX-VNNI
> build\elserv.exe -m minicpm5-q4.mc5 -p "Explain gated attention in two sentences."
```

The test suite runs under Git Bash: `PYTHON=path/to/python bash tests/minicpm5/run_tests.sh build/elserv.exe`.

## Roadmap

1. **Runtime CPU dispatch:** kernels chosen at startup (AVX2, AVX-VNNI, AVX-512, NEON) instead of at compile time.
2. **Onboarding with zero configuration.** `elserv probe` (done) detects the machine (instruction sets,
   performance vs efficiency cores, RAM, GPUs and free VRAM, PCIe link, disk) and times the
   engine's own kernels on the model's real shapes. `elserv plan` feeds that into a cost model
   of the adapter and picks where attention, the KV cache and every expert live, at which
   precision, and with how many threads. The result is cached per machine and re-planned when
   the hardware changes.
3. **GPU backends**, chosen in this order: CUDA on NVIDIA, else Vulkan, else Metal, else CPU only.
   Attention, the trunk and the most-used experts go to the GPU; the rest run on the CPU at the
   same time.
4. **Model-aware compression.** 8-bit trunk, router kept at full precision, routed experts at
   4 bits with expert-balanced calibration, GPTQ-style rounding and a Hadamard rotation, plus
   per-expert bit allocation by usage and sensitivity.
5. **Batched prefill**, 8-bit KV cache, and an OpenAI-compatible server.

## Layout

```
src/core/                shared engine: kernels, thread pool, expert store, tokenizer, sampler
src/models/<name>/       one adapter per model: config checks, weight binding, forward pass
src/main.cpp             CLI
tools/<name>/            converter and reference generators for that model
tests/<name>/            end-to-end suite for that model; tests/*.cpp test the core
docs/models/<name>.md    architecture notes and measured results
```

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights are not
included and keep their own licenses.
