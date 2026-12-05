# Qwen3.6-35B-A3B on a laptop GPU: elserv vs llama.cpp (2026-12-05)

Step 2 of the GPU plan: a MoE model about twice the size of VRAM. Bar set beforehand: elserv decode
at least **1.5×** llama.cpp `--fit`.

Machine: Core 7 240H (6P+4E), 32 GB DDR5-5600, RTX 5050 Laptop 8 GB (PCIe 5.0 x8), Windows 11.
Files: elserv `qwen36-q4e-q8t.mc5` (4-bit experts, 8-bit trunk, 20.8 GB); llama.cpp b12992
`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22.1 GB). Greedy, 128 generated tokens, median of 3 fresh
processes after a warm-up, the model file warm in the page cache for both engines. Prompts:
24 and ~955 tokens (`tools/bench/prompt_*.txt`).

| decode tok/s | short | long |
|---|---:|---:|
| elserv, ctx 4096 | **45.2** | **47.3** |
| elserv, zero-config (ctx 32768) | **46.3** | **46.0** |
| llama.cpp `--fit` (ctx 4096) | 30.0 | 36.7 |
| ratio (ctx 4096) | **1.51×** | **1.29×** |
| elserv, experts on CPU (`--gpu-experts 0`) | 37.5 | 32.4 |
| llama.cpp, experts on CPU (`--cpu-moe`) | 26.7 | 32.7 |

| other | elserv (ctx 4096) | llama.cpp `--fit` |
|---|---:|---:|
| prefill, 955 tokens | 85.5 tok/s | **245.4 tok/s** |
| launch → first token, short prompt | **2.7 s** | 23.2 s (`--fit` sizes itself at every start) |
| VRAM | 6.49 GB | 6.01 GB |

**Verdict: the bar is met on the short prompt (1.51×) and missed on the long one (1.29×).**
Prefill is 2.9× slower than llama.cpp's.

What the profile says (`--stats --gpu-profile`, long prompt):

* Every layer is serial: GPU attention/DeltaNet → routing published to the host → the CPU computes
  the experts not in VRAM → the GPU adds them and moves on. With ~23% of the experts resident, the
  cache serves roughly two-thirds of expert work after warm-up; the host then spends ~9 ms/token
  waiting for the GPU and ~7.5 ms computing misses at only ~21 GB/s (2–3 experts per layer split
  over 6 threads: dispatch and stragglers dominate).
* More VRAM slots do not help (2,337 → 2,591 slots: 51.1 → 49.0 tok/s), so the limit is that serial
  per-layer path, not cache size.
* Before this run the cache admitted at most 32 uploads per two steps and halved scores every 4,096
  uses; for Qwen's 10,240 flat-routed experts that served 41% of expert work on the short prompt.
  128 uploads and decay every 4 uses per key serve 68% (MiniCPM5 unchanged).

The llama.cpp baseline first measured during the 3-hour Hub conversion (11.1 / 19.4 tok/s) was
handicapped by the disk and network load and is not used; both engines were re-measured on an
idle machine. Per-engine tables: [elserv](qwen36-laptop-gpu-elserv-2026-12-05.md),
[llama.cpp](qwen36-laptop-gpu-llamacpp-2026-12-05.md).
