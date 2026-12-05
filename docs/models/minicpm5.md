# MiniCPM5-15B-A2.5B adapter

* Model: [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
  (15B total, 2.5B active, MoE). Weights are not included; they keep the model's own license.
* Pinned revision used for validation: `7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6`
* Code: `src/models/minicpm5/`, `tools/minicpm5/`, `tests/minicpm5/`
* Pack format: one `.mc5` file (magic `MC5PACK1`), tokenizer embedded.

```console
$ python3 tools/minicpm5/convert.py MiniCPM5-15B-A2.5B minicpm5-q4.mc5 --experts q4_0 --trunk q8_0
$ make
$ ./build/elserv -m minicpm5-q4.mc5 -p "Explain gated attention in two sentences."
$ ./build/elserv -m minicpm5-q4.mc5 --mem 2G -i          # chat, experts streamed under a 2 GB budget
```

## Architecture as implemented

From `transformers/models/minicpm5_moe` (v5.25):

* **Shape**: 28 layers, hidden 2048, vocab 130,560. Layer 0 is a dense 8192-wide SiLU-GLU MLP;
  layers 1–27 are MoE with 160 routed experts (top-16) plus 1 shared expert (512 wide).
* **Gated attention**: `q_proj` emits `[q(128) | gate(128)]` interleaved per head; the attention
  output is multiplied by `sigmoid(gate)` before `o_proj`. GQA 32:2, head dim 128,
  RoPE θ = 5e6 (rotate-half), no QK-norm.
* **Router**: sigmoid in fp32; experts are *chosen* by `sigmoid + e_score_correction_bias` but
  *weighted* by the unbiased sigmoid, renormalized, × 3.66 (`routed_scaling_factor`).
* **Tokenizer**: byte-level BPE with a two-stage pre-tokenizer (`\p{N}{1,3}`, then a GPT-4-style
  regex). The loader refuses a `tokenizer.json` whose pre-tokenizer differs.
* **Chat**: ChatML with a `<think>` block opened by default; `--no-think` inserts the empty block
  exactly as the template does. Stops on `</s>` (1), id 130073, or `<|im_end|>`.

## Where the bytes are

| component | params | Q8_0 | Q4_0 | residency today |
|---|---:|---:|---:|---|
| routed experts (27 layers × 160) | 13.6 B | 14.4 GB | 7.65 GB (1.77 MB each) | streamed + cached |
| attention (q-gate, k, v, o) | 0.73 B | 0.78 GB | 0.41 GB | resident |
| lm_head | 0.27 B | 0.28 GB | 0.15 GB | resident |
| embedding | 0.27 B | 0.28 GB | 0.15 GB | on disk, one row per token |
| dense layer 0 + shared experts + routers | 0.15 B | 0.16 GB | 0.09 GB | resident |
| KV cache (2 KV heads, f16) | | 28 KB/token | | 117 MB at 4K context |

Each decoded token uses 16 × 27 = 432 routed experts (765 MB at Q4) plus the trunk.

## Results on the real weights (Kaggle CPU, 2026-12-04)

Machine: 4 vCPU Intel Xeon @ 2.20 GHz (2 cores with hyper-threading, AVX2, no AVX-512),
32 GB RAM. Full log: [`docs/results/minicpm5-kaggle-realweights-2026-12-04.log`](../results/minicpm5-kaggle-realweights-2026-12-04.log).

**Quality**: top-1 agreement and mean KL divergence against the Transformers bf16 reference,
2,536 positions (24 short prompts + one 1,500-token prompt). Tokenizer: 25/25 prompts identical.

| build | file | top-1 | KL mean |
|---|---:|---:|---:|
| elserv bf16 (f32 KV) | 30.0 GB | **99.84%** | 3.5e-4 |
| llama.cpp BF16 | 30.0 GB | 98.97% | 2.6e-3 |
| elserv q8_0 | 16.0 GB | 97.40% | 7.4e-3 |
| llama.cpp Q8_0 | 16.0 GB | 97.75% | 7.4e-3 |
| elserv q4_0 experts + q8_0 trunk | 9.18 GB | **93.10%** | 3.3e-2 |
| llama.cpp Q4_K_M | 9.11 GB | 92.31% | 4.6e-2 |
| elserv q4_0 experts + q4_0 trunk | 8.48 GB | 82.02% | 0.24 |

The trunk (attention, router, shared expert, embeddings, lm_head) must stay at 8 bits: at
4 bits it costs 11 points of top-1 to save 0.7 GB.

**Speed**: 4 threads, 32 decode tokens, 1,024 context.

| build / mode | decode tok/s | prefill tok/s | peak RSS |
|---|---:|---:|---:|
| llama.cpp Q4_K_M | 2.96 | 17.4 | |
| llama.cpp Q8_0 | **6.89** | 13.8 | |
| elserv q4+q8 trunk, mmap | 5.93 | 9.9 | 7.0 GB |
| elserv q4 all, mmap | 6.72 | 9.1 | 6.4 GB |
| elserv q4 all, mmap, `--prefetch-depth 0` | **7.73** | 9.4 | 6.4 GB |
| elserv q4 all, stream `--mem 6G` | 6.15 | | 6.0 GB |
| elserv q4 all, stream `--mem 4G` | 4.84 | | 4.0 GB |
| elserv q4 all, stream `--mem 1.2G` | 2.52 | | **1.23 GB** |

Findings that drive the roadmap:

* This CPU is compute-bound, not bandwidth-bound: llama.cpp's Q8_0 decodes 2.3× faster than its
  Q4_K_M. The best format depends on the machine, so it must be measured, not assumed.
* Router lookahead recall on real text is 69%. It pays when experts stream from disk but costs
  10–15% when everything is resident; it should switch itself off there.
* Prefill is the main gap with llama.cpp (no batched expert GEMM yet).
* Cache simulation on a real 200-token trace: LRU gets 0% hits below 512 slots, LFU 10–31%,
  Belady 15–50%; all converge to ~88–95% from 2,048 slots (3.6 GB).

## Results with a GPU (laptop RTX 5050 8 GB, 2026-12-05)

Against llama.cpp `--fit` at the same context, 24 / 947 / 3128-token prompts
([table](../results/minicpm5-laptop-gpu-stream-2026-12-05.md)): prefill **140 / 1140 / 1022
tok/s vs 64 / 764 / 991**, decode **74.0 / 70.5 / 60.7 vs 55.0 / 59.8 / 55.5**. 5.9 GB of the
9.18 GB file sits in VRAM: the trunk and ~2,950 of the 4,320 routed experts, chosen by an adaptive
cache; prefill streams the rest ([design](../expert-streaming.md)).

Open: decode after a long streamed prefill is 0–4% slower than after the earlier CPU-miss
prefill, depending on the prompt (the two produce different text, so routing differs: the GPU
serves 95.9% vs 97.9% of decode's expert work after the 947-token prompt, 94.1% vs 94.3% after
the 3128-token one). Letting the cache also replace low-scoring residents from scores every
step did not change it, so it is not the cache's admission rate.
