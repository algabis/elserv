# MoE experts larger than VRAM: adaptive cache, streamed prefill, borrowed scratch

This note describes how elserv runs a Mixture-of-Experts model whose experts do not fit in VRAM.
It covers what each piece does, why it is built that way, where every parameter comes from, and
what is guaranteed about the results. It is written so the design can be reviewed, ported to
another engine (llama.cpp/ggml in particular) or extended to another backend without access to
the machine it was measured on.

Code: `src/core/gpu_cache.h` and `.cpp` (policy, streaming, memory), `src/core/cuda/gpu_cuda.cu`
(kernels), and `src/models/<name>/model_gpu.cpp` (per-model wiring, about 150 lines each).

## The problem

An MoE layer with E experts and top-K routing touches K experts per token. Two regimes behave
very differently:

* **Decode** (one token per step) touches K experts per layer, a few MB. With most experts
  in VRAM, the right answer is to run the resident ones on the GPU and the few missing ones on
  the CPU, where they are already in RAM. Copying them would cost more than computing them.
* **Prefill** (hundreds or thousands of tokens per step) touches nearly every expert of every
  layer: with T tokens, an expert is hit with probability 1 − (1 − K/E)^T, which is above 99%
  for T = 512 on both models measured here. Computing the missing experts on the CPU costs
  T·K/E tokens' worth of work each, so the CPU becomes the bottleneck; that is why elserv's
  prefill was 5× slower than llama.cpp's before this work. Copying each missing expert to the
  GPU once per step and reusing it for all its tokens costs one PCIe transfer per expert,
  whatever T is.

A static split (llama.cpp's `--n-cpu-moe` / `--fit`) chooses one placement for both regimes.
The design below adapts to each.

## 1. Adaptive VRAM expert cache (`GpuExpertCache`)

VRAM left over after the trunk, KV cache and scratch is divided into equal slots, one expert
each, shared by all layers. Keys are `moe_layer * E + expert`, so the cache knows nothing about
the model.

* **Scores.** Every routed use adds 1 to the expert's score. All scores halve every
  `max(4096, 4 · n_keys)` uses: about 4 uses per key between halvings. This is a count of
  recent uses that follows a change of topic within a few hundred tokens, and still separates
  hot from cold experts when there are 10,240 of them (Qwen3.6).
* **Admission.** An expert the CPU had to run is *offered*. If its score beats the
  lowest-scoring resident expert, it replaces that expert. Its upload runs on a second stream
  (the copy engine) fed by a helper thread, from pinned staging memory.
* **Visibility.** An evicted expert stops being used at once. A newly admitted one is used once
  its upload has finished, and the residency table only changes between steps. The upload
  shows up in a fixed number of steps (2), regardless of how fast the copy was, which keeps
  runs reproducible (see *Guarantees*).
* **Uploads in flight**: `cache_uploads_in_flight(h2d, expert_bytes)`, about 10 ms of
  measured link bandwidth, clamped to [16, 256].
* **Refill.** Free slots (after a large step returns borrowed memory, see §3) are filled with
  the highest-scoring experts that are not resident.

Measured on MiniCPM5 routing traces: with 69% of experts resident, a fixed set serves 69% of
expert work and this policy serves 97%. With 25% resident, 25% vs 73%.

## 2. Streaming the missing experts for large steps (`GpuExpertStream`)

When a step is large enough (cost model below), every expert the cache lacks is copied to the
GPU for that step only, then dropped. The cache is not changed by streaming.

* **Ring.** A VRAM ring has `parts` parts of `slots` experts each. A layer's missing experts
  are split into groups of at most `slots`, and group g uses part g mod `parts`.
* **Pipeline.** For each group:
  1. The host stages it into pinned memory, in parallel on the thread pool (memcpy from the
     mapped file, or a direct read).
  2. The copy is queued on the copy stream after the event that says the GPU has finished with
     that part.
  3. The main stream waits for the copy's event and runs the group's experts.

  With 4 parts, staging of group g+2, copy of g+1 and compute of g overlap.
* **Order of work in a layer.** Resident experts run first (no waiting), then the streamed
  groups in order, then one combine kernel. The combine sums each token's K expert outputs in
  ascending slot order (by position in the top-K list), so where an expert came from does not
  change the sum.
* **Accounting.** The host does not see routing during a streamed step, so afterwards
  `account_streamed_step` replays the routing the GPU published into the cache. This gives it
  the scores and offers a CPU-miss step would have produced, so the cache keeps learning during
  prefill.

## 3. Scratch for large steps: free VRAM first, then borrowed from the cache

A large step needs scratch proportional to its token count (activations, the experts'
intermediate results, the ring). Reserving it permanently would cost decode hundreds of cached
experts. Instead:

* `GpuArena` registers every token-scaled device buffer. Small steps use memory the arena owns,
  sized for 64 tokens or the chunk size.
* `GpuStepMemory::acquire` takes the large step's buffers from free VRAM if there is enough
  above the reserve. Otherwise the cache **lends** them: `GpuExpertCache::lend` finishes
  in-flight uploads, then frees whole blocks of slots, lowest total score first, until the
  buffers fit (first fit, 256-byte aligned). The cache is filled in blocks of `unit_slots`
  experts, where a block is at least as large as the largest buffer, so lending works without
  fragmentation.
* After the step, `release` gives the blocks back, and `refill` puts the best non-resident
  experts into them on the copy stream during the next decode steps.
* Decode-time CUDA graphs are never captured while memory is borrowed, so a graph never holds a
  pointer into lent memory.

## 4. Cost model: when to stream

`prefer_streaming(T, K, E, expert_bytes, macs_per_item, rates)` compares, per missing expert:

* **stream**: `expert_bytes / h2d_bps`, paid for every missing expert;
* **CPU**: the share of missing experts at least one token routes to, 1 − (1 − K/E)^T, times
  `expert_bytes / ram_bps` (reading them) plus `(T·K/E) · macs_per_item / cpu_macs`
  (computing them).

The rates come from `elserv probe` (`main.cpp: stream_rates`): host-to-device bandwidth of the
primary GPU, the best measured RAM bandwidth, and the best measured CPU int8 MAC rate for the
expert dtype. With no measurement it falls back to "stream once each expert has a token on
average" (T·K ≥ E). On the laptop, MiniCPM5 already streams at 24 tokens.

Known limitation: the model ignores the overlap of CPU and GPU work. In the CPU-miss path, the
resident experts' GPU work and the CPU's misses run at the same time. Near the crossover,
streaming can therefore be chosen when the CPU path would have been slightly faster. Measured
worst case: about 20 ms on a 24-token MiniCPM5 step.

## 5. Kernels for many tokens

* **Tiled int8 GEMM** for all quantized weights (q4_0, q8_0) once a step has at least
  `mm_min_vectors()` = 8 tokens. Below that the matrix-vector kernel is faster.
  * Tiles are 64 output rows × 32 tokens × 128 inputs. Activations are quantized to 8 bits
    per 32 values, as on the CPU and in decode.
  * Two implementations: dp4a everywhere, and `mma.sync m16n8k32` int8 tensor cores on
    compute capability 8.0 and newer.
  * Both form every output with the same integer sums and the same float operations in the same
    order, so **they are bit-identical** (tested).
* **Grouped expert GEMM.** The step's (token, expert) items are counted, planned into tiles and
  scattered by expert on the GPU, then gate|up, SiLU·mul and down run as grouped tiled GEMMs.
  Order within a group does not affect any output.
* **Prefill attention** (causal, GQA).
  * On compute capability 8.0+ it uses f16 tensor cores in the FlashAttention-2 layout: 64 rows
    per block, 32 keys per tile, online softmax on the score fragments, f32 accumulation.
  * Queries and probabilities are rounded to f16 for the products (the KV cache is f16
    already).
  * Elsewhere, an f32 tiled kernel (8 KB of queries per block) is used. It reads each key once
    per tile of rows instead of once per (token, head).
  * Against the f32 kernel, logits differ by at most 5.6e-3 relative on the test model, and
    top-1 agreement is 100%.

## Parameters and where they come from

Every quantity is either derived from measured rates and the model's shape, or a fixed choice
with a stated reason. None is tuned to one GPU.

| parameter | value | derived from | reason |
|---|---|---|---|
| cache slots | all VRAM left after trunk, KV, owned scratch, `gpu_reserve` and 8 experts of headroom | free VRAM at load | everything else is the cache; the headroom covers allocator granularity and staging |
| score halving | every max(4096, 4·n_keys) uses | model shape | about 4 uses per key: follows topic changes, still a count with 10k keys |
| uploads in flight | ≈10 ms of link, in [16, 256] | measured h2d, expert size | a burst of misses is admitted within a step or two (decode steps are 10–30 ms); pinned staging stays bounded |
| ring slots per part | ≈2 ms of link, in [4, E] | measured h2d, expert size | per-group fixed costs (a few launches, one event) stay a few percent of the copy |
| ring parts | 4 | fixed | stage, copy, compute and one spare in flight; more parts add VRAM, not overlap |
| streamed chunk | 32·E/K tokens, power of two in [256, 2048] | model shape | about one 32-token tile per expert, so tensor-core tiles are full; larger only raises borrowed scratch |
| stream or CPU | cost model above | measured h2d, RAM, CPU rates; model shape | see §4 |
| small-step tokens | 64, or `--chunk` | fixed | the owned arena stays small; decode pays nothing for prefill |
| matrix-vector → GEMM | 8 tokens | fixed | below 8 vectors a 32-wide tile is mostly empty |
| layers queued ahead | 4 MoE layers | fixed | bounds what is queued while the host serves misses; a full command buffer (WDDM) would block the host |
| attention tile | 64 rows × 32 keys (tensor cores), 8 KB of queries (f32) | head dim | f32 kernel: under the 48 KB static shared-memory limit of every GPU; tensor cores: 19 / 36 / 71 KB dynamic for head dim 64 / 128 / 256, within the ≥ 99 KB every compute capability 8.0+ GPU allows |

`h2d_bps = 0` (not probed) means 12 GB/s is assumed, a conservative PCIe 4.0 x8 / 3.0 x16
figure.

Environment switches exist for tests and diagnosis only. None is needed for normal use:

* `ELSERV_GPU_STREAM=0`: never stream.
* `ELSERV_GPU_STREAM_SLOTS=n`: ring size.
* `ELSERV_GPU_BORROW_ONLY=1`: always borrow scratch from the cache.
* `ELSERV_GPU_NO_TC=1`: dp4a GEMM instead of tensor cores.
* `ELSERV_GPU_ATTN_NO_TC=1` / `ELSERV_GPU_ATTN_UNTILED=1`: the other attention kernels.
* `ELSERV_GPU_MM_MIN=n`: the matrix-vector → GEMM threshold.
* `ELSERV_GPU_AHEAD=n`: layers queued ahead.

## Guarantees

* **Output does not depend on timing.**
  * Which experts are resident changes only between steps, and an upload becomes visible a
    fixed number of steps after it was requested.
  * Which experts are streamed, and in which group, is fixed by the step's routing and
    residency.
  * Every sum has a fixed order.
* **Byte-identical output, tested in `tests/*/run_tests.sh`:**
  * across ring sizes (`ELSERV_GPU_STREAM_SLOTS=4` vs derived);
  * between dp4a and tensor-core GEMM;
  * with scratch borrowed or owned;
  * between graph and op-by-op decode.
* **Not byte-identical:** GPU vs CPU paths. They round differently (f16 KV and attention
  products), and are checked against the Transformers reference with tolerances instead:
  * median cosine ≥ 0.998 and top-1 ≥ 85% on the 4-bit test models;
  * 5e-3 / 1e-2 relative with f32 weights.

  On real MiniCPM5 weights, the new GPU prefill agrees with the CPU path on 95.25% of top-1
  tokens (mean KL 1.0e-2), against 95.0% (1.2e-2) before this work.

## Measured

Laptop: Core 7 240H, 32 GB DDR5-5600, RTX 5050 Laptop 8 GB on PCIe 5.0 x8. llama.cpp b12992
`--fit`, same context, 128 generated tokens, median of 3. Prompts of 24 / ~950 / ~3,200
tokens.

| model (file vs VRAM) | prefill tok/s, elserv vs llama.cpp | decode tok/s, elserv vs llama.cpp |
|---|---|---|
| MiniCPM5-15B-A2.5B (9.18 GB vs 8 GB) | 140 / 1140 / 1022 vs 64 / 764 / 991 | 74.0 / 70.5 / 60.7 vs 55.0 / 59.8 / 55.5 |
| Qwen3.6-35B-A3B (20.8 GB vs 8 GB) | 56 / 530 / 595 vs 31 / 245 / 309 | 48.6 / 48.2 / 45.3 vs 30.8 / 36.6 / 38.9 |

Before this work, prefill on the ~950-token prompt was 152 (MiniCPM5) and 87 (Qwen3.6) tok/s.
Tables: `docs/results/*-laptop-gpu-stream-2026-12-05.md`.

Where the time goes in a 3,128-token MiniCPM5 prefill (`--stats --gpu-profile`): the GPU is
busy 95% of the time.
* Attention went from 0.754 to 0.083 ms/token (40% → 8% of device time) with the
  tensor-core kernel.
* The trunk projections are now 27% of device time, and the grouped expert GEMMs 39%
  (resident 23%, streamed 16%).
* On Qwen3.6, staging experts from RAM is the limit instead.

## Limitations and next steps

* **Host staging is RAM-bound.** Streaming needs the missing experts in RAM. When the model
  file is close to the size of RAM (Qwen3.6: 20.8 GB on 32 GB), the OS evicts pages between
  prompts. The first long prompt then runs at disk speed, and the first prefill after launch is
  about 2× slower than a warm one.
* **Cost model ignores overlap** (see §4).
* **Decode right after a streamed prefill** was 0–4% slower than after the old CPU-miss
  prefill on MiniCPM5, depending on the prompt. The two prefills round differently, so the
  generated text, and with it the routing, differs. After the 947-token prompt the GPU served
  95.9% vs 97.9% of decode's expert work; after the 3,128-token one, 94.1% vs 94.3%.
  Letting the cache replace low-scoring residents from scores every step did not change the
  figures, so the cache's admission rate is ruled out. Qwen3.6 decode is faster than before
  (48 vs 45–47 tok/s).
* **CUDA only.** Everything goes through `src/core/gpu.h`. A Vulkan or Metal backend needs
  three things: a second queue for copies, events between queues, and the two GEMM/attention
  kernels.
* **Validated on two models.** Shapes so far: E = 160 with K = 16 (MiniCPM5) and E = 256 with
  K = 8 (Qwen3.6), head dims 128 and 256, one 8 GB GPU. The derivations above do not depend on these values, but they have only been
  measured on them.

## Porting to llama.cpp / ggml

The pieces map onto ggml as follows. This mapping is a proposal and has not been implemented.

* **Cache.** An expert-granular buffer type for `ffn_*_exps` tensors: a VRAM pool of expert
  slots plus a residency table per layer. `ggml_mul_mat_id` would read the residency table to
  split the routed ids into resident and missing ones. Today the scheduler places whole
  tensors.
* **Streaming.** ggml's scheduler already offloads large-batch ops on CPU-resident weights to
  the GPU by copying the whole weight tensor each time. The difference here is copying only
  the experts the cache lacks, through a ring that overlaps with compute, and feeding the
  routing back into the cache.
* **Lending.** It needs the compute buffer allocator to accept memory from the expert pool for
  one large ubatch.
* **Parameters.** They come from rates llama.cpp does not measure today: h2d, RAM and CPU int8
  throughput. A short probe at load, or the fallback rule T·K ≥ E, would provide them.
