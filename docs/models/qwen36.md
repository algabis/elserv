# Qwen3.6-35B-A3B adapter

* Model: [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (35B total, 3B
  active, MoE). Weights are not included; they keep the model's own license.
* Revision used: `345d467b117d1fd5eda9b879a5988de9ae5f47a7`
* Code: `src/models/qwen36/`, `tools/qwen36/`, `tests/qwen36/`. Build: `build.bat qwen36`
  (`build\elserv-qwen36.exe`) or `make MODEL=qwen36`.

```console
$ python3 tools/qwen36/convert.py "hf://Qwen/Qwen3.6-35B-A3B@345d467b" qwen36-q4.mc5   # straight from the Hub
$ ./build/elserv-qwen36 -m qwen36-q4.mc5 -p "What is the capital of France?" --no-think
```

The converter reads safetensors from a local folder or directly from the Hub with HTTP range
requests (`hf://org/name@rev`), so the 67 GB bf16 checkpoint never has to be on disk; only the
20.8 GB pack is written. Text only (the vision tower is skipped).

## Architecture as implemented

* **Shape**: 40 layers, hidden 2048, vocab 248,320. Every 4th layer is gated full attention, the
  other 3 are Gated DeltaNet (linear attention). Every layer is MoE: 256 experts (512 wide), top-8
  by softmax renormalised over the chosen 8, plus a shared expert (512 wide) scaled by
  `sigmoid(shared_expert_gate · x)`.
* **Full attention**: q and its output gate interleaved per head; per-head RMSNorm on q and k;
  RoPE (rotate-half, θ = 1e7) on the first 64 of 256 dims; 16 query / 2 KV heads.
* **Gated DeltaNet**: fused projection qkv | z | b | a; causal conv (kernel 4) + SiLU; l2-normed q
  and k, q × 1/√d; β = sigmoid(b), decay = exp(−exp(A_log) · softplus(a + dt_bias)); state update
  S ← decay·S + k ⊗ β(v − Sᵀk), output Sᵀq; gated RMSNorm with silu(z). 16 key heads, 32 value
  heads (each pair shares a key head), 128 dims. The recurrent state means decoding only moves
  forward (or restarts at position 0).
* **Norms** are zero-centred (`1 + w`); the converter stores `1 + w`.
* **Tokenizer**: byte-level BPE, NFC normaliser, Qwen's pre-tokenizer (marks join letters,
  single digits). No BOS. Parity with `tokenizers`: 441/441 strings, including decomposed text.

## Where the bytes are (pack: 4-bit experts, 8-bit trunk)

| component | size | residency with a GPU |
|---|---:|---|
| routed experts (40 × 256, 1.77 MB each) | 18.1 GB | adaptive VRAM cache (~2,400 on 8 GB) + mapped RAM |
| DeltaNet + attention projections | 1.36 GB | VRAM |
| lm_head | 0.54 GB | VRAM |
| shared experts, routers, norms | 0.22 GB | VRAM |
| embedding | 0.54 GB | mapped, one row per token |

Each token uses 8 × 40 = 320 routed experts (566 MB).

## Validation

`tests/qwen36/run_tests.sh` on a random 4-layer model built with the official Transformers class:
f32 logits within 9e-5 (relative) for prefill, decode and chunked prefill; 8- and 4-bit against
dequantised references; GPU prefill and decode (graph and op by op, partial and empty VRAM expert
cache); byte-identical output across threads, memory budgets and modes. On the real weights:
"What is the capital of France?" → "The capital of France is Paris." A full top-1/KL comparison
against the bf16 model is still to do.

## Results

[Laptop RTX 5050 8 GB vs llama.cpp `--fit`](../results/qwen36-laptop-gpu-stream-2026-12-05.md),
24 / 955 / 3326-token prompts: prefill **56 / 530 / 595 tok/s vs 31 / 245 / 309**, decode
**48.6 / 48.2 / 45.3 vs 30.8 / 36.6 / 38.9** (1.58× / 1.32× / 1.17×). Prefill streams the
experts the VRAM cache lacks ([how](../expert-streaming.md)); its speed is bound by copying
them out of RAM, and the 20.8 GB file barely fits in 32 GB, so a prompt right after another
large program ran reads from disk and is about 2× slower. Earlier, before streaming:
[decode 45–47, prefill 85](../results/qwen36-laptop-gpu-2026-12-05.md).
