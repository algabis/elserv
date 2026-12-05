#!/usr/bin/env bash
# End-to-end checks against the Transformers reference. Needs Python with torch,
# transformers>=5.25, safetensors, numpy (set PYTHON to pick the interpreter).
#   tests/qwen36/run_tests.sh [build/elserv-qwen36]
# Runs on Linux, macOS, and Windows under Git Bash.
set -euo pipefail
BIN=${1:-build/elserv-qwen36}
W=$(mktemp -d)
command -v cygpath >/dev/null && W=$(cygpath -m "$W")  # Windows: C:/... works for every tool
PY=${PYTHON:-python3}
trap 'rm -rf "$W"' EXIT
cd "$(dirname "$0")/../.."
fail=0
check() { "$@" || fail=1; }

"$PY" tools/qwen36/make_reference.py "$W/ref" --layers 4 --experts 32 --topk 4 >/dev/null 2>&1
for t in f32 bf16 q8_0; do
    "$PY" tools/qwen36/convert.py "$W/ref" "$W/$t.mc5" --experts $t --trunk $t >/dev/null
done
"$PY" tools/qwen36/convert.py "$W/ref" "$W/q4.mc5" --experts q4_0 --trunk q8_0 >/dev/null
TOK=$("$PY" -c "import json;print(','.join(map(str,json.load(open('$W/ref/golden.json'))['tokens'])))")
G="$W/ref/golden.json"
run() { "$BIN" --ctx 64 --gpu off "$@" 2>/dev/null; }
rung() { "$BIN" --ctx 64 "$@" 2>>"$W/gpu.log"; }  # GPU when there is one

echo "== accuracy vs transformers (40 positions, every logit)"
"$PY" tools/qwen36/quant_reference.py "$W/ref" "$W/g_bf16.json" --experts bf16 --trunk bf16 2>/dev/null
"$PY" tools/qwen36/quant_reference.py "$W/ref" "$W/g_q8.json" --experts q8_0 --trunk q8_0 --act-quant 2>/dev/null
"$PY" tools/qwen36/quant_reference.py "$W/ref" "$W/g_q4.json" --experts q4_0 --trunk q8_0 --act-quant 2>/dev/null
run -m "$W/f32.mc5" --tokens "$TOK" --kv-f32 --dump-logits "$W/a.bin";            check "$PY" tests/minicpm5/compare.py "$G" "$W/a.bin" --label "f32 prefill"
run -m "$W/f32.mc5" --tokens "$TOK" --kv-f32 --decode --dump-logits "$W/b.bin";   check "$PY" tests/minicpm5/compare.py "$G" "$W/b.bin" --label "f32 token-by-token decode"
run -m "$W/f32.mc5" --tokens "$TOK" --chunk 7 --kv-f32 --dump-logits "$W/c.bin";  check "$PY" tests/minicpm5/compare.py "$G" "$W/c.bin" --label "f32 prefill, chunks of 7"
run -m "$W/f32.mc5" --tokens "$TOK" --dump-logits "$W/d.bin";                     check "$PY" tests/minicpm5/compare.py "$G" "$W/d.bin" --label "f32 weights, f16 KV" --max-rel 5e-3
run -m "$W/bf16.mc5" --tokens "$TOK" --kv-f32 --dump-logits "$W/e.bin";           check "$PY" tests/minicpm5/compare.py "$W/g_bf16.json" "$W/e.bin" --label "bf16 (exact weights)"
# Quantized: the reference uses the same dequantized weights and quantizes activations
# the same way. What remains is rare rounding-boundary flips (an activation landing on a
# .5 boundary rounds differently after an ulp of summation-order difference); in a random
# model a flip can re-route a token, so judge by the median position, not the worst one.
run -m "$W/q8_0.mc5" --tokens "$TOK" --kv-f32 --dump-logits "$W/f.bin";           check "$PY" tests/minicpm5/compare.py "$W/g_q8.json" "$W/f.bin" --label "q8_0" --max-rel 1 --min-median-cos 0.9995 --min-top1 0.9
run -m "$W/q4.mc5" --tokens "$TOK" --kv-f32 --dump-logits "$W/g.bin";             check "$PY" tests/minicpm5/compare.py "$W/g_q4.json" "$W/g.bin" --label "q4_0 experts + q8_0 trunk" --max-rel 1 --min-median-cos 0.9995 --min-top1 0.85
echo "   (informational: quantized engine vs the full-precision model)"
"$PY" tests/minicpm5/compare.py "$G" "$W/f.bin" --label "q8_0 vs fp32 model" --max-rel 99 --min-top1 0 || true
"$PY" tests/minicpm5/compare.py "$G" "$W/g.bin" --label "q4_0 vs fp32 model" --max-rel 99 --min-top1 0 || true

echo "== kernels and tokenizer"
EXT=""; case "$BIN" in *.exe) EXT=".exe" ;; esac  # Windows build
check "$(dirname "$BIN")/test_kernels$EXT"
check "$PY" tests/tokenizer_parity.py "$(dirname "$BIN")/test_tokenizer$EXT" --qwen

echo "== recurrent state: positions only move forward or restart at 0"
if run -m "$W/f32.mc5" --tokens "$TOK" --kv-f32 --decode --dump-logits "$W/r.bin" && cmp -s "$W/b.bin" "$W/r.bin"; then
    echo "PASS byte-identical: decode repeated (state reset at position 0)"; else echo "FAIL decode not repeatable"; fail=1; fi

echo "== determinism: memory budget, mode, threads, prefetch must not change one bit"
run -m "$W/q4.mc5" --tokens "$TOK" --decode --dump-logits "$W/ref.bin" -t 1
for args in "-t 2" "-t 3" "-t 2 --threads-prefill 4" "--mode stream --mem 3.6M" "--mode stream --mem 3.45M -t 2" "--mode stream --mem 3.6M --prefetch-depth 0" \
            "--mode stream --mem 3.6M --prefetch-depth 3" "--mode stream --mem 40M --no-direct" "--mode mmap --prefetch-depth 0"; do
    run -m "$W/q4.mc5" --tokens "$TOK" --decode --dump-logits "$W/x.bin" $args
    if cmp -s "$W/ref.bin" "$W/x.bin"; then echo "PASS byte-identical: $args"; else echo "FAIL differs: $args"; fail=1; fi
done
# prefill in stream mode with fewer slots than unique experts (forces grouping)
run -m "$W/q4.mc5" --tokens "$TOK" --dump-logits "$W/p1.bin"
run -m "$W/q4.mc5" --tokens "$TOK" --dump-logits "$W/p2.bin" --mode stream --mem 3.45M
if cmp -s "$W/p1.bin" "$W/p2.bin"; then echo "PASS byte-identical: prefill, grouped experts, 4 slots for 32 experts"; else echo "FAIL prefill grouping differs"; fail=1; fi
# prefill on a different thread count than decode (threads outside the active set park)
run -m "$W/q4.mc5" --tokens "$TOK" --dump-logits "$W/p3.bin" -t 1 --threads-prefill 3
if cmp -s "$W/p1.bin" "$W/p3.bin"; then echo "PASS byte-identical: prefill on 3 threads, decode on 1"; else echo "FAIL prefill thread split differs"; fail=1; fi

echo "== gpu: trunk, KV cache and experts in VRAM, the rest on the CPU (skipped without a GPU)"
if rung -m "$W/q4.mc5" --tokens "$TOK" --dump-logits "$W/g1.bin" && grep -q '^gpu: ' "$W/gpu.log"; then
    # Quantized weights: prefill and decode both round activations to 8 bits, as the CPU path
    # does, so both compare against the same reference. A rounding flip can re-route a token
    # at one position, so judge by the median position, as the CPU quantized tests do, with
    # the f16 KV cache's extra error allowed for (CPU decode with f16 KV scores median cos
    # ~0.9991 against the same reference).
    gp() { check "$PY" tests/minicpm5/compare.py "$W/g_q4.json" "$1" --label "$2" --max-rel 99 --min-median-cos 0.998 --min-top1 0.85; }
    gd() { check "$PY" tests/minicpm5/compare.py "$W/g_q4.json" "$1" --label "$2" --max-rel 99 --min-median-cos 0.998 --min-top1 0.85; }
    gp "$W/g1.bin" "gpu prefill, all experts in VRAM"
    rung -m "$W/q4.mc5" --tokens "$TOK" --decode --dump-logits "$W/g2.bin"; gd "$W/g2.bin" "gpu decode (one step = one graph)"
    ELSERV_GPU_NO_GRAPH=1 rung -m "$W/q4.mc5" --tokens "$TOK" --decode --dump-logits "$W/g2n.bin"; gd "$W/g2n.bin" "gpu decode, queued op by op"
    rung -m "$W/q4.mc5" --tokens "$TOK" --chunk 7 --dump-logits "$W/g3.bin"; gp "$W/g3.bin" "gpu prefill, chunks of 7"
    ELSERV_GPU_NO_GRAPH=1 ELSERV_GPU_ATTN_SPLIT_MIN=2 rung -m "$W/q4.mc5" --tokens "$TOK" --decode --dump-logits "$W/g9.bin"
    gd "$W/g9.bin" "gpu decode, attention split over blocks"
    rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 0 --dump-logits "$W/g4.bin"; gp "$W/g4.bin" "gpu trunk, all experts on the CPU"
    rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 0 --decode --dump-logits "$W/g4d.bin"; gd "$W/g4d.bin" "gpu trunk, all experts on the CPU, decode"
    rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 32 --decode --dump-logits "$W/g5.bin"; gd "$W/g5.bin" "gpu, a quarter of the experts in VRAM (cache adapting), decode"
    # Prefill streaming (gpu_cache.h): with few experts in VRAM a prefill step copies the rest
    # to the GPU instead of running them on the CPU. Which group or tile an expert lands in, the
    # kernel flavour (tensor cores or dp4a) and where the scratch comes from must not change a bit.
    rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 8 --dump-logits "$W/s1.bin"; gp "$W/s1.bin" "gpu prefill, 8 experts in VRAM, the rest streamed"
    rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 8 --chunk 7 --dump-logits "$W/s2.bin"; gp "$W/s2.bin" "gpu prefill streamed, chunks of 7"
    ELSERV_GPU_STREAM_SLOTS=4 rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 8 --dump-logits "$W/s3.bin"
    if cmp -s "$W/s1.bin" "$W/s3.bin"; then echo "PASS byte-identical: streamed prefill, ring of 4-expert groups"; else echo "FAIL streamed prefill depends on the ring's groups"; fail=1; fi
    ELSERV_GPU_NO_TC=1 rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 8 --dump-logits "$W/s4.bin"
    if cmp -s "$W/s1.bin" "$W/s4.bin"; then echo "PASS byte-identical: tiled products on tensor cores and on dp4a"; else echo "FAIL tensor-core and dp4a products differ"; fail=1; fi
    ELSERV_GPU_STREAM_SLOTS=4 ELSERV_GPU_BORROW_ONLY=1 rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 80 --chunk 8 --dump-logits "$W/s5.bin"; gp "$W/s5.bin" "gpu prefill streamed, scratch borrowed from the expert cache"
    ELSERV_GPU_STREAM=0 rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 8 --dump-logits "$W/s6.bin"; gp "$W/s6.bin" "gpu prefill, 8 experts in VRAM, the rest on the CPU"
    rung -m "$W/f32.mc5" --tokens "$TOK" --dump-logits "$W/g6.bin"
    # prefill attention on tensor cores rounds queries and probabilities to f16 (sums stay f32);
    # with the f32 kernel (ELSERV_GPU_ATTN_NO_TC=1) the error is the f16 KV cache's alone
    check "$PY" tests/minicpm5/compare.py "$G" "$W/g6.bin" --label "gpu f32 weights, f16 KV" --max-rel 1e-2
    ELSERV_GPU_ATTN_NO_TC=1 rung -m "$W/f32.mc5" --tokens "$TOK" --dump-logits "$W/g6f.bin"
    check "$PY" tests/minicpm5/compare.py "$G" "$W/g6f.bin" --label "gpu f32 weights, f16 KV, f32 attention" --max-rel 5e-3
    rung -m "$W/q4.mc5" --tokens "$TOK" --gpu-experts 32 --decode --dump-logits "$W/g7.bin"
    if cmp -s "$W/g5.bin" "$W/g7.bin"; then echo "PASS byte-identical: gpu run repeated"; else echo "FAIL gpu run not repeatable"; fail=1; fi
    rung -m "$W/bf16.mc5" --tokens "$TOK" --dump-logits "$W/g8.bin"
    check "$PY" tests/minicpm5/compare.py "$W/g_bf16.json" "$W/g8.bin" --label "bf16 weights: falls back to the CPU" --max-rel 5e-3
else
    echo "   skipped: $(grep -m1 -iE 'gpu|cuda' "$W/gpu.log" || echo 'no GPU backend in this build')"
fi

[ $fail = 0 ] && echo "ALL PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
