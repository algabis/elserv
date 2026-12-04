#!/usr/bin/env bash
# End-to-end checks against the Transformers reference. Needs Python with torch,
# transformers>=5.25, safetensors, numpy (set PYTHON to pick the interpreter).
#   tests/minicpm5/run_tests.sh [build/elserv]
# Runs on Linux, macOS, and Windows under Git Bash.
set -euo pipefail
BIN=${1:-build/elserv}
W=$(mktemp -d)
command -v cygpath >/dev/null && W=$(cygpath -m "$W")  # Windows: C:/... works for every tool
PY=${PYTHON:-python3}
trap 'rm -rf "$W"' EXIT
cd "$(dirname "$0")/../.."
fail=0
check() { "$@" || fail=1; }

"$PY" tools/minicpm5/make_reference.py "$W/ref" --layers 4 --experts 32 --topk 8 >/dev/null 2>&1
for t in f32 bf16 q8_0; do
    "$PY" tools/minicpm5/convert.py "$W/ref" "$W/$t.mc5" --experts $t --trunk $t >/dev/null
done
"$PY" tools/minicpm5/convert.py "$W/ref" "$W/q4.mc5" --experts q4_0 --trunk q8_0 >/dev/null
TOK=$("$PY" -c "import json;print(','.join(map(str,json.load(open('$W/ref/golden.json'))['tokens'])))")
G="$W/ref/golden.json"
run() { "$BIN" --ctx 64 "$@" 2>/dev/null; }

echo "== accuracy vs transformers (40 positions, every logit)"
"$PY" tools/minicpm5/quant_reference.py "$W/ref" "$W/g_bf16.json" --experts bf16 --trunk bf16 2>/dev/null
"$PY" tools/minicpm5/quant_reference.py "$W/ref" "$W/g_q8.json" --experts q8_0 --trunk q8_0 --act-quant 2>/dev/null
"$PY" tools/minicpm5/quant_reference.py "$W/ref" "$W/g_q4.json" --experts q4_0 --trunk q8_0 --act-quant 2>/dev/null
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
check "$PY" tests/tokenizer_parity.py "$(dirname "$BIN")/test_tokenizer$EXT"

echo "== determinism: memory budget, mode, threads, prefetch must not change one bit"
run -m "$W/q4.mc5" --tokens "$TOK" --decode --dump-logits "$W/ref.bin" -t 1
for args in "-t 2" "-t 3" "-t 2 --threads-prefill 4" "--mode stream --mem 5.3M" "--mode stream --mem 4.9M -t 2" "--mode stream --mem 5.3M --prefetch-depth 0" \
            "--mode stream --mem 5.3M --prefetch-depth 3" "--mode stream --mem 40M --no-direct" "--mode mmap --prefetch-depth 0"; do
    run -m "$W/q4.mc5" --tokens "$TOK" --decode --dump-logits "$W/x.bin" $args
    if cmp -s "$W/ref.bin" "$W/x.bin"; then echo "PASS byte-identical: $args"; else echo "FAIL differs: $args"; fail=1; fi
done
# prefill in stream mode with fewer slots than unique experts (forces grouping)
run -m "$W/q4.mc5" --tokens "$TOK" --dump-logits "$W/p1.bin"
run -m "$W/q4.mc5" --tokens "$TOK" --dump-logits "$W/p2.bin" --mode stream --mem 4.9M
if cmp -s "$W/p1.bin" "$W/p2.bin"; then echo "PASS byte-identical: prefill, grouped experts, 4 slots for 32 experts"; else echo "FAIL prefill grouping differs"; fail=1; fi
# prefill on a different thread count than decode (threads outside the active set park)
run -m "$W/q4.mc5" --tokens "$TOK" --dump-logits "$W/p3.bin" -t 1 --threads-prefill 3
if cmp -s "$W/p1.bin" "$W/p3.bin"; then echo "PASS byte-identical: prefill on 3 threads, decode on 1"; else echo "FAIL prefill thread split differs"; fail=1; fi

[ $fail = 0 ] && echo "ALL PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
