#!/usr/bin/env python3
"""Compare engine logits (raw f32 dump) against golden.json from make_reference.py.

    python3 tests/compare.py golden.json logits.bin [--max-rel 1e-4] [--min-top1 1.0]
Prints max abs error, relative error (vs logit std), top-1 agreement; exits 1 on failure.
"""
import argparse, json, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("golden")
ap.add_argument("logits")
ap.add_argument("--max-rel", type=float, default=1e-4)
ap.add_argument("--min-top1", type=float, default=1.0)
ap.add_argument("--min-cos", type=float, default=0.0)
ap.add_argument("--min-median-cos", type=float, default=0.0)
ap.add_argument("--label", default="")
a = ap.parse_args()

g = json.load(open(a.golden))
ref = np.array(g["logits"], np.float32)
out = np.fromfile(a.logits, np.float32).reshape(ref.shape)
err = np.abs(out - ref)
rel = err.max() / ref.std()
top1 = (out.argmax(-1) == ref.argmax(-1)).mean()
# cosine similarity per position, worst case
cos = (out * ref).sum(-1) / (np.linalg.norm(out, axis=-1) * np.linalg.norm(ref, axis=-1))
ok = rel <= a.max_rel and top1 >= a.min_top1 and cos.min() >= a.min_cos and np.median(cos) >= a.min_median_cos
print(f"{'PASS' if ok else 'FAIL'} {a.label:28s} max|err| {err.max():.2e}  rel {rel:.2e}  "
      f"top1 {top1*100:5.1f}%  cos min {cos.min():.4f} median {np.median(cos):.6f}")
sys.exit(0 if ok else 1)
