#!/usr/bin/env python3
"""Golden logits for a *quantized* .mc5: run the Transformers model with every weight
replaced by exactly the dequantized values tools/minicpm5/convert.py stores. What is left between
this reference and the engine is activation quantization alone, so the check is tight
enough to catch layout bugs (nibble order, row order, gate/up split) that a comparison
against the full-precision model would hide inside quantization noise.

    python3 tools/minicpm5/quant_reference.py REF_DIR OUT.json --experts q4_0 --trunk q8_0
"""
import argparse, importlib.util, json, os
import numpy as np
import torch
from transformers import MiniCPM5MoeForCausalLM

spec = importlib.util.spec_from_file_location("convert", os.path.join(os.path.dirname(__file__), "convert.py"))
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)


def dequant(buf, dtype, shape):
    r, c = shape
    a = np.frombuffer(buf, np.uint8)
    if dtype == "f32":
        return a.view(np.float32).reshape(r, c).copy()
    if dtype == "bf16":
        return (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(r, c)
    nb = c // 32
    if dtype == "q8_0":
        b = a.reshape(r, nb, 34)
        d = b[..., :2].copy().view(np.float16).astype(np.float32)
        q = b[..., 2:].view(np.int8).astype(np.float32)
        return (q * d).reshape(r, c)
    if dtype == "q4_0":
        b = a.reshape(r * nb, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        q = np.concatenate([qs & 15, qs >> 4], 1).astype(np.float32) - 8
        return (q * d).reshape(r, c)
    raise ValueError(dtype)


def roundtrip(w, dtype):
    w = w.detach().float().numpy()
    return torch.from_numpy(dequant(conv.encode(w, dtype), dtype, w.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("--experts", default="q4_0")
    ap.add_argument("--trunk", default="q8_0")
    ap.add_argument("--act-quant", action="store_true",
                    help="also quantize every linear's input to Q8 blocks, as the engine does")
    a = ap.parse_args()
    m = MiniCPM5MoeForCausalLM.from_pretrained(a.ref, dtype=torch.float32, experts_implementation="eager").eval()
    sd = m.state_dict()
    with torch.no_grad():
        for k, v in sd.items():
            if v.dim() != 2 and not (v.dim() == 3 and "experts" in k):
                continue                      # norms, router bias: f32 in the file
            if k.endswith("mlp.gate.weight"):
                continue                      # router: f32 in the file
            dt = a.experts if (".experts." in k or k.endswith("experts.gate_up_proj") or k.endswith("experts.down_proj")) else a.trunk
            if v.dim() == 3:
                v.copy_(torch.stack([roundtrip(v[e], dt) for e in range(v.shape[0])]))
            else:
                v.copy_(roundtrip(v, dt))
    if a.act_quant:
        router_ptrs = {v.data_ptr() for k, v in sd.items() if k.endswith("mlp.gate.weight")}
        orig = torch.nn.functional.linear

        def qlinear(x, w, b=None):
            if w.data_ptr() not in router_ptrs and x.shape[-1] % 32 == 0:
                xb = x.reshape(*x.shape[:-1], -1, 32)
                d = xb.abs().amax(-1, keepdim=True) / 127.0
                inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
                x = (torch.round(xb * inv) * d).reshape(x.shape)
            return orig(x, w, b)
        torch.nn.functional.linear = qlinear
    g = json.load(open(os.path.join(a.ref, "golden.json")))
    with torch.no_grad():
        logits = m(torch.tensor([g["tokens"]])).logits[0].float()
    json.dump({"tokens": g["tokens"], "logits": [[round(x, 6) for x in r] for r in logits.tolist()]}, open(a.out, "w"))


if __name__ == "__main__":
    main()
