#!/usr/bin/env python3
"""Golden logits for a *quantized* Qwen3.6 .mc5: the Transformers model with every weight
replaced by exactly the dequantized values tools/qwen36/convert.py stores (and, with
--act-quant, every quantized matrix's input rounded to 8-bit blocks as the engine does), so
what remains against the engine is summation order only. See tools/minicpm5/quant_reference.py.

    python3 tools/qwen36/quant_reference.py REF_DIR OUT.json --experts q4_0 --trunk q8_0 [--act-quant]
"""
import argparse, importlib.util, json, os
import torch
from transformers import Qwen3_5MoeForCausalLM

spec = importlib.util.spec_from_file_location(
    "qref", os.path.join(os.path.dirname(__file__), "..", "minicpm5", "quant_reference.py"))
qref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("--experts", default="q4_0")
    ap.add_argument("--trunk", default="q8_0")
    ap.add_argument("--act-quant", action="store_true")
    a = ap.parse_args()
    m = Qwen3_5MoeForCausalLM.from_pretrained(a.ref, dtype=torch.float32, experts_implementation="eager").eval()
    sd = m.state_dict()
    f32 = lambda k: k.endswith("mlp.gate.weight") or k.endswith("shared_expert_gate.weight") or "conv1d" in k
    with torch.no_grad():
        for k, v in sd.items():
            if f32(k) or v.dim() < 2:
                continue  # router, shared gate, conv, norms: f32 in the file
            if v.dim() == 3:  # fused experts [E, rows, cols]
                v.copy_(torch.stack([qref.roundtrip(v[e], a.experts) for e in range(v.shape[0])]))
            else:
                v.copy_(qref.roundtrip(v, a.experts if ".experts." in k else a.trunk))
    if a.act_quant:
        skip = {v.data_ptr() for k, v in sd.items() if f32(k)}
        orig = torch.nn.functional.linear

        def qlinear(x, w, b=None):
            if w.data_ptr() not in skip and x.shape[-1] % 32 == 0:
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
