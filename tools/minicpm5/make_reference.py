#!/usr/bin/env python3
"""Build a small random-weight MiniCPM5-MoE checkpoint with the official Transformers
implementation and dump reference logits, so the C++ engine can be checked tensor for
tensor without downloading the 30 GB model.

    python3 tools/minicpm5/make_reference.py OUT_DIR [--layers 4] [--seed 0]

Writes OUT_DIR/model.safetensors + config.json (exactly what save_pretrained emits, i.e.
the same naming as the released checkpoint) and OUT_DIR/golden.json:
    {"tokens": [...], "logits": [[vocab floats] per position]}
"""
import argparse, json, os
import torch
from transformers import MiniCPM5MoeConfig, MiniCPM5MoeForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seq", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = MiniCPM5MoeConfig(
        vocab_size=1024, hidden_size=a.hidden, intermediate_size=512,
        num_hidden_layers=a.layers, num_attention_heads=8, num_key_value_heads=2,
        head_dim=64, moe_intermediate_size=64, n_routed_experts=a.experts,
        num_experts_per_tok=a.topk, n_shared_experts=1, max_position_embeddings=4096)
    torch.manual_seed(a.seed)
    m = MiniCPM5MoeForCausalLM(cfg).eval()

    # Default init (std 0.02, unit norms, zero bias) makes every expert score ~0.5 and the
    # routing a coin toss. Perturb so routing, gating and norms are all exercised.
    g = torch.Generator().manual_seed(a.seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 / p.shape[-1] ** 0.5))
        for name, buf in m.named_buffers():
            if "e_score_correction_bias" in name:
                buf.copy_(0.1 * torch.randn(buf.shape, generator=g))

    os.makedirs(a.out, exist_ok=True)
    m.save_pretrained(a.out)

    tokens = torch.randint(0, cfg.vocab_size, (1, a.seq), generator=g)
    tokens[0, 0] = 0  # BOS
    with torch.no_grad():
        logits = m(tokens).logits[0].float()
    json.dump({"tokens": tokens[0].tolist(),
               "logits": [[round(v, 6) for v in row] for row in logits.tolist()]},
              open(os.path.join(a.out, "golden.json"), "w"))
    print(f"wrote {a.out}: {sum(p.numel() for p in m.parameters())/1e6:.2f}M params, "
          f"{a.seq} positions")


if __name__ == "__main__":
    main()
