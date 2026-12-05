#!/usr/bin/env python3
"""Build a small random-weight Qwen3.6-MoE (Qwen3_5Moe text model) checkpoint with the
official Transformers implementation and dump reference logits, so the C++ engine can be
checked tensor for tensor without the 67 GB model.

    python3 tools/qwen36/make_reference.py OUT_DIR [--layers 4] [--seed 0]

Writes OUT_DIR/model.safetensors + config.json (what save_pretrained emits) and
OUT_DIR/golden.json: {"tokens": [...], "logits": [[vocab floats] per position]}.
The layer mix follows the release (3 Gated DeltaNet layers, then 1 gated full attention).
"""
import argparse, json, os
import torch
from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seq", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = Qwen3_5MoeTextConfig(
        vocab_size=1024, hidden_size=a.hidden, num_hidden_layers=a.layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_key_head_dim=32, linear_value_head_dim=32, linear_num_key_heads=4, linear_num_value_heads=8,
        linear_conv_kernel_dim=4, moe_intermediate_size=64, shared_expert_intermediate_size=64,
        num_experts=a.experts, num_experts_per_tok=a.topk, max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 3, 3], "mrope_interleaved": True},
        layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(a.layers)],
        bos_token_id=0, eos_token_id=1)
    torch.manual_seed(a.seed)
    m = Qwen3_5MoeForCausalLM(cfg).eval()

    # Perturb so routing, gating, norms and the recurrence's decay are all exercised.
    g = torch.Generator().manual_seed(a.seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("linear_attn.norm.weight"):           # plain weight
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif "norm" in name:                                    # zero-centred: (1 + w)
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(0.05, 3.0, generator=g).log())
            elif name.endswith("dt_bias"):
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            elif p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 / p.shape[-1] ** 0.5))

    os.makedirs(a.out, exist_ok=True)
    m.save_pretrained(a.out)

    tokens = torch.randint(0, cfg.vocab_size, (1, a.seq), generator=g)
    with torch.no_grad():
        logits = m(tokens).logits[0].float()
    json.dump({"tokens": tokens[0].tolist(),
               "logits": [[round(v, 6) for v in row] for row in logits.tolist()]},
              open(os.path.join(a.out, "golden.json"), "w"))
    print(f"wrote {a.out}: {sum(p.numel() for p in m.parameters())/1e6:.2f}M params, {a.seq} positions")


if __name__ == "__main__":
    main()
