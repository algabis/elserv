#!/usr/bin/env python3
"""Pack a MiniCPM5-MoE Hugging Face checkpoint into one .mc5 file for the C++ engine.

    python3 tools/minicpm5/convert.py HF_DIR OUT.mc5 [--experts q4_0] [--trunk q8_0] [--head q8_0]
    python3 tools/minicpm5/convert.py --synthetic OUT.mc5      # real 15B shape, random weights

Layout (all offsets absolute, every region 4096-aligned):

    "MC5PACK1" | u64 header_len | JSON header | pad | trunk tensors | experts

The header carries a *normalised* config and a directory of trunk tensors. Routed experts
are not in the directory: expert (moe_layer m, expert e) lives at
    experts.offset + (m * n_experts + e) * experts.stride
as one block  [gate rows | up rows]  then  [down rows], so loading an expert from disk is a
single pread of `experts.bytes`. That is the property the streaming cache depends on.

Quant formats (block of 32 along the input dimension, row-major):
    q8_0 : f16 d, int8 q[32]                      34 bytes / 32 weights   x = d*q
    q4_0 : f16 d, u8 qs[16] (lo nibble = j, hi = j+16)  18 bytes / 32    x = d*(q-8)
    bf16, f32 : plain
"""
import argparse, json, math, os, struct, sys
import numpy as np

ALIGN = 4096
BLOCK = 32
QSIZE = {"q8_0": 34, "q4_0": 18}


def row_bytes(dtype, cols):
    if dtype in QSIZE:
        assert cols % BLOCK == 0, f"{dtype} needs cols % 32 == 0, got {cols}"
        return cols // BLOCK * QSIZE[dtype]
    return cols * {"f32": 4, "bf16": 2, "f16": 2}[dtype]


def quant_q8_0(w):
    r, c = w.shape
    b = w.reshape(r, c // BLOCK, BLOCK).astype(np.float32)
    amax = np.abs(b).max(-1, keepdims=True)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df > 0, 1.0 / np.where(df > 0, df, 1), 0)
    q = np.clip(np.rint(b * inv), -127, 127).astype(np.int8)
    out = np.empty((r, c // BLOCK, 34), np.uint8)
    out[..., :2] = d.view(np.uint8).reshape(r, c // BLOCK, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quant_q4_0(w):
    """Symmetric 4-bit with a per-block scale search (a handful of candidate scales, keep
    the one with the lowest squared error). Cheap, and noticeably better than amax/8."""
    r, c = w.shape
    b = w.reshape(-1, BLOCK).astype(np.float32)
    idx = np.abs(b).argmax(-1)
    mx = b[np.arange(b.shape[0]), idx][:, None]          # signed extreme
    best_d = None
    best_err = None
    for f in (-8.0, -7.5, -7.0, -6.5, 7.0, 7.5):
        d = (mx / f).astype(np.float16).astype(np.float32)
        inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0)
        q = np.clip(np.rint(b * inv), -8, 7)
        err = ((q * d - b) ** 2).sum(-1, keepdims=True)
        if best_err is None:
            best_d, best_err = d, err
        else:
            m = err < best_err
            best_d = np.where(m, d, best_d)
            best_err = np.where(m, err, best_err)
    d = best_d
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0)
    q = (np.clip(np.rint(b * inv), -8, 7) + 8).astype(np.uint8)
    qs = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs
    return out.tobytes()


CHUNK_ROWS = 8192  # quantize big tensors in row chunks: caps temporaries at ~200 MB


def encode(w, dtype):
    w = np.ascontiguousarray(w)
    if w.ndim == 1:
        w = w[None, :]
    if dtype in QSIZE and w.shape[0] > CHUNK_ROWS:
        return b"".join(encode(w[i:i + CHUNK_ROWS], dtype) for i in range(0, w.shape[0], CHUNK_ROWS))
    if dtype == "f32":
        return w.astype(np.float32).tobytes()
    if dtype == "bf16":
        u = w.astype(np.float32).view(np.uint32)
        u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16           # round to nearest even
        return u.astype(np.uint16).tobytes()
    if dtype == "q8_0":
        return quant_q8_0(w)
    if dtype == "q4_0":
        return quant_q4_0(w)
    raise ValueError(dtype)


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


# ----------------------------------------------------------------------------- config

def normalise_config(c):
    """Map config.json onto the fields the engine needs. Refuses anything it does not
    understand rather than guessing: a half-understood config runs and is wrong."""
    def need(k):
        if k not in c:
            sys.exit(f"config.json is missing '{k}'")
        return c[k]
    L = need("num_hidden_layers")
    types = c.get("mlp_layer_types")
    if types is None:
        k = c.get("first_k_dense_replace", 1)
        types = ["dense" if i < k else "sparse" for i in range(L)]
    rope = c.get("rope_parameters") or {}
    theta = rope.get("rope_theta", c.get("rope_theta"))
    rtype = rope.get("rope_type", (c.get("rope_scaling") or {}).get("rope_type", "default"))
    if c.get("rope_scaling") not in (None, {}) and rtype == "default":
        rtype = c["rope_scaling"].get("type", "unknown")
    if rtype != "default":
        sys.exit(f"rope_type '{rtype}' is not implemented; refusing to approximate it")
    if theta is None:
        sys.exit("config has no rope_theta")
    if c.get("use_gated_attention", True) is False:
        sys.exit("checkpoint has gated attention disabled; MiniCPM5 requires it")
    if c.get("attention_bias", False):
        sys.exit("attention_bias=true is not implemented")
    if c.get("hidden_act", "silu") != "silu":
        sys.exit("only silu activation is implemented")
    eos = c.get("eos_token_id", [])
    eos = eos if isinstance(eos, list) else [eos]
    H = need("hidden_size")
    nh = need("num_attention_heads")
    return {
        "arch": "minicpm5_moe",
        "vocab": need("vocab_size"), "hidden": H, "layers": L,
        "heads": nh, "kv_heads": c.get("num_key_value_heads") or nh,
        "head_dim": c.get("head_dim") or H // nh,
        "inter": need("intermediate_size"), "moe_inter": need("moe_intermediate_size"),
        "n_experts": need("n_routed_experts"), "topk": need("num_experts_per_tok"),
        "n_shared": c.get("n_shared_experts", 1),
        "routed_scale": float(c.get("routed_scaling_factor", 1.0)),
        "norm_topk": bool(c.get("norm_topk_prob", True)),
        "n_group": c.get("n_group", 1), "topk_group": c.get("topk_group", 1),
        "eps": float(need("rms_norm_eps")), "rope_theta": float(theta),
        "max_pos": c.get("max_position_embeddings", 4096),
        "mlp_types": types, "bos": c.get("bos_token_id", 0), "eos": eos,
        "tie_embeddings": bool(c.get("tie_word_embeddings", False)),
    }


# ----------------------------------------------------------------------------- sources

class HFSource:
    """Reads safetensors shards with plain positioned reads, one tensor at a time. No torch:
    safetensors' loaders map copy-on-write, which Windows charges in full against the commit
    limit (29 GB for this model). Plain reads also keep touched pages out of our working set
    (a read-only mmap left ~5 GB resident and grew), so peak memory is one tensor's worth."""
    DT = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}

    def __init__(self, d):
        self.d = d
        idx = os.path.join(d, "model.safetensors.index.json")
        if os.path.exists(idx):
            files = sorted(set(json.load(open(idx))["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        self.where = {}  # name -> (path, dtype, shape, start)
        for f in files:
            path = os.path.join(d, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            base = 8 + n
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                if v["dtype"] not in self.DT:
                    sys.exit(f"{k}: unsupported dtype {v['dtype']}")
                self.where[k] = (path, v["dtype"], v["shape"], base + v["data_offsets"][0])
        self.cfg = json.load(open(os.path.join(d, "config.json")))

    def has(self, k):
        return k in self.where

    def _read(self, k, first=None):
        """Whole tensor, or only row `first` of the leading dimension (one fused expert)."""
        path, dt, shape, start = self.where[k]
        t = np.dtype(self.DT[dt])
        if first is not None:
            shape = shape[1:]
            start += first * int(np.prod(shape)) * t.itemsize
        n = int(np.prod(shape)) if shape else 1
        return np.fromfile(path, t, n, offset=start).reshape(shape), dt

    @staticmethod
    def _f32(a, dt):
        if dt == "BF16":  # exact: bf16 is the top half of an f32
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)

    def get(self, k):
        if k not in self.where:
            sys.exit(f"tensor '{k}' not found in checkpoint")
        return self._f32(*self._read(k))

    def expert(self, l, e):
        """Return (gate[I,H], up[I,H], down[H,I]) for either per-expert or fused layouts."""
        p = f"model.layers.{l}.mlp.experts"
        if self.has(f"{p}.{e}.gate_proj.weight"):
            return (self.get(f"{p}.{e}.gate_proj.weight"), self.get(f"{p}.{e}.up_proj.weight"),
                    self.get(f"{p}.{e}.down_proj.weight"))
        gu = self._f32(*self._read(f"{p}.gate_up_proj", e))
        I = gu.shape[0] // 2
        return gu[:I], gu[I:], self._f32(*self._read(f"{p}.down_proj", e))


class SyntheticSource:
    """Random weights at the released shape. For speed and memory benchmarks only: the
    output is noise and the routing has none of a trained model's locality."""
    cfg = {
        "architectures": ["MiniCPM5MoeForCausalLM"], "vocab_size": 130560, "hidden_size": 2048,
        "intermediate_size": 8192, "num_hidden_layers": 28, "num_attention_heads": 32,
        "num_key_value_heads": 2, "head_dim": 128, "moe_intermediate_size": 512,
        "n_routed_experts": 160, "num_experts_per_tok": 16, "n_shared_experts": 1,
        "routed_scaling_factor": 3.66, "norm_topk_prob": True, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 5e6, "rope_type": "default"},
        "max_position_embeddings": 524288, "first_k_dense_replace": 1,
        "bos_token_id": 0, "eos_token_id": [1, 130073],
    }

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def has(self, k):
        return True

    def get(self, k, shape):
        if "norm" in k:
            return np.ones(shape, np.float32)
        if "bias" in k:
            return np.zeros(shape, np.float32)
        return (self.rng.standard_normal(shape, np.float32) / math.sqrt(shape[-1]))


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--experts", default="q4_0", choices=["q4_0", "q8_0", "bf16", "f32"])
    ap.add_argument("--trunk", default="q8_0", choices=["q4_0", "q8_0", "bf16", "f32"])
    ap.add_argument("--head", default=None, help="lm_head dtype (default: --trunk)")
    ap.add_argument("--embed", default=None, help="embedding dtype (default: --trunk)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json to embed (default: SRC/tokenizer.json)")
    a = ap.parse_args()
    if a.synthetic and a.out is None:
        a.out, a.src = a.src, None
    head_t = a.head or a.trunk
    emb_t = a.embed or a.trunk

    src = SyntheticSource() if a.synthetic else HFSource(a.src)
    cfg = normalise_config(src.cfg)
    H, L, nh, kvh, hd = cfg["hidden"], cfg["layers"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    I, MI, E = cfg["inter"], cfg["moe_inter"], cfg["n_experts"]
    shI = MI * cfg["n_shared"]
    moe_layers = [l for l in range(L) if cfg["mlp_types"][l] == "sparse"]

    # (name, shape, dtype). Shape is [rows, cols]; 1-D tensors are [1, n].
    plan = [("model.embed_tokens.weight", [cfg["vocab"], H], emb_t)]
    for l in range(L):
        p = f"model.layers.{l}."
        plan += [
            (p + "input_layernorm.weight", [1, H], "f32"),
            (p + "post_attention_layernorm.weight", [1, H], "f32"),
            (p + "self_attn.q_proj.weight", [2 * nh * hd, H], a.trunk),
            (p + "self_attn.k_proj.weight", [kvh * hd, H], a.trunk),
            (p + "self_attn.v_proj.weight", [kvh * hd, H], a.trunk),
            (p + "self_attn.o_proj.weight", [H, nh * hd], a.trunk),
        ]
        if cfg["mlp_types"][l] == "dense":
            plan += [(p + "mlp.gate_proj.weight", [I, H], a.trunk),
                     (p + "mlp.up_proj.weight", [I, H], a.trunk),
                     (p + "mlp.down_proj.weight", [H, I], a.trunk)]
        else:
            plan += [(p + "mlp.gate.weight", [E, H], "f32"),
                     (p + "mlp.gate.e_score_correction_bias", [1, E], "f32"),
                     (p + "mlp.shared_experts.gate_proj.weight", [shI, H], a.trunk),
                     (p + "mlp.shared_experts.up_proj.weight", [shI, H], a.trunk),
                     (p + "mlp.shared_experts.down_proj.weight", [H, shI], a.trunk)]
    plan += [("model.norm.weight", [1, H], "f32")]
    if not cfg["tie_embeddings"]:
        plan += [("lm_head.weight", [cfg["vocab"], H], head_t)]

    # Lay out offsets with a placeholder header, then fix the header size.
    gu_bytes = 2 * MI * row_bytes(a.experts, H)
    dn_bytes = H * row_bytes(a.experts, MI)
    stride = align(gu_bytes + dn_bytes)

    tok_path = a.tokenizer or (os.path.join(a.src, "tokenizer.json") if a.src and not a.synthetic else None)
    tok_bytes = open(tok_path, "rb").read() if tok_path and os.path.exists(tok_path) else None

    def layout(header_len):
        off = align(16 + header_len)
        tens = {}
        for name, shape, dt in plan:
            nb = shape[0] * row_bytes(dt, shape[1])
            tens[name] = {"dtype": dt, "shape": shape, "offset": off, "nbytes": nb}
            off = align(off + nb)
        exp = {"dtype": a.experts, "offset": off, "stride": stride, "gate_up_bytes": gu_bytes,
               "down_bytes": dn_bytes, "layers": moe_layers, "n_experts": E}
        total = off + stride * E * len(moe_layers)
        blobs = {}
        if tok_bytes is not None:
            blobs["tokenizer.json"] = {"offset": total, "nbytes": len(tok_bytes)}
            total = align(total + len(tok_bytes))
        return {"format": "mc5", "version": 1, "config": cfg, "tensors": tens,
                "experts": exp, "blobs": blobs}, total

    hdr, _ = layout(0)
    hlen = len(json.dumps(hdr)) + 1024
    hdr, total = layout(hlen)
    hb = json.dumps(hdr).encode()
    assert len(hb) <= hlen
    hb = hb + b" " * (hlen - len(hb))

    print(f"[mc5] {L} layers, {len(moe_layers)} MoE x {E} experts, expert block {stride/1e6:.2f} MB "
          f"({a.experts}), trunk {a.trunk}, file {total/1e9:.2f} GB", flush=True)
    with open(a.out, "wb") as f:
        f.truncate(total)
        f.write(b"MC5PACK1" + struct.pack("<Q", hlen) + hb)
        for name, shape, dt in plan:
            t = hdr["tensors"][name]
            if a.synthetic:
                if dt in ("q4_0", "q8_0") and shape[0] * shape[1] > 1 << 20:
                    data = synth_quant(src.rng, dt, shape)
                else:
                    data = encode(src.get(name, shape), dt)
            else:
                w = src.get(name)
                if list(w.reshape(-1, w.shape[-1]).shape) != shape and not (w.ndim == 1 and shape[0] == 1):
                    sys.exit(f"{name}: shape {list(w.shape)} != expected {shape}")
                data = encode(w, dt)
            assert len(data) == t["nbytes"], (name, len(data), t["nbytes"])
            f.seek(t["offset"]); f.write(data)
        ex = hdr["experts"]
        for m, l in enumerate(moe_layers):
            for e in range(E):
                if a.synthetic:
                    blk = synth_quant(src.rng, a.experts, [2 * MI, H]) + synth_quant(src.rng, a.experts, [H, MI])
                else:
                    g, u, d = src.expert(l, e)
                    blk = encode(np.concatenate([g, u], 0), a.experts) + encode(d, a.experts)
                assert len(blk) == gu_bytes + dn_bytes
                f.seek(ex["offset"] + (m * E + e) * stride); f.write(blk)
            print(f"\r[mc5] experts: layer {l}/{L-1}", end="", flush=True)
        if tok_bytes is not None:
            f.seek(hdr["blobs"]["tokenizer.json"]["offset"]); f.write(tok_bytes)
    print(f"\n[mc5] wrote {a.out}" + (" (tokenizer embedded)" if tok_bytes else " (no tokenizer: pass --tokenizer)"))


def synth_quant(rng, dt, shape):
    """Random but well-formed quant blocks without materialising floats (fast)."""
    nb = shape[0] * shape[1] // BLOCK
    sz = QSIZE.get(dt)
    if sz is None:
        return encode(rng.standard_normal(shape, np.float32) / math.sqrt(shape[1]), dt)
    blk = rng.integers(0, 256, (nb, sz), dtype=np.uint8)
    scale = (1.0 / math.sqrt(shape[1])) / (4.0 if dt == "q4_0" else 64.0)
    blk[:, :2] = np.full((nb, 1), scale, np.float16).view(np.uint8).reshape(nb, 2)
    return blk.tobytes()


if __name__ == "__main__":
    main()
