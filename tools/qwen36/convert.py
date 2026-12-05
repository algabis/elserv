#!/usr/bin/env python3
"""Pack a Qwen3.6-MoE (Qwen3_5Moe text model) checkpoint into one .mc5 file for elserv.

    python3 tools/qwen36/convert.py HF_DIR OUT.mc5 [--experts q4_0] [--trunk q8_0]
    python3 tools/qwen36/convert.py hf://Qwen/Qwen3.6-35B-A3B@REV OUT.mc5   # straight from the Hub

From the Hub, tensors are fetched with parallel HTTP range requests and quantized as they
arrive, so only the packed file touches the disk (the bf16 checkpoint is 67 GB; the q4_0
experts + q8_0 trunk file is ~21 GB). Vision tower and MTP head are not packed.

Same container as MiniCPM5 (see tools/minicpm5/convert.py): JSON header, trunk tensors,
then routed experts as fixed-stride blocks [gate rows | up rows][down rows], expert
(layer l, e) at experts.offset + (l * n_experts + e) * stride. Every layer is MoE.

What the converter folds in, so the engine does not have to:
  * zero-centred RMSNorm weights (x * (1 + w)) are stored as 1 + w;
  * per Gated DeltaNet layer: in_proj_qkv | in_proj_z | in_proj_b | in_proj_a as one matrix
    ("lin_in"), and A = -exp(A_log) stored directly;
  * per full-attention layer: q_proj (q and gate interleaved per head) | k_proj | v_proj as
    one matrix ("attn_qkv");
  * the router and the shared expert's gate (one row) as one f32 matrix of E + 1 rows;
  * the shared expert's gate_proj | up_proj as one matrix.
"""
import argparse, importlib.util, json, os, queue, struct, sys, threading, time
import urllib.error, urllib.request
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "mc5conv", os.path.join(os.path.dirname(__file__), "..", "minicpm5", "convert.py"))
mc5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc5)
encode, row_bytes, align, HFSource = mc5.encode, mc5.row_bytes, mc5.align, mc5.HFSource


# ----------------------------------------------------------------------------- config

def normalise_config(c):
    if "text_config" in c:
        c = dict(c["text_config"], **{k: v for k, v in c.items() if k in ("tie_word_embeddings",)})

    def need(k):
        if k not in c:
            sys.exit(f"config.json is missing '{k}'")
        return c[k]
    if c.get("model_type") not in ("qwen3_5_moe_text", "qwen3_5_moe"):
        sys.exit(f"model_type {c.get('model_type')!r} is not Qwen3.5/3.6-MoE")
    rope = c.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        sys.exit(f"rope_type {rope.get('rope_type')!r} is not implemented; refusing to approximate it")
    if c.get("attention_bias", False):
        sys.exit("attention_bias=true is not implemented")
    if not c.get("attn_output_gate", True):
        sys.exit("attn_output_gate=false is not implemented")
    if c.get("hidden_act", "silu") != "silu":
        sys.exit("only silu activation is implemented")
    L = need("num_hidden_layers")
    types = need("layer_types")
    if len(types) != L or set(types) - {"linear_attention", "full_attention"}:
        sys.exit(f"unexpected layer_types {types}")
    hd = need("head_dim")
    rot = int(hd * rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
    if rot % 2:
        sys.exit("odd rotary dimension")
    # Text-only positions are equal on all three M-RoPE axes, so interleaved M-RoPE reduces to
    # plain RoPE over the first `rot` dims (rotate-half). Images would need the real thing.
    eos = c.get("eos_token_id", [])
    eos = eos if isinstance(eos, list) else [eos]
    nkv, nv = need("linear_num_key_heads"), need("linear_num_value_heads")
    if nv % nkv:
        sys.exit("linear value heads must be a multiple of key heads")
    return {
        "arch": "qwen35_moe",
        "vocab": need("vocab_size"), "hidden": need("hidden_size"), "layers": L,
        "layer_types": ["full" if t == "full_attention" else "linear" for t in types],
        "heads": need("num_attention_heads"), "kv_heads": need("num_key_value_heads"), "head_dim": hd,
        "rope_dim": rot, "rope_theta": float(rope.get("rope_theta", c.get("rope_theta", 1e7))),
        "lin_k_heads": nkv, "lin_v_heads": nv, "lin_k_dim": need("linear_key_head_dim"),
        "lin_v_dim": need("linear_value_head_dim"), "lin_conv": need("linear_conv_kernel_dim"),
        "n_experts": need("num_experts"), "topk": need("num_experts_per_tok"),
        "moe_inter": need("moe_intermediate_size"), "shared_inter": need("shared_expert_intermediate_size"),
        "eps": float(need("rms_norm_eps")), "max_pos": c.get("max_position_embeddings", 262144),
        "bos": -1, "eos": eos,  # Qwen prepends no BOS (its bos_token_id is <|endoftext|>)
        "tie_embeddings": bool(c.get("tie_word_embeddings", False)),
    }


# ----------------------------------------------------------------------------- Hub source

class HubSource(HFSource):
    """Safetensors shards on the Hub, read with HTTP range requests (no local copy).
    Big tensors are fetched in parallel chunks; the next tensor is prefetched while the
    current one is quantized."""
    CHUNK = 16 << 20

    def __init__(self, repo, rev, workers=12):
        self.repo, self.rev, self.workers = repo, rev, workers
        self.base = f"https://huggingface.co/{repo}/resolve/{rev}/"
        self.loc = {}  # file -> (signed url, time)
        self.lock = threading.Lock()
        self.cfg = json.loads(self._get_small("config.json"))
        idx = json.loads(self._get_small("model.safetensors.index.json"))["weight_map"]
        self.where = {}
        for f in sorted(set(idx.values())):
            n = struct.unpack("<Q", self._range(f, 0, 8))[0]
            hdr = json.loads(self._range(f, 8, n))
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                if v["dtype"] not in self.DT:
                    sys.exit(f"{k}: unsupported dtype {v['dtype']}")
                self.where[k] = (f, v["dtype"], v["shape"], 8 + n + v["data_offsets"][0])
        self.cache = {}
        self.pending = {}
        self.fetched = 0
        self.t0 = time.time()

    def _get_small(self, f):
        with urllib.request.urlopen(self.base + f, timeout=120) as r:
            return r.read()

    def _signed(self, f, fresh=False):
        with self.lock:
            u = self.loc.get(f)
            if u and not fresh and time.time() - u[1] < 1200:
                return u[0]

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        op = urllib.request.build_opener(NoRedirect)
        try:
            r = op.open(urllib.request.Request(self.base + f, method="HEAD"), timeout=120)
            url = r.geturl()
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308):
                raise
            url = e.headers["Location"]
        with self.lock:
            self.loc[f] = (url, time.time())
        return url

    def _range(self, f, start, n):
        for attempt in range(8):
            try:
                req = urllib.request.Request(self._signed(f, attempt > 0),
                                             headers={"Range": f"bytes={start}-{start + n - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    b = r.read()
                if len(b) != n:
                    raise IOError(f"short read {len(b)} of {n}")
                return b
            except Exception as e:  # expired signature, reset connection, ...
                if attempt == 7:
                    raise
                print(f"\n[hub] {f} @{start}: {e}; retrying", file=sys.stderr, flush=True)
                time.sleep(2 * (attempt + 1))

    def _fetch(self, k):
        f, dt, shape, start = self.where[k]
        nbytes = int(np.prod(shape)) * np.dtype(self.DT[dt]).itemsize
        buf = bytearray(nbytes)
        parts = [(o, min(self.CHUNK, nbytes - o)) for o in range(0, nbytes, self.CHUNK)]
        if len(parts) == 1:
            buf[:] = self._range(f, start, nbytes)
        else:
            q = queue.Queue()
            for p in parts:
                q.put(p)
            err = []

            def run():
                while not err:
                    try:
                        o, n = q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        buf[o:o + n] = self._range(f, start + o, n)
                    except Exception as e:
                        err.append(e)
            ts = [threading.Thread(target=run) for _ in range(min(self.workers, len(parts)))]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            if err:
                raise err[0]
        self.fetched += nbytes
        return np.frombuffer(bytes(buf), self.DT[dt]).reshape(shape)

    def prefetch(self, keys):
        """Start fetching `keys` in the background (one thread per batch)."""
        keys = [k for k in keys if k in self.where and k not in self.cache and k not in self.pending]
        if not keys:
            return
        ev = threading.Event()

        def run():
            for k in keys:
                try:
                    self.cache[k] = self._fetch(k)
                except Exception as e:
                    self.cache[k] = e
            ev.set()
        for k in keys:
            self.pending[k] = ev
        threading.Thread(target=run, daemon=True).start()

    def _read(self, k, first=None):
        if k in self.pending:
            self.pending.pop(k).wait()
        a = self.cache.pop(k, None) if first is None else self.cache.get(k)
        if a is None:
            a = self._fetch(k)
            if first is not None:
                self.cache[k] = a
        if isinstance(a, Exception):
            raise a
        dt = self.where[k][1]
        return (a if first is None else a[first]), dt

    def drop(self, k):
        self.cache.pop(k, None)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="checkpoint directory, or hf://org/name@revision")
    ap.add_argument("out")
    ap.add_argument("--experts", default="q4_0", choices=["q4_0", "q8_0", "bf16", "f32"])
    ap.add_argument("--trunk", default="q8_0", choices=["q4_0", "q8_0", "bf16", "f32"])
    ap.add_argument("--head", default=None, help="lm_head dtype (default: --trunk)")
    ap.add_argument("--embed", default=None, help="embedding dtype (default: --trunk)")
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json to embed (default: from the source)")
    ap.add_argument("--workers", type=int, default=12, help="parallel range requests (Hub source)")
    a = ap.parse_args()
    head_t, emb_t = a.head or a.trunk, a.embed or a.trunk

    tok_bytes = None
    if a.src.startswith("hf://"):
        repo, _, rev = a.src[5:].partition("@")
        src = HubSource(repo, rev or "main", a.workers)
        if not a.tokenizer:
            tok_bytes = src._get_small("tokenizer.json")
    else:
        src = HFSource(a.src)
        tp = os.path.join(a.src, "tokenizer.json")
        if not a.tokenizer and os.path.exists(tp):
            tok_bytes = open(tp, "rb").read()
    if a.tokenizer:
        tok_bytes = open(a.tokenizer, "rb").read()
    cfg = normalise_config(src.cfg)
    H, L, E = cfg["hidden"], cfg["layers"], cfg["n_experts"]
    nh, kvh, hd = cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    nk, nv, dk, dv = cfg["lin_k_heads"], cfg["lin_v_heads"], cfg["lin_k_dim"], cfg["lin_v_dim"]
    MI, SI = cfg["moe_inter"], cfg["shared_inter"]
    conv_dim = 2 * nk * dk + nv * dv

    pre = "model.language_model." if src.has("model.language_model.embed_tokens.weight") else "model."
    P = lambda l: f"{pre}layers.{l}."

    # (name, shape, dtype, producer) ; producer() -> float32 array of `shape`
    def one_plus(k):
        return lambda: 1.0 + src.get(k).reshape(1, -1)

    def cat(*ks):
        return lambda: np.concatenate([src.get(k).reshape(-1, H) for k in ks], 0)
    plan = [("embed", [cfg["vocab"], H], emb_t, lambda: src.get(pre + "embed_tokens.weight"))]
    for l in range(L):
        p = P(l)
        plan += [(f"l{l}.in_norm", [1, H], "f32", one_plus(p + "input_layernorm.weight")),
                 (f"l{l}.post_norm", [1, H], "f32", one_plus(p + "post_attention_layernorm.weight"))]
        if cfg["layer_types"][l] == "full":
            a_ = p + "self_attn."
            plan += [(f"l{l}.attn_qkv", [2 * nh * hd + 2 * kvh * hd, H], a.trunk,
                      cat(a_ + "q_proj.weight", a_ + "k_proj.weight", a_ + "v_proj.weight")),
                     (f"l{l}.attn_o", [H, nh * hd], a.trunk, lambda k=a_ + "o_proj.weight": src.get(k)),
                     (f"l{l}.q_norm", [1, hd], "f32", one_plus(a_ + "q_norm.weight")),
                     (f"l{l}.k_norm", [1, hd], "f32", one_plus(a_ + "k_norm.weight"))]
        else:
            a_ = p + "linear_attn."
            plan += [(f"l{l}.lin_in", [conv_dim + nv * dv + 2 * nv, H], a.trunk,
                      cat(a_ + "in_proj_qkv.weight", a_ + "in_proj_z.weight", a_ + "in_proj_b.weight",
                          a_ + "in_proj_a.weight")),
                     (f"l{l}.lin_conv", [conv_dim, cfg["lin_conv"]], "f32",
                      lambda k=a_ + "conv1d.weight": src.get(k).reshape(conv_dim, -1)),
                     (f"l{l}.lin_A", [1, nv], "f32", lambda k=a_ + "A_log": -np.exp(src.get(k)).reshape(1, -1)),
                     (f"l{l}.lin_dt_bias", [1, nv], "f32", lambda k=a_ + "dt_bias": src.get(k).reshape(1, -1)),
                     (f"l{l}.lin_norm", [1, dv], "f32", lambda k=a_ + "norm.weight": src.get(k).reshape(1, -1)),
                     (f"l{l}.lin_out", [H, nv * dv], a.trunk, lambda k=a_ + "out_proj.weight": src.get(k))]
        m = p + "mlp."
        plan += [(f"l{l}.router", [E + 1, H], "f32", cat(m + "gate.weight", m + "shared_expert_gate.weight")),
                 (f"l{l}.shared_gu", [2 * SI, H], a.trunk,
                  cat(m + "shared_expert.gate_proj.weight", m + "shared_expert.up_proj.weight")),
                 (f"l{l}.shared_down", [H, SI], a.trunk, lambda k=m + "shared_expert.down_proj.weight": src.get(k))]
    plan += [("final_norm", [1, H], "f32", one_plus(pre + "norm.weight"))]
    if not cfg["tie_embeddings"]:
        plan += [("lm_head", [cfg["vocab"], H], head_t, lambda: src.get("lm_head.weight"))]

    gu_bytes = 2 * MI * row_bytes(a.experts, H)
    dn_bytes = H * row_bytes(a.experts, MI)
    stride = align(gu_bytes + dn_bytes)

    def layout(header_len):
        off = align(16 + header_len)
        tens = {}
        for name, shape, dt, _ in plan:
            nb = shape[0] * row_bytes(dt, shape[1])
            tens[name] = {"dtype": dt, "shape": shape, "offset": off, "nbytes": nb}
            off = align(off + nb)
        exp = {"dtype": a.experts, "offset": off, "stride": stride, "gate_up_bytes": gu_bytes,
               "down_bytes": dn_bytes, "layers": list(range(L)), "n_experts": E}
        total = off + stride * E * L
        blobs = {}
        if tok_bytes is not None:
            blobs["tokenizer.json"] = {"offset": total, "nbytes": len(tok_bytes)}
            total = align(total + len(tok_bytes))
        return {"format": "mc5", "version": 1, "config": cfg, "tensors": tens, "experts": exp,
                "blobs": blobs, "source": a.src}, total

    hdr, _ = layout(0)
    hlen = len(json.dumps(hdr)) + 1024
    hdr, total = layout(hlen)
    hb = json.dumps(hdr).encode()
    hb = hb + b" " * (hlen - len(hb))
    print(f"[mc5] {L} layers ({cfg['layer_types'].count('linear')} Gated DeltaNet, "
          f"{cfg['layer_types'].count('full')} full attention) x {E} experts, expert block {stride/1e6:.2f} MB "
          f"({a.experts}), trunk {a.trunk}, file {total/1e9:.2f} GB", flush=True)

    hub = isinstance(src, HubSource)

    def expert_keys(l):
        x = P(l) + "mlp.experts."
        return [x + "gate_up_proj", x + "down_proj"] if src.has(x + "gate_up_proj") else []
    t0 = time.time()
    with open(a.out, "wb") as f:
        f.truncate(total)
        f.write(b"MC5PACK1" + struct.pack("<Q", hlen) + hb)
        for name, shape, dt, make in plan:
            w = np.asarray(make(), np.float32)
            if list(w.reshape(-1, shape[1]).shape) != shape:
                sys.exit(f"{name}: shape {list(w.shape)} != expected {shape}")
            data = encode(w.reshape(shape), dt)
            t = hdr["tensors"][name]
            assert len(data) == t["nbytes"], (name, len(data), t["nbytes"])
            f.seek(t["offset"])
            f.write(data)
            print(f"\r[mc5] trunk: {name:24s}", end="", flush=True)
        ex = hdr["experts"]
        if hub:
            src.prefetch(expert_keys(0))
        for l in range(L):
            if hub and l + 1 < L:
                src.prefetch(expert_keys(l + 1))
            for e in range(E):
                g, u, d = src.expert(l, e) if pre == "model." else expert_q36(src, P(l), e)
                blk = encode(np.concatenate([g, u], 0), a.experts) + encode(d, a.experts)
                assert len(blk) == gu_bytes + dn_bytes
                f.seek(ex["offset"] + (l * E + e) * stride)
                f.write(blk)
            if hub:
                for k in expert_keys(l):
                    src.drop(k)
            el = time.time() - t0
            extra = f", fetched {src.fetched/1e9:.1f} GB" if hub else ""
            print(f"\r[mc5] experts: layer {l + 1}/{L}, {el/60:.1f} min{extra}          ", end="", flush=True)
        if tok_bytes is not None:
            f.seek(hdr["blobs"]["tokenizer.json"]["offset"])
            f.write(tok_bytes)
    print(f"\n[mc5] wrote {a.out}" + (" (tokenizer embedded)" if tok_bytes else " (no tokenizer: pass --tokenizer)"))


def expert_q36(src, p, e):
    """Experts under model.language_model.: fused [E, 2I, H] / [E, H, I], or per expert."""
    x = p + "mlp.experts."
    if src.has(f"{x}{e}.gate_proj.weight"):
        return (src.get(f"{x}{e}.gate_proj.weight"), src.get(f"{x}{e}.up_proj.weight"),
                src.get(f"{x}{e}.down_proj.weight"))
    gu = src._f32(*src._read(x + "gate_up_proj", e))
    I = gu.shape[0] // 2
    return gu[:I], gu[I:], src._f32(*src._read(x + "down_proj", e))


if __name__ == "__main__":
    main()
