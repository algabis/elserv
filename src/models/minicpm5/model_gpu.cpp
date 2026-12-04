// model_gpu.cpp - MiniCPM5 forward pass with a GPU (gpu.h), CPU and GPU working together.
//
// VRAM holds the trunk (attention, dense layer, router, shared expert, output head), the KV
// cache and as many routed experts as fit. Per MoE layer:
//
//   GPU   norm, q/k/v, rope, attention, o, norm, router  --(x, router logits: 9 KB)-->  CPU
//   GPU   shared expert; routed experts resident in VRAM          CPU   route; other experts
//   GPU   h += shared + resident experts + CPU part  <--(CPU part: 8 KB)--
//
// The host waits once per MoE layer, for the router logits. Everything else is queued.
#include <algorithm>
#include <cmath>
#include <cstring>
#include "common.h"
#include "diag.h"
#include "model.h"

namespace elserv {

bool Model::gpu_init() {
    gpu_info_ = gpu::init(0);
    if (!gpu_info_.ok) {
        diag::log("gpu", "no GPU: %s", gpu_info_.error.c_str());
        diag::note("gpu", "none (" + gpu_info_.error + ")");
        return false;
    }
    // The trunk and KV cache must fit; experts take whatever is left.
    const Footprint fp = footprint(path_);
    const double kv = fp.kv_bytes_per_token * opt_.ctx;
    const double need = fp.dense_bytes_per_token + kv + 0.25e9 + opt_.gpu_reserve;
    diag::log("gpu", "%s %s (cc %d.%d): %s free; trunk %s + KV %s (ctx %d) needed", gpu::api(), gpu_info_.name.c_str(),
              gpu_info_.cc_major, gpu_info_.cc_minor, human_bytes(gpu_info_.vram_free).c_str(),
              human_bytes(fp.dense_bytes_per_token).c_str(), human_bytes(kv).c_str(), opt_.ctx);
    if (need > gpu_info_.vram_free) {
        if (opt_.verbose)
            fprintf(stderr, "gpu: %s has %s free, the trunk and KV cache need %s: running on the CPU\n",
                    gpu_info_.name.c_str(), human_bytes(gpu_info_.vram_free).c_str(), human_bytes(need).c_str());
        diag::note("gpu", gpu_info_.name + " (too little free VRAM)");
        return false;
    }
    return true;
}

const void* Model::gpu_upload(const Tensor& t) {
    void* d = gpu::alloc(t.bytes());
    if (!d) die("out of VRAM uploading the trunk");
    if (mmap_mode_) gpu::upload(d, t.data, t.bytes());
    else gpu::upload(d, t.data, t.bytes());  // trunk tensors are resident in RAM in stream mode too
    g_allocs_.push_back(d);
    return d;
}

const float* Model::gpu_upload_f32(const float* p, size_t n) {
    void* d = gpu::alloc(n * sizeof(float));
    if (!d) die("out of VRAM uploading the trunk");
    gpu::upload(d, p, n * sizeof(float));
    g_allocs_.push_back(d);
    return (const float*)d;
}

void Model::gpu_load() {
    ELSERV_TIMED("load.gpu", 0);
    const Config& g = cfg_;
    const int Hd = g.hidden, D = g.head_dim, nh = g.heads, kvh = g.kv_heads, E = g.n_experts, K = g.topk;
    const int MI = g.moe_inter, shI = g.moe_inter * g.n_shared, maxI = std::max(g.inter, shI);
    const int T = Tmax_, A = T * K;
    const double t0 = now_s();

    // trunk
    GL_.resize(g.layers);
    for (int l = 0; l < g.layers; l++) {
        const Layer& y = L_[l];
        GpuLayer& G = GL_[l];
        G.in_norm = gpu_upload_f32(y.in_norm, Hd);
        G.post_norm = gpu_upload_f32(y.post_norm, Hd);
        G.q = gpu_upload(y.q);
        G.k = gpu_upload(y.k);
        G.v = gpu_upload(y.v);
        G.o = gpu_upload(y.o);
        if (!g.moe[l]) {
            G.gate = gpu_upload(y.gate);
            G.up = gpu_upload(y.up);
            G.down = gpu_upload(y.down);
        } else {
            G.router = gpu_upload_f32(y.router, (size_t)E * Hd);
            G.sh_gate = gpu_upload(y.sh_gate);
            G.sh_up = gpu_upload(y.sh_up);
            G.sh_down = gpu_upload(y.sh_down);
        }
    }
    g_head_ = gpu_upload(head_);
    g_final_norm_ = gpu_upload_f32(final_norm_, Hd);
    g_trunk_bytes_ = gpu::vram_used_by_us();

    // KV cache (f16) and scratch
    auto dalloc = [&](size_t bytes) {
        void* p = gpu::alloc(bytes);
        if (!p) die("out of VRAM allocating the GPU KV cache and scratch");
        g_allocs_.push_back(p);
        return p;
    };
    const size_t kvn = (size_t)g.layers * kvh * opt_.ctx * D;
    g_kc_ = (uint16_t*)dalloc(kvn * 2);
    g_vc_ = (uint16_t*)dalloc(kvn * 2);
    gpu::memset0(g_kc_, kvn * 2);
    gpu::memset0(g_vc_, kvn * 2);
    g_kv_bytes_ = 4.0 * kvn;
    const double before = gpu::vram_used_by_us();
    auto f = [&](size_t n) { return (float*)dalloc(n * sizeof(float)); };
    g_h_ = f((size_t)T * Hd); g_xn_ = f((size_t)T * Hd); g_qg_ = f((size_t)T * 2 * nh * D);
    g_kb_ = f((size_t)T * kvh * D); g_vb_ = f((size_t)T * kvh * D); g_att_ = f((size_t)T * nh * D);
    g_g_ = f((size_t)T * maxI); g_u_ = f((size_t)T * maxI); g_hh_ = f((size_t)T * maxI);
    g_mo_ = f((size_t)T * Hd); g_rlog_ = f((size_t)T * E); g_logits_ = f((size_t)T * g.vocab);
    g_cs_ = f((size_t)T * D / 2); g_sn_ = f((size_t)T * D / 2);
    g_eg_ = f((size_t)A * 2 * MI); g_eh_ = f((size_t)A * MI); g_ey_ = f((size_t)A * Hd);
    const size_t elist = (size_t)A * (2 * sizeof(void*) + 2 * sizeof(int) + sizeof(float)) + (T + 1) * sizeof(int) + 64;
    g_elist_ = (uint8_t*)dalloc(elist);
    g_scratch_bytes_ = gpu::vram_used_by_us() - before;
    p_xn_ = (float*)gpu::host_alloc((size_t)T * Hd * 4);
    p_rlog_ = (float*)gpu::host_alloc((size_t)T * E * 4);
    p_mo_ = (float*)gpu::host_alloc((size_t)T * Hd * 4);
    p_logits_ = (float*)gpu::host_alloc((size_t)T * g.vocab * 4);
    p_rope_ = (float*)gpu::host_alloc((size_t)T * D * 4);
    p_elist_ = (uint8_t*)gpu::host_alloc(elist);
    g_ev_ = gpu::event_create();
    gpu::sync();

    // routed experts: as many as fit, the same number in every MoE layer
    const int n_moe = (int)moe_layers(), nkeys = n_moe * E;
    g_expert_.assign(nkeys, nullptr);
    const double room = gpu::vram_free() - opt_.gpu_reserve;
    int n = room > 0 ? (int)std::floor(room / (double)expert_stride_) : 0;
    if (opt_.gpu_experts >= 0) n = std::min(n, opt_.gpu_experts);
    const int per = std::min(E, n / std::max(1, n_moe));
    std::vector<uint8_t> buf(mmap_mode_ ? 0 : expert_stride_);
    for (int m = 0; m < n_moe && per > 0; m++) {
        uint8_t* blk = (uint8_t*)gpu::alloc((size_t)per * expert_stride_);
        if (!blk) break;
        g_allocs_.push_back(blk);
        for (int i = 0; i < per; i++) {
            const int key = m * E + i;
            const uint64_t off = expert_off_ + (uint64_t)key * expert_stride_;
            const uint8_t* src = map_ + off;
            if (!mmap_mode_) {
                file_.read_at(buf.data(), expert_bytes_, off);
                src = buf.data();
            }
            gpu::upload(blk + (size_t)i * expert_stride_, src, expert_bytes_);
            g_expert_[key] = blk + (size_t)i * expert_stride_;
            g_expert_count_++;
        }
    }
    g_expert_bytes_ = (double)g_expert_count_ * expert_stride_;
    diag::set_vram_reader([] { return gpu::vram_used_by_us(); });
    const double dt = now_s() - t0;
    diag::log("gpu", "uploaded in %.2f s: trunk %s, KV %s, scratch %s, %d experts (%d per layer, %s); %s VRAM free",
              dt, human_bytes(g_trunk_bytes_).c_str(), human_bytes(g_kv_bytes_).c_str(),
              human_bytes(g_scratch_bytes_).c_str(), g_expert_count_, per, human_bytes(g_expert_bytes_).c_str(),
              human_bytes(gpu::vram_free()).c_str());
}

void Model::rope_tables(int T, int pos) {
    const int half = cfg_.head_dim / 2;
    float* cs = p_rope_;
    float* sn = p_rope_ + (size_t)T * half;
    for (int t = 0; t < T; t++) {
        const float p = (float)(pos + t);
        for (int i = 0; i < half; i++) {
            const float a = p * inv_freq_[i];  // same float product as the CPU path
            cs[(size_t)t * half + i] = (float)std::cos((double)a);
            sn[(size_t)t * half + i] = (float)std::sin((double)a);
        }
    }
    gpu::h2d(g_cs_, cs, (size_t)T * half * 4);
    gpu::h2d(g_sn_, sn, (size_t)T * half * 4);
}

void Model::gpu_routed_experts(int l, int T, const std::vector<char>& on_gpu) {
    const Config& g = cfg_;
    const int E = g.n_experts, K = g.topk, Hd = g.hidden, MI = g.moe_inter;
    const int Amax = Tmax_ * K;
    // list layout (host and device alike): Wgu[Amax] Wd[Amax] xrow[Amax] ident[Amax] w[Amax] first[T+1]
    const void** wgu = (const void**)p_elist_;
    const void** wd = wgu + Amax;
    int* xrow = (int*)(wd + Amax);
    int* ident = xrow + Amax;
    float* w = (float*)(ident + Amax);
    int* first = (int*)(w + Amax);
    const size_t o_wd = (uint8_t*)wd - p_elist_, o_xrow = (uint8_t*)xrow - p_elist_;
    const size_t o_ident = (uint8_t*)ident - p_elist_, o_w = (uint8_t*)w - p_elist_;
    const size_t o_first = (uint8_t*)first - p_elist_;
    int a = 0;
    for (int t = 0; t < T; t++) {
        first[t] = a;
        for (int k = 0; k < K; k++) {  // ridx_ is ascending per token: fixed sum order
            const int e = ridx_[(size_t)t * K + k];
            if (!on_gpu[e]) continue;
            const uint8_t* blk = g_expert_[(size_t)L_[l].moe_idx * E + e];
            wgu[a] = blk;
            wd[a] = blk + expert_gu_bytes_;
            xrow[a] = t;
            ident[a] = a;
            w[a] = rw_[(size_t)t * K + k];
            a++;
        }
    }
    first[T] = a;
    if (a == 0) return;
    ELSERV_TIMED("op.gpu.experts_queue", 0);
    gpu::label("experts");
    const size_t bytes = o_first + (T + 1) * sizeof(int);
    gpu::h2d(g_elist_, p_elist_, bytes);
    gpu::matvec_batched(expert_t_, (const void* const*)g_elist_, 2 * MI, Hd, g_xn_, Hd, (const int*)(g_elist_ + o_xrow),
                        a, g_eg_, 2 * MI);
    gpu::silu_mul(g_eg_, g_eg_ + MI, 2 * MI, g_eh_, a, MI);
    gpu::matvec_batched(expert_t_, (const void* const*)(g_elist_ + o_wd), Hd, MI, g_eh_, MI,
                        (const int*)(g_elist_ + o_ident), a, g_ey_, Hd);
    gpu::weighted_sum(g_ey_, Hd, (const float*)(g_elist_ + o_w), (const int*)(g_elist_ + o_first), T, Hd, g_h_, true);
    gpu::flush();  // start them now: they overlap the CPU's experts
}

void Model::forward_gpu(const int* tokens, int n, int pos, float* logits, bool all_logits) {
    const Config& g = cfg_;
    const int Hd = g.hidden, D = g.head_dim, nh = g.heads, kvh = g.kv_heads, E = g.n_experts;
    const int qgw = 2 * nh * D, kvw = kvh * D, shI = g.moe_inter * g.n_shared;
    for (int c0 = 0; c0 < n; c0 += Tmax_) {
        const int T = std::min(Tmax_, n - c0), p0 = pos + c0;
        pool_->set_active(T > 1 ? tp_ : td_);
        diag::set_phase(T > 1 ? diag::PREFILL : diag::DECODE);
        diag::add_tokens(diag::phase(), (uint64_t)T);
        if (T > 1) diag::log("model", "prefill chunk %d..%d of %d at position %d (gpu)", c0, c0 + T, n, p0);
        ELSERV_TIMED("model.forward", 0);
        {
            ELSERV_TIMED("op.embed", (double)T * embed_.rb);
            for (int t = 0; t < T; t++) embed(tokens[c0 + t], p_xn_ + (size_t)t * Hd);
            gpu::label("embed");
            gpu::h2d(g_h_, p_xn_, (size_t)T * Hd * 4);
            rope_tables(T, p0);
        }
        for (int l = 0; l < g.layers; l++) {
            const Layer& y = L_[l];
            const GpuLayer& G = GL_[l];
            {
                ELSERV_TIMED("op.gpu.attn_queue", 0);
                gpu::label("attn");
                gpu::rmsnorm(g_h_, G.in_norm, g_xn_, T, Hd, g.eps);
                gpu::matvec(y.q.t, G.q, y.q.rows, Hd, g_xn_, Hd, T, g_qg_, qgw);
                gpu::matvec(y.k.t, G.k, kvw, Hd, g_xn_, Hd, T, g_kb_, kvw);
                gpu::matvec(y.v.t, G.v, kvw, Hd, g_xn_, Hd, T, g_vb_, kvw);
                gpu::rope_kv(g_qg_, qgw, 2 * D, nh, g_kb_, g_vb_, kvh, D, T, p0, g_cs_, g_sn_, g_kc_, g_vc_, l, opt_.ctx);
                gpu::attention(g_qg_, qgw, 2 * D, D, g_kc_, g_vc_, l, opt_.ctx, nh, kvh, D, T, p0, g_att_);
                gpu::matvec(y.o.t, G.o, Hd, nh * D, g_att_, nh * D, T, g_h_, Hd, true);
                gpu::rmsnorm(g_h_, G.post_norm, g_xn_, T, Hd, g.eps);
                gpu::flush();
            }
            if (!g.moe[l]) {
                ELSERV_TIMED("op.gpu.dense_queue", 0);
                gpu::label("dense");
                const int I = g.inter;
                gpu::matvec(y.gate.t, G.gate, I, Hd, g_xn_, Hd, T, g_g_, I);
                gpu::matvec(y.up.t, G.up, I, Hd, g_xn_, Hd, T, g_u_, I);
                gpu::silu_mul(g_g_, g_u_, I, g_hh_, T, I);
                gpu::matvec(y.down.t, G.down, Hd, I, g_hh_, I, T, g_h_, Hd, true);
                continue;
            }
            {
                ELSERV_TIMED("op.gpu.router_queue", 0);
                gpu::label("router");
                gpu::matvec(DType::F32, G.router, E, Hd, g_xn_, Hd, T, g_rlog_, E);
                gpu::d2h(p_xn_, g_xn_, (size_t)T * Hd * 4);
                gpu::d2h(p_rlog_, g_rlog_, (size_t)T * E * 4);
                gpu::record(g_ev_);
                gpu::label("shared");
                // shared expert: queued behind the copies, runs while the CPU does its experts
                gpu::matvec(y.sh_gate.t, G.sh_gate, shI, Hd, g_xn_, Hd, T, g_g_, shI);
                gpu::matvec(y.sh_up.t, G.sh_up, shI, Hd, g_xn_, Hd, T, g_u_, shI);
                gpu::silu_mul(g_g_, g_u_, shI, g_hh_, T, shI);
                gpu::matvec(y.sh_down.t, G.sh_down, Hd, shI, g_hh_, shI, T, g_h_, Hd, true);
            }
            {
                // Host waits for this layer's attention and router: the GPU time the CPU
                // cannot hide.
                ELSERV_TIMED("op.gpu.wait", 0);
                gpu::wait(g_ev_);
            }
            memcpy(xn_.data(), p_xn_, (size_t)T * Hd * 4);
            memcpy(rlog_.data(), p_rlog_, (size_t)T * E * 4);
            {
                ELSERV_TIMED("op.ffn.norm", 0);  // the CPU experts' 8-bit activations
                pool_->run(T, [&](int t, int) {
                    quantize_q8a(xn_.data() + (size_t)t * Hd, xq_.data() + (size_t)t * (Hd / QK), Hd);
                });
            }
            const double t1 = now_s();
            moe_routed(l, T);
            rs_.t_moe += now_s() - t1;
            {
                ELSERV_TIMED("op.gpu.cpu_part", 0);
                gpu::label("cpu_part");
                memcpy(p_mo_, mlp_out_.data(), (size_t)T * Hd * 4);
                gpu::h2d(g_mo_, p_mo_, (size_t)T * Hd * 4);
                gpu::add(g_h_, g_mo_, nullptr, (size_t)T * Hd);
                gpu::flush();  // the next layer starts from here; do not leave it buffered
            }
        }
        const int tfirst = all_logits ? 0 : T - 1;
        if (all_logits || c0 + T == n) {
            ELSERV_TIMED("op.head", head_.bytes());
            const int nt = T - tfirst;
            gpu::label("head");
            gpu::rmsnorm(g_h_ + (size_t)tfirst * Hd, g_final_norm_, g_xn_, nt, Hd, g.eps);
            gpu::matvec(head_.t, g_head_, g.vocab, Hd, g_xn_, Hd, nt, g_logits_, g.vocab);
            gpu::d2h(p_logits_, g_logits_, (size_t)nt * g.vocab * 4);
            gpu::sync();
            float* dst = all_logits ? logits + (size_t)c0 * g.vocab : logits;
            memcpy(dst, p_logits_, (size_t)nt * g.vocab * 4);
        } else {
            ELSERV_TIMED("op.gpu.wait", 0);
            gpu::sync();
        }
    }
}

}  // namespace elserv
