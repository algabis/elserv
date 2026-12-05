// model_gpu.cpp - Qwen3.6 forward pass with a GPU (gpu.h), CPU and GPU working together.
//
// VRAM holds the trunk (Gated DeltaNet and attention, router, shared expert, output head),
// the KV cache, the recurrent state and an adaptive cache of routed experts (gpu_cache.h).
// Per layer:
//
//   GPU   norm, DeltaNet or attention, norm, router, top-k        --(x, ids, weights)-->  CPU
//   GPU   shared expert; the routed experts in VRAM               CPU   the others (misses)
//   GPU   h += shared + resident experts, then waits for the CPU part  <--(8 KB)--
//
// The host queues a whole step (all layers) at once and then serves each layer's misses as
// its routing arrives; the GPU and host signal each other through flags in host-mapped
// memory, so no layer pays for a host round trip or a kernel launch on its critical path.
// With a warm cache most layers have no misses and the GPU never waits.
#include <algorithm>
#include <atomic>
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

// Tensors of one type in one allocation, back to back (so one matvec can cover them all).
bool Model::gpu_upload_cat(std::initializer_list<std::pair<const Tensor*, const void**>> parts) {
    const DType t = parts.begin()->first->t;
    size_t total = 0;
    for (auto& p : parts) {
        if (p.first->t != t) {
            for (auto& q : parts) *q.second = gpu_upload(*q.first);
            return false;
        }
        total += p.first->bytes();
    }
    uint8_t* d = (uint8_t*)gpu::alloc(total);
    if (!d) die("out of VRAM uploading the trunk");
    g_allocs_.push_back(d);
    size_t off = 0;
    for (auto& p : parts) {
        gpu::upload(d + off, p.first->data, p.first->bytes());
        *p.second = d + off;
        off += p.first->bytes();
    }
    return true;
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
    const int MI = g.moe_inter, SI = g.shared_inter, nv = g.lin_v_heads, dk = g.lin_k_dim, dv = g.lin_v_dim;
    const int T = Tmax_, A = T * K, QW = 2 * nh * D + 2 * kvh * D, LW = g.lin_in_rows(), C = g.conv_dim();
    const int AW = std::max(nh * D, nv * dv);
    const double t0 = now_s();

    // trunk
    GL_.resize(g.layers);
    for (int l = 0; l < g.layers; l++) {
        const Layer& y = L_[l];
        GpuLayer& G = GL_[l];
        G.in_norm = gpu_upload_f32(y.in_norm, Hd);
        G.post_norm = gpu_upload_f32(y.post_norm, Hd);
        if (g.full[l]) {
            G.qkv = gpu_upload(y.qkv);
            G.o = gpu_upload(y.o);
            G.q_norm = gpu_upload_f32(y.q_norm, D);
            G.k_norm = gpu_upload_f32(y.k_norm, D);
        } else {
            G.lin_in = gpu_upload(y.lin_in);
            G.lin_out = gpu_upload(y.lin_out);
            G.conv = gpu_upload_f32(y.conv, (size_t)C * g.lin_conv);
            G.A = gpu_upload_f32(y.A, nv);
            G.dt_bias = gpu_upload_f32(y.dt_bias, nv);
            G.lin_norm = gpu_upload_f32(y.lin_norm, dv);
        }
        G.router = gpu_upload_f32(y.router, (size_t)(E + 1) * Hd);
        G.sh_gu = gpu_upload(y.sh_gu);
        G.sh_down = gpu_upload(y.sh_down);
    }
    g_head_ = gpu_upload(head_);
    g_final_norm_ = gpu_upload_f32(final_norm_, Hd);
    g_trunk_bytes_ = gpu::vram_used_by_us();

    // KV cache (f16), recurrent state and scratch
    auto dalloc = [&](size_t bytes) {
        void* p = gpu::alloc(bytes);
        if (!p) die("out of VRAM allocating the GPU KV cache and scratch");
        g_allocs_.push_back(p);
        return p;
    };
    const size_t kvn = (size_t)n_full_ * kvh * opt_.ctx * D;
    g_kc_ = (uint16_t*)dalloc(std::max<size_t>(1, kvn) * 2);
    g_vc_ = (uint16_t*)dalloc(std::max<size_t>(1, kvn) * 2);
    gpu::memset0(g_kc_, kvn * 2);
    gpu::memset0(g_vc_, kvn * 2);
    const size_t sn = (size_t)n_lin_ * nv * dk * dv, cn = (size_t)n_lin_ * C * (g.lin_conv - 1);
    g_S_ = (float*)dalloc(std::max<size_t>(1, sn) * 4);
    g_convst_ = (float*)dalloc(std::max<size_t>(1, cn) * 4);
    g_kv_bytes_ = 4.0 * kvn + 4.0 * (sn + cn);
    const double before = gpu::vram_used_by_us();
    auto f = [&](size_t n) { return (float*)dalloc(n * sizeof(float)); };
    g_h_ = f((size_t)T * Hd); g_xn_ = f((size_t)T * Hd); g_qg_ = f((size_t)T * QW); g_att_ = f((size_t)T * AW);
    g_lin_ = f((size_t)T * LW); g_conv_ = f((size_t)T * C);
    g_g_ = f((size_t)T * 2 * SI); g_hh_ = f((size_t)T * SI);
    g_mo_ = f((size_t)T * Hd); g_rlog_ = f((size_t)T * (E + 1)); g_logits_ = f((size_t)T * g.vocab);
    g_cs_ = f((size_t)T * D / 2); g_sn_ = f((size_t)T * D / 2);
    g_eg_ = f((size_t)A * 2 * MI); g_eh_ = f((size_t)A * MI); g_ey_ = f((size_t)A * Hd);
    g_ids_ = (int*)dalloc((size_t)A * sizeof(int));
    g_xq_ = dalloc(gpu::q8_bytes(T, Hd));
    g_hq_ = dalloc(gpu::q8_bytes(T, SI));
    g_aq_ = dalloc(gpu::q8_bytes(T, AW));
    g_w_ = f((size_t)A);
    const int n_moe = (int)moe_layers(), nkeys = n_moe * E;
    g_table_ = (const void**)dalloc((size_t)nkeys * sizeof(void*));
    g_scratch_bytes_ = gpu::vram_used_by_us() - before;
    p_xn_ = (float*)gpu::host_alloc((size_t)T * Hd * 4);
    p_logits_ = (float*)gpu::host_alloc((size_t)T * g.vocab * 4);
    p_rope_ = (float*)gpu::host_alloc((size_t)T * D * 4);
    p_table_ = (const void**)gpu::host_alloc((size_t)nkeys * sizeof(void*));
    p_lxn_ = (float*)gpu::host_alloc_mapped((size_t)n_moe * T * Hd * 4);
    p_lids_ = (int*)gpu::host_alloc_mapped((size_t)n_moe * A * 4);
    p_lw_ = (float*)gpu::host_alloc_mapped((size_t)n_moe * A * 4);
    m_mo_ = (float*)gpu::host_alloc_mapped((size_t)n_moe * T * Hd * 4);
    m_flags_ = (uint32_t*)gpu::host_alloc_mapped((size_t)3 * n_moe * 4);
    memset(m_flags_, 0, (size_t)3 * n_moe * 4);
    moe_layer_.assign(n_moe, 0);
    for (int l = 0; l < g.layers; l++) moe_layer_[L_[l].moe_idx] = l;
    gpu::reserve_scratch(std::max({(size_t)A * 2 * MI, (size_t)T * LW, (size_t)T * g.vocab, (size_t)T * QW}), nh, D);
    gpu::sync();

    // routed experts: as many slots as fit, first filled with the same number per MoE layer;
    // from then on the cache moves experts in and out by use (gpu_cache.h)
    const double room = gpu::vram_free() - opt_.gpu_reserve - 8.0 * expert_stride_;  // staging headroom
    int n = room > 0 ? (int)std::floor(room / (double)expert_stride_) : 0;
    n = std::min(n, nkeys);
    if (opt_.gpu_experts >= 0) n = std::min(n, opt_.gpu_experts);
    if (!dtype_quantized(expert_t_)) {  // the GPU expert kernels read q8_0/q4_0 only
        diag::log("gpu", "experts are %s: they run on the CPU", dtype_name(expert_t_));
        n = 0;
    }
    const int per = n / std::max(1, n_moe), extra = n - per * n_moe;
    std::vector<int> initial;
    for (int i = 0; i < E; i++)
        for (int m = 0; m < n_moe; m++)
            if (i < per || (i == per && m < extra)) initial.push_back(m * E + i);
    if (n > 0) {
        GpuExpertCache::Source src;
        src.map = mmap_mode_ ? map_ : nullptr;
        src.file = &file_;
        src.off0 = expert_off_;
        src.stride = expert_stride_;
        src.bytes = expert_bytes_;
        gcache_ = std::make_unique<GpuExpertCache>(nkeys, src);
        gcache_->fill(n, initial, opt_.gpu_reserve);
    }
    const int g_expert_count = gcache_ ? gcache_->resident() : 0;
    g_expert_bytes_ = gcache_ ? (double)gcache_->slots() * expert_stride_ : 0;
    diag::set_vram_reader([] { return gpu::vram_used_by_us(); });
    const double dt = now_s() - t0;
    diag::log("gpu", "uploaded in %.2f s: trunk %s, KV + state %s, scratch %s, %d experts (%d per layer, %s); %s VRAM free",
              dt, human_bytes(g_trunk_bytes_).c_str(), human_bytes(g_kv_bytes_).c_str(),
              human_bytes(g_scratch_bytes_).c_str(), g_expert_count, per, human_bytes(g_expert_bytes_).c_str(),
              human_bytes(gpu::vram_free()).c_str());
}

void Model::gpu_reset_state() {
    const Config& g = cfg_;
    gpu::memset0(g_S_, (size_t)n_lin_ * g.lin_v_heads * g.lin_k_dim * g.lin_v_dim * 4);
    gpu::memset0(g_convst_, (size_t)n_lin_ * g.conv_dim() * (g.lin_conv - 1) * 4);
}

void Model::rope_tables(int T, int pos) {
    const int half = cfg_.rope_dim / 2;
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

// The CPU's part of MoE layer m for step seq: wait (or, if !block, check) for the GPU's routing,
// run the experts the GPU does not have, hand the sum back. Returns false if not ready yet.
bool Model::gpu_service(int m, uint32_t seq, int T, bool block) {
    const Config& g = cfg_;
    const int Hd = g.hidden, K = g.topk, E = g.n_experts, A = Tmax_ * K;
    const int n_moe = (int)moe_layer_.size();
    volatile uint32_t* ready = m_flags_ + m;
    volatile uint32_t* done = m_flags_ + n_moe + m;
    volatile uint32_t* skip = m_flags_ + 2 * n_moe + m;
    if (*ready != seq) {
        if (!block) return false;
        ELSERV_TIMED("op.gpu.wait_routing", 0);
        const double t0 = now_s();
        bool told = false;
        while (*ready != seq) {
            cpu_relax();
            if (!told && now_s() - t0 > 5) {  // a stuck hand-off: say where
                told = true;
                fprintf(stderr, "elserv: gpu: step %u waiting 5 s for the routing of MoE layer %d (flags: ready %u, done %u)\n",
                        seq, m, (unsigned)*ready, (unsigned)*done);
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const int l = moe_layer_[m];
    memcpy(ridx_.data(), p_lids_ + (size_t)m * A, (size_t)T * K * 4);
    memcpy(rw_.data(), p_lw_ + (size_t)m * A, (size_t)T * K * 4);
    bool miss = false;
    for (int i = 0; i < T * K && !miss; i++) miss = p_table_[(size_t)m * E + ridx_[i]] == nullptr;
    if (miss) {
        memcpy(xn_.data(), p_lxn_ + (size_t)m * Tmax_ * Hd, (size_t)T * Hd * 4);
        ELSERV_TIMED("op.ffn.norm", 0);  // the CPU experts' 8-bit activations
        pool_->run(T, [&](int t, int) {
            quantize_q8a(xn_.data() + (size_t)t * Hd, xq_.data() + (size_t)t * (Hd / QK), Hd);
        });
    }
    const double t1 = now_s();
    moe_routed(l, T, true);  // with no misses: bookkeeping only
    rs_.t_moe += now_s() - t1;
    if (miss) memcpy(m_mo_ + (size_t)m * Tmax_ * Hd, mlp_out_.data(), (size_t)T * Hd * 4);
    *skip = miss ? 0u : 1u;
    std::atomic_thread_fence(std::memory_order_release);
    *done = seq;
    return true;
}

void Model::forward_gpu(const int* tokens, int n, int pos, float* logits, bool all_logits) {
    const Config& g = cfg_;
    const int Hd = g.hidden, D = g.head_dim, nh = g.heads, kvh = g.kv_heads, E = g.n_experts, K = g.topk;
    const int MI = g.moe_inter, SI = g.shared_inter, QW = 2 * nh * D + 2 * kvh * D;
    const int nk = g.lin_k_heads, nv = g.lin_v_heads, dk = g.lin_k_dim, dv = g.lin_v_dim;
    const int LW = g.lin_in_rows(), C = g.conv_dim();
    const int n_moe = (int)moe_layer_.size(), nkeys = n_moe * E, A = Tmax_ * K;
    for (int c0 = 0; c0 < n; c0 += Tmax_) {
        const int T = std::min(Tmax_, n - c0), p0 = pos + c0;
        pool_->set_active(T > 1 ? tp_ : td_);
        diag::set_phase(T > 1 ? diag::PREFILL : diag::DECODE);
        diag::add_tokens(diag::phase(), (uint64_t)T);
        if (T > 1) diag::log("model", "prefill chunk %d..%d of %d at position %d (gpu)", c0, c0 + T, n, p0);
        ELSERV_TIMED("model.forward", 0);
        const uint32_t seq = ++seq_;
        {
            ELSERV_TIMED("op.gpu.step_setup", 0);
            if (gcache_) gcache_->poll();
            for (int k = 0; k < nkeys; k++) p_table_[k] = gcache_ ? gcache_->get(k) : nullptr;
            gpu::label("embed");
            gpu::h2d(g_table_, p_table_, (size_t)nkeys * sizeof(void*));
            for (int t = 0; t < T; t++) embed(tokens[c0 + t], p_xn_ + (size_t)t * Hd);
            gpu::h2d(g_h_, p_xn_, (size_t)T * Hd * 4);
            rope_tables(T, p0);
        }
        int served = 0;  // MoE layers whose CPU part is done
        auto queue_layers = [&](bool serve) {
        for (int l = 0; l < g.layers; l++) {
            const Layer& y = L_[l];
            const GpuLayer& G = GL_[l];
            {
                ELSERV_TIMED("op.gpu.queue", 0);
                // One token: activations go 8-bit once per matrix input
                const bool dq = T == 1 && dtype_quantized(y.sh_gu.t);
                if (g.full[l]) {
                    gpu::label("attn");
                    const bool q8 = dq && dtype_quantized(y.qkv.t);
                    gpu::rmsnorm(g_h_, G.in_norm, g_xn_, T, Hd, g.eps, q8 ? g_xq_ : nullptr);
                    if (q8) gpu::matvec_q(y.qkv.t, G.qkv, QW, Hd, g_xq_, g_qg_);
                    else gpu::matvec(y.qkv.t, G.qkv, QW, Hd, g_xn_, Hd, T, g_qg_, QW);
                    float* kb = g_qg_ + 2 * nh * D;
                    gpu::norm_rope_kv(g_qg_, QW, 2 * D, nh, kb, kb + kvh * D, QW, kvh, D, g.rope_dim, G.q_norm, G.k_norm,
                                      g.eps, T, p0, g_cs_, g_sn_, g_kc_, g_vc_, y.att_idx, opt_.ctx);
                    const bool oq = dq && dtype_quantized(y.o.t);
                    gpu::attention(g_qg_, QW, 2 * D, D, g_kc_, g_vc_, y.att_idx, opt_.ctx, nh, kvh, D, T, p0, g_att_,
                                   oq ? g_aq_ : nullptr);
                    if (oq) gpu::matvec_q(y.o.t, G.o, Hd, nh * D, g_aq_, g_h_, true);
                    else gpu::matvec(y.o.t, G.o, Hd, nh * D, g_att_, nh * D, T, g_h_, Hd, true);
                } else {
                    gpu::label("deltanet");
                    const bool q8 = dq && dtype_quantized(y.lin_in.t);
                    gpu::rmsnorm(g_h_, G.in_norm, g_xn_, T, Hd, g.eps, q8 ? g_xq_ : nullptr);
                    if (q8) gpu::matvec_q(y.lin_in.t, G.lin_in, LW, Hd, g_xq_, g_lin_);
                    else gpu::matvec(y.lin_in.t, G.lin_in, LW, Hd, g_xn_, Hd, T, g_lin_, LW);
                    const int li = y.lin_idx;
                    gpu::conv_silu(g_lin_, LW, C, T, g.lin_conv, G.conv, g_convst_ + (size_t)li * C * (g.lin_conv - 1),
                                   g_conv_);
                    const bool oq = dq && dtype_quantized(y.lin_out.t);
                    gpu::gated_delta(g_conv_, C, nk, nv, dk, dv, g_lin_ + C, LW, G.A, G.dt_bias, G.lin_norm, g.eps,
                                     g_S_ + (size_t)li * nv * dk * dv, T, g_att_, oq ? g_aq_ : nullptr);
                    if (oq) gpu::matvec_q(y.lin_out.t, G.lin_out, Hd, nv * dv, g_aq_, g_h_, true);
                    else gpu::matvec(y.lin_out.t, G.lin_out, Hd, nv * dv, g_att_, nv * dv, T, g_h_, Hd, true);
                }
                gpu::rmsnorm(g_h_, G.post_norm, g_xn_, T, Hd, g.eps, dq ? g_xq_ : nullptr);
                const int m = y.moe_idx;
                // Queue at most `ahead` MoE layers past the last one served: the driver's
                // command buffer is finite, and a launch that blocks on a full buffer while the
                // GPU waits for this host to serve a layer would never return.
                static const int ahead_env = getenv("ELSERV_GPU_AHEAD") ? atoi(getenv("ELSERV_GPU_AHEAD")) : 4;
                const int ahead = gpu::profiling() ? 1 : ahead_env;
                while (serve && served < m - ahead) gpu_service(served++, seq, T, true);
                gpu::label("router");
                gpu::matvec(DType::F32, G.router, E + 1, Hd, g_xn_, Hd, T, g_rlog_, E + 1);
                // routing, and what the host needs for the misses, straight into host memory
                gpu::RoutePublish pub{p_lids_ + (size_t)m * A, p_lw_ + (size_t)m * A, p_lxn_ + (size_t)m * Tmax_ * Hd,
                                      g_xn_, Hd, m_flags_ + m, seq};
                gpu::moe_route_softmax(g_rlog_, E + 1, T, E, K, g_ids_, g_w_, &pub);
                gpu::label("shared");
                if (dq && dtype_quantized(y.sh_down.t)) {
                    gpu::matvec_q(y.sh_gu.t, G.sh_gu, 2 * SI, Hd, g_xq_, g_g_);
                    gpu::silu_mul(g_g_, g_g_ + SI, 2 * SI, g_hh_, 1, SI, g_hq_);
                    gpu::matvec_q(y.sh_down.t, G.sh_down, Hd, SI, g_hq_, g_mo_);
                } else {
                    gpu::matvec(y.sh_gu.t, G.sh_gu, 2 * SI, Hd, g_xn_, Hd, T, g_g_, 2 * SI);
                    gpu::silu_mul(g_g_, g_g_ + SI, 2 * SI, g_hh_, T, SI);
                    gpu::matvec(y.sh_down.t, G.sh_down, Hd, SI, g_hh_, SI, T, g_mo_, Hd);
                }
                gpu::add_gated(g_h_, g_mo_, g_rlog_ + E, E + 1, T, Hd);
                gpu::label("experts");
                if (gcache_) gpu::moe_experts(expert_t_, g_table_, m * E, g_ids_, g_w_, T, K, g_xn_, dq ? g_xq_ : nullptr, Hd, MI,
                                 expert_gu_bytes_, g_eg_, g_eh_, g_ey_, nullptr);
                // h += GPU experts' sum, then (once the host has it) the CPU's part
                gpu::label("cpu_part");
                if (gcache_)
                    gpu::wait_combine_add(m_flags_ + n_moe + m, seq, m_flags_ + 2 * n_moe + m,
                                          m_mo_ + (size_t)m * Tmax_ * Hd, g_h_, T, Hd, g_ey_, g_w_, g_ids_, K, g_table_,
                                          m * E);
                else
                    gpu::wait_add(m_flags_ + n_moe + m, seq, m_flags_ + 2 * n_moe + m, m_mo_ + (size_t)m * Tmax_ * Hd,
                                  g_h_, (size_t)T * Hd);
                gpu::flush();
            }
            // serve whatever routing has arrived, between launches
            while (serve && served < n_moe && moe_layer_[served] <= l && gpu_service(served, seq, T, false)) served++;
        }
        };
        const int tfirst = all_logits ? 0 : T - 1;
        const bool head = all_logits || c0 + T == n;
        auto queue_head = [&] {
        if (head) {
            gpu::label("head");
            const int nt = T - tfirst;
            gpu::rmsnorm(g_h_ + (size_t)tfirst * Hd, g_final_norm_, g_xn_, nt, Hd, g.eps);
            gpu::matvec(head_.t, g_head_, g.vocab, Hd, g_xn_, Hd, nt, g_logits_, g.vocab);
            gpu::d2h(p_logits_, g_logits_, (size_t)nt * g.vocab * 4);
            gpu::flush();
        }
        };
        // One token: the whole step is a graph captured on first use and replayed (one launch
        // instead of ~600), so the host is free to serve each layer as soon as it is routed.
        if (T == 1 && head && g_graphs_ && !gpu::profiling()) {
            ELSERV_TIMED("op.gpu.queue", 0);
            gpu::set_step(p0, seq);
            if (!g_graph_) {
                gpu::capture_begin();
                queue_layers(false);
                queue_head();
                g_graph_ = gpu::capture_end();
                diag::log("gpu", "decode step captured as a graph");
            }
            gpu::graph_launch(g_graph_);
            gpu::flush();
        } else {
            queue_layers(true);
            queue_head();
        }
        while (served < n_moe) gpu_service(served++, seq, T, true);
        {
            ELSERV_TIMED("op.gpu.wait", 0);
            gpu::sync();
        }
        if (head) {
            ELSERV_TIMED("op.head", head_.bytes());
            const int nt = T - tfirst;
            float* dst = all_logits ? logits + (size_t)c0 * g.vocab : logits;
            memcpy(dst, p_logits_, (size_t)nt * g.vocab * 4);
        }
        if (gcache_ && !pending_admit_.empty()) {
            ELSERV_TIMED("op.gpu.cache_admit", 0);
            gcache_->admit(pending_admit_.data(), (int)pending_admit_.size());
            pending_admit_.clear();
        }
    }
}

}  // namespace elserv
