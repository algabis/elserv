// model.cpp - loading and the forward pass.
#include "model.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include "common.h"
#include "diag.h"

namespace elserv {

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void rmsnorm(const float* x, const float* w, float* y, int n, float eps) {
    float ss = dot_f32(x, x, n);
    float r = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; i++) y[i] = w[i] * (x[i] * r);
}

// ------------------------------------------------------------------ loading

Model::Model(const std::string& path, const Options& opt) : opt_(opt), path_(path) {
    const int hw = (int)std::max(1u, std::thread::hardware_concurrency());
    td_ = opt_.threads > 0 ? opt_.threads : hw;
    tp_ = opt_.threads_prefill > 0 ? opt_.threads_prefill : td_;
    pool_.reset(new ThreadPool(std::max(td_, tp_)));
    diag::log("load", "thread pool %d (decode %d, prefill %d)", pool_->size(), td_, tp_);
    gpu_ = opt_.gpu != "off" && gpu_init();
    load(path);
    if (gpu_) gpu_load();
    diag::snapshot("after load");
}

void Model::publish_diag() const {
    const ExpertStats& s = store_->stats;
    const double req = std::max<double>(1, (double)s.requests);
    diag::note("model", "MiniCPM5-MoE");
    diag::note("experts.store", store_->name());
    diag::note("weights", std::string("trunk ") + dtype_name(L_[0].q.t) + ", experts " + dtype_name(expert_t_) +
                              ", head " + dtype_name(head_.t));
    diag::note("kernels", kernel_isa());
    diag::gauge("experts.requests", (double)s.requests);
    diag::gauge("experts.hit_rate", s.hits / req);
    diag::gauge("experts.prefetch_hit_rate", s.prefetch_hits / req);
    diag::gauge("experts.late_rate", s.late / req);
    diag::gauge("experts.miss_rate", s.misses / req);
    diag::gauge("experts.bytes_read", (double)s.bytes_read);
    diag::gauge("experts.io_wait_s", s.wait_s);
    diag::gauge("experts.prefetch_loads", (double)s.prefetch_loads);
    diag::gauge("experts.wasted_prefetch", (double)s.wasted_prefetch);
    diag::gauge("experts.resident_bytes", store_->resident_bytes());
    if (rs_.predicted) diag::gauge("lookahead.recall", (double)rs_.predicted_correct / rs_.predicted);
    diag::gauge("lookahead.layers_throttled", (double)rs_.prefetch_skipped);
    diag::gauge("memory.kv_bytes", kv_bytes_);
    diag::gauge("memory.scratch_bytes", scratch_bytes_);
    diag::gauge("memory.resident_trunk_bytes", resident_trunk_);
    diag::gauge("threads.decode", td_);
    diag::gauge("threads.prefill", tp_);
    diag::gauge("ctx", opt_.ctx);
    if (gpu_) {
        diag::note("gpu", std::string(gpu::api()) + " " + gpu_info_.name);
        diag::gauge("gpu.vram_trunk_bytes", g_trunk_bytes_);
        diag::gauge("gpu.vram_kv_bytes", g_kv_bytes_);
        diag::gauge("gpu.vram_experts_bytes", g_expert_bytes_);
        diag::gauge("gpu.vram_scratch_bytes", g_scratch_bytes_);
        diag::gauge("gpu.vram_used_bytes", gpu::vram_used_by_us());
        if (gcache_) {
            const auto& cs = gcache_->stats();
            diag::gauge("gpu.experts_slots", gcache_->slots());
            diag::gauge("gpu.experts_resident", gcache_->resident());
            diag::gauge("gpu.cache_uploads", (double)cs.completed);
            diag::gauge("gpu.cache_rejected", (double)cs.rejected);
            diag::gauge("gpu.cache_busy", (double)cs.busy);
        }
        const double runs = (double)(rs_.gpu_expert_runs + rs_.cpu_expert_runs);
        if (runs > 0) diag::gauge("gpu.expert_share", rs_.gpu_expert_runs / runs);
    }
}

void Model::set_threads(int decode, int prefill) {
    td_ = std::clamp(decode, 1, pool_->size());
    tp_ = std::clamp(prefill, 1, pool_->size());
}

static Json read_header(File& f, const std::string& path, std::string* raw = nullptr) {
    char head[16];
    f.read_at(head, 16, 0);
    if (memcmp(head, "MC5PACK1", 8)) die("%s is not an .mc5 file (convert it with tools/minicpm5/convert.py)", path.c_str());
    uint64_t hlen;
    memcpy(&hlen, head + 8, 8);
    std::string hj(hlen, 0);
    f.read_at(&hj[0], hlen, 16);
    if (raw) *raw = hj;
    return Json::parse(hj.data(), hj.size());
}

Footprint Model::footprint(const std::string& path) {
    File f;
    if (!f.open(path)) die("cannot open model file %s", path.c_str());
    std::string raw;
    Json H = read_header(f, path, &raw);
    const Json& c = H["config"];
    const Json& ex = H["experts"];
    Footprint fp;
    fp.model = "MiniCPM5-MoE";
    fp.expert_dtype = ex["dtype"].str();
    fp.file_bytes = (double)f.size();
    fp.expert_bytes = (double)ex["stride"].i64();
    const int n_moe = (int)ex["layers"].size(), E = (int)ex["n_experts"].i64();
    fp.experts_total = n_moe * E;
    fp.experts_per_token = n_moe * (int)c["topk"].i64();
    fp.moe_layers = n_moe;
    // Every token reads all tensors except the embedding table (one row) and the routed experts.
    double dense = 0;
    for (auto& kv : H["tensors"].o)
        if (kv.first != "model.embed_tokens.weight") dense += (double)kv.second["nbytes"].i64();
    fp.dense_bytes_per_token = dense;
    fp.kv_bytes_per_token = (double)c["layers"].i64() * c["kv_heads"].i64() * c["head_dim"].i64() * 2 * 2;  // f16 K+V
    fp.max_ctx = (int)std::min<int64_t>(c["max_pos"].i64(), 1 << 20);
    uint64_t h = 1469598103934665603ull;  // FNV-1a over size + header: changes when the file does
    std::string key = std::to_string(f.size()) + raw;
    for (unsigned char ch : key) { h ^= ch; h *= 1099511628211ull; }
    char b[20];
    snprintf(b, sizeof b, "%016llx", (unsigned long long)h);
    fp.id = b;
    return fp;
}

Model::~Model() {
    if (gpu_) {
        gpu::sync();
        gpu::graph_destroy(g_graph_);
        gcache_.reset();
        for (void* p : g_allocs_) gpu::free(p);
        gpu::host_free(p_xn_); gpu::host_free(p_logits_); gpu::host_free(p_rope_); gpu::host_free(p_table_);
        gpu::host_free(p_lxn_); gpu::host_free(p_lids_); gpu::host_free(p_lw_);
        gpu::host_free(m_mo_); gpu::host_free(m_flags_);
    }
    store_.reset();
    if (trace_) fclose(trace_);
    for (void* p : owned_) aligned_free(p);
}

Tensor Model::bind(const Json& dir, const std::string& name, int rows, int cols, bool resident) {
    const Json* e = dir.get(name);
    if (!e) die("tensor '%s' missing from file", name.c_str());
    Tensor t;
    t.t = dtype_from_string((*e)["dtype"].str());
    t.rows = (int)(*e)["shape"][0].i64();
    t.cols = (int)(*e)["shape"][1].i64();
    if (t.rows != rows || t.cols != cols)
        die("tensor '%s' is %dx%d, expected %dx%d", name.c_str(), t.rows, t.cols, rows, cols);
    t.rb = row_bytes(t.t, cols);
    uint64_t off = (uint64_t)(*e)["offset"].i64(), nb = (uint64_t)(*e)["nbytes"].i64();
    if (nb != t.rb * rows) die("tensor '%s' has inconsistent size", name.c_str());
    if (mmap_mode_) t.data = map_ + off;
    else if (resident) {
        void* p = aligned_malloc(64, (nb + 63) / 64 * 64);
        if (!p) die("out of memory loading %s", name.c_str());
        file_.read_at(p, nb, off);
        owned_.push_back(p);
        t.data = (const uint8_t*)p;
        resident_trunk_ += nb;
    } else t.data = (const uint8_t*)(uintptr_t)off;  // offset into file; read on demand
    return t;
}

const float* Model::bind_f32(const Json& dir, const std::string& name, int n) {
    Tensor t = bind(dir, name, 1, n, true);
    if (t.t != DType::F32) die("tensor '%s' must be f32", name.c_str());
    return (const float*)t.data;
}

void Model::load(const std::string& path) {
    if (!file_.open(path)) die("cannot open model file %s", path.c_str());
    Json H = [&] {
        ELSERV_TIMED("load.header", 0);
        return read_header(file_, path);
    }();
    const Json& c = H["config"];
    if (c["arch"].str() != "minicpm5_moe") die("unsupported arch %s", c["arch"].str().c_str());

    Config& g = cfg_;
    g.vocab = (int)c["vocab"].i64(); g.hidden = (int)c["hidden"].i64(); g.layers = (int)c["layers"].i64();
    g.heads = (int)c["heads"].i64(); g.kv_heads = (int)c["kv_heads"].i64(); g.head_dim = (int)c["head_dim"].i64();
    g.inter = (int)c["inter"].i64(); g.moe_inter = (int)c["moe_inter"].i64();
    g.n_experts = (int)c["n_experts"].i64(); g.topk = (int)c["topk"].i64(); g.n_shared = (int)c["n_shared"].i64();
    g.n_group = (int)c["n_group"].i64(); g.topk_group = (int)c["topk_group"].i64();
    g.routed_scale = (float)c["routed_scale"].num(); g.eps = (float)c["eps"].num();
    g.rope_theta = (float)c["rope_theta"].num(); g.norm_topk = c["norm_topk"].boolean();
    g.max_pos = c["max_pos"].i64(); g.bos = (int)c["bos"].i64();
    for (auto& e : c["eos"].a) g.eos.push_back((int)e.i64());
    for (auto& t : c["mlp_types"].a) g.moe.push_back(t.str() == "sparse");
    if ((int)g.moe.size() != g.layers) die("mlp_types length mismatch");
    if (g.heads % g.kv_heads) die("heads must be a multiple of kv_heads");
    if (g.n_experts % g.n_group) die("n_experts must divide into n_group");

    if (const Json* bl = H.get("blobs"))
        for (auto& kv : bl->o) blobs_.push_back({kv.first, {(uint64_t)kv.second["offset"].i64(), (uint64_t)kv.second["nbytes"].i64()}});
    const Json& ex = H["experts"];
    expert_t_ = dtype_from_string(ex["dtype"].str());
    expert_off_ = ex["offset"].i64();
    expert_stride_ = ex["stride"].i64();
    expert_gu_bytes_ = ex["gate_up_bytes"].i64();
    expert_bytes_ = expert_gu_bytes_ + (uint64_t)ex["down_bytes"].i64();
    const int n_moe = (int)ex["layers"].size();

    const int D = g.head_dim, Hd = g.hidden, shI = g.moe_inter * g.n_shared;
    // Prefill steps: up to Tmax_ tokens when the CPU takes part (small enough to stay in its
    // caches); up to Tbig_ when a GPU streams every expert it lacks (gpu_cache.h).
    Tmax_ = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : 64;
    Tbig_ = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : stream_chunk(g.n_experts, g.topk);
    if (gpu_ && opt_.kv_f32) {
        diag::log("load", "--kv-f32 ignored: the GPU keeps an f16 KV cache");
        opt_.kv_f32 = false;
    }
    if (opt_.ctx > g.max_pos) opt_.ctx = (int)g.max_pos;
    const double kv = (double)g.layers * g.kv_heads * opt_.ctx * D * 2 * (opt_.kv_f32 ? 4 : 2);
    kv_bytes_ = kv;

    // Decide the mode. auto: map the file if it fits in the budget (or no budget given).
    const double file_bytes = (double)file_.size();
    std::string mode = opt_.mode;
    if (mode == "auto") mode = (opt_.mem_budget <= 0 || file_bytes + kv < opt_.mem_budget * 0.9) ? "mmap" : "stream";
    mmap_mode_ = mode == "mmap";
    diag::log("load", "mode %s (asked %s): file %s, KV %s (ctx %d), budget %s", mode.c_str(), opt_.mode.c_str(),
              human_bytes(file_bytes).c_str(), human_bytes(kv).c_str(), opt_.ctx,
              opt_.mem_budget > 0 ? human_bytes(opt_.mem_budget).c_str() : "none");
    if (mmap_mode_) {
        ELSERV_TIMED("load.map", 0);
        map_ = mapping_.map(path);
    }

    const Json& dir = H["tensors"];
    const double t_bind = now_s();
    embed_ = bind(dir, "model.embed_tokens.weight", g.vocab, Hd, mmap_mode_);  // stream: rows read on demand
    L_.resize(g.layers);
    int mi = 0;
    for (int l = 0; l < g.layers; l++) {
        Layer& y = L_[l];
        std::string p = "model.layers." + std::to_string(l) + ".";
        y.in_norm = bind_f32(dir, p + "input_layernorm.weight", Hd);
        y.post_norm = bind_f32(dir, p + "post_attention_layernorm.weight", Hd);
        y.q = bind(dir, p + "self_attn.q_proj.weight", 2 * g.heads * D, Hd, true);
        y.k = bind(dir, p + "self_attn.k_proj.weight", g.kv_heads * D, Hd, true);
        y.v = bind(dir, p + "self_attn.v_proj.weight", g.kv_heads * D, Hd, true);
        y.o = bind(dir, p + "self_attn.o_proj.weight", Hd, g.heads * D, true);
        if (!g.moe[l]) {
            y.gate = bind(dir, p + "mlp.gate_proj.weight", g.inter, Hd, true);
            y.up = bind(dir, p + "mlp.up_proj.weight", g.inter, Hd, true);
            y.down = bind(dir, p + "mlp.down_proj.weight", Hd, g.inter, true);
        } else {
            if ((int)ex["layers"][mi].i64() != l) die("expert layer table mismatch");
            y.moe_idx = mi++;
            Tensor r = bind(dir, p + "mlp.gate.weight", g.n_experts, Hd, true);
            if (r.t != DType::F32) die("router must be f32");
            y.router = (const float*)r.data;
            y.router_bias = bind_f32(dir, p + "mlp.gate.e_score_correction_bias", g.n_experts);
            y.sh_gate = bind(dir, p + "mlp.shared_experts.gate_proj.weight", shI, Hd, true);
            y.sh_up = bind(dir, p + "mlp.shared_experts.up_proj.weight", shI, Hd, true);
            y.sh_down = bind(dir, p + "mlp.shared_experts.down_proj.weight", Hd, shI, true);
        }
    }
    if (mi != n_moe) die("expert layer count mismatch");
    final_norm_ = bind_f32(dir, "model.norm.weight", Hd);
    head_ = dir.has("lm_head.weight") ? bind(dir, "lm_head.weight", g.vocab, Hd, true) : embed_;
    if (!dir.has("lm_head.weight") && !mmap_mode_) die("tied embeddings need --mode mmap");
    if (gpu_) {  // the GPU kernels read f32, q8_0 and q4_0 weights
        auto ok = [](DType t) { return t == DType::F32 || t == DType::Q8_0 || t == DType::Q4_0; };
        bool all = ok(expert_t_) && ok(head_.t);
        for (auto& y : L_) all = all && ok(y.q.t) && ok(y.k.t) && ok(y.v.t) && ok(y.o.t) &&
                                 (y.moe_idx < 0 ? ok(y.gate.t) && ok(y.up.t) && ok(y.down.t)
                                                : ok(y.sh_gate.t) && ok(y.sh_up.t) && ok(y.sh_down.t));
        if (!all) {
            diag::log("gpu", "weights in a format the GPU kernels do not read (e.g. bf16): running on the CPU");
            diag::note("gpu", "unused (weight format)");
            gpu_ = false;
        }
    }
    diag::counter("load.bind").calls[diag::phase()]++;
    diag::counter("load.bind").seconds[diag::phase()] += now_s() - t_bind;
    diag::counter("load.bind").bytes[diag::phase()] += resident_trunk_;
    diag::log("load", "tensors bound in %.3f s (%s read into RAM)", now_s() - t_bind, human_bytes(resident_trunk_).c_str());
    const double t_alloc = now_s();

    // KV cache and scratch.
    const size_t kvn = (size_t)g.layers * g.kv_heads * opt_.ctx * D;
    if (gpu_) kv_bytes_ = 0;  // the KV cache lives in VRAM
    else if (opt_.kv_f32) { kc32_.assign(kvn, 0); vc32_.assign(kvn, 0); }
    else { kc16_.assign(kvn, 0); vc16_.assign(kvn, 0); }
    const int T = Tmax_, nh = g.heads, K = g.topk;
    h_.assign((size_t)T * Hd, 0); xn_.assign((size_t)T * Hd, 0); xq_.resize((size_t)T * Hd / QK);
    qg_.assign((size_t)T * 2 * nh * D, 0); kb_.assign((size_t)T * g.kv_heads * D, 0);
    vb_.assign((size_t)T * g.kv_heads * D, 0); att_.assign((size_t)T * nh * D, 0);
    aq_.resize((size_t)T * nh * D / QK); tmp_.assign((size_t)T * Hd, 0); mlp_out_.assign((size_t)T * Hd, 0);
    const int maxI = std::max(g.inter, shI);
    gbuf_.assign((size_t)T * maxI, 0); gq_.resize((size_t)T * maxI / QK + 1);
    ridx_.assign((size_t)T * K, 0); rw_.assign((size_t)T * K, 0); rlog_.assign((size_t)T * g.n_experts, 0);
    eh_.assign((size_t)T * K * g.moe_inter, 0); ehq_.resize((size_t)T * K * g.moe_inter / QK + 1);
    ey_.assign((size_t)T * K * Hd, 0);
    scores_.assign((size_t)pool_->size() * opt_.ctx, 0);
    inv_freq_.resize(D / 2);
    for (int i = 0; i < D / 2; i++) inv_freq_[i] = (float)(1.0 / std::pow((double)g.rope_theta, (2.0 * i) / D));
    rope_cos_.resize((size_t)T * D / 2);
    rope_sin_.resize((size_t)T * D / 2);
    predicted_.assign(g.layers, {});
    if (!opt_.trace_path.empty() && !(trace_ = fopen(opt_.trace_path.c_str(), "ab")))
        die("cannot open trace file %s", opt_.trace_path.c_str());
    recall_ema_.assign(g.layers, 1.0f);
    scratch_bytes_ = 4.0 * (h_.size() + xn_.size() + qg_.size() + att_.size() + tmp_.size() + mlp_out_.size() +
                            gbuf_.size() + eh_.size() + ey_.size() + scores_.size()) +
                     40.0 * (xq_.size() + aq_.size() + gq_.size() + ehq_.size());

    diag::log("load", "KV cache and scratch allocated in %.3f s (KV %s, scratch %s)", now_s() - t_alloc,
              human_bytes(kv_bytes_).c_str(), human_bytes(scratch_bytes_).c_str());
    const int nkeys = n_moe * g.n_experts;
    if (mmap_mode_) {
        auto* ms = new MmapStore(map_, expert_off_, expert_stride_, expert_bytes_, nkeys, opt_.prefetch_depth > 0);
        store_.reset(ms);
        if (opt_.prefetch_depth > 0) ms->warm_all();
    } else {
        const double slack = std::min(64e6, 0.03 * opt_.mem_budget);  // allocator + stack + tokenizer
        double avail = opt_.mem_budget - resident_trunk_ - kv_bytes_ - scratch_bytes_ - slack;
        int nslots = (int)std::floor(avail / (double)expert_stride_);
        if (opt_.mem_budget <= 0) nslots = nkeys;
        nslots = std::min(nslots, nkeys);
        if (nslots < 2)
            die("memory budget %s is too small: trunk %s + KV %s + scratch %s leaves no room for experts "
                "(each %s). Raise --mem, lower --ctx, or convert with --trunk q4_0.",
                human_bytes(opt_.mem_budget).c_str(), human_bytes(resident_trunk_).c_str(),
                human_bytes(kv_bytes_).c_str(), human_bytes(scratch_bytes_).c_str(),
                human_bytes(expert_stride_).c_str());
        store_.reset(new CacheStore(path, expert_off_, expert_stride_, expert_bytes_, nkeys, nslots,
                                    opt_.io_threads, opt_.direct_io));
    }
}

std::string Model::blob(const std::string& name) const {
    for (auto& b : blobs_)
        if (b.first == name) {
            std::string s(b.second.second, 0);
            file_.read_at(&s[0], s.size(), b.second.first);
            return s;
        }
    return "";
}

std::string Model::describe() const {
    char b[512];
    const Config& g = cfg_;
    snprintf(b, sizeof b,
             "MiniCPM5-MoE: %d layers, hidden %d, %d/%d heads x %d, %d experts top-%d + %d shared, vocab %d\n"
             "weights: trunk %s, experts %s, lm_head %s | kernels: %s | threads: %d | experts: %s",
             g.layers, g.hidden, g.heads, g.kv_heads, g.head_dim, g.n_experts, g.topk, g.n_shared, g.vocab,
             dtype_name(L_[0].q.t), dtype_name(expert_t_), dtype_name(head_.t), kernel_isa(), td_,
             store_->name());
    std::string r = b;
    if (!mmap_mode_) r += " (" + std::to_string(store_->capacity()) + " slots)";
    if (gpu_) {
        char gb[256];
        snprintf(gb, sizeof gb, "\ngpu: %s %s | trunk + KV cache + %d of %d routed experts in VRAM (%s)", gpu::api(),
                 gpu_info_.name.c_str(), gcache_ ? gcache_->slots() : 0, (int)(moe_layers() * cfg_.n_experts),
                 human_bytes(gpu::vram_used_by_us()).c_str());
        r += gb;
    }
    return r;
}

void Model::print_memory() const {
    fprintf(stderr, "memory: trunk %s resident, expert cache %s, KV %s (ctx %d), scratch %s\n",
            mmap_mode_ ? "mmap" : human_bytes(resident_trunk_).c_str(),
            mmap_mode_ ? "page cache" : human_bytes(store_->resident_bytes()).c_str(),
            human_bytes(kv_bytes_).c_str(), opt_.ctx, human_bytes(scratch_bytes_).c_str());
}

void Model::embed(int tok, float* out) {
    if (tok < 0 || tok >= cfg_.vocab) die("token id %d out of range", tok);
    if (mmap_mode_) {
        dequant_row(embed_.t, embed_.row(tok), out, cfg_.hidden);
    } else {
        std::vector<uint8_t> buf(embed_.rb);
        file_.read_at(buf.data(), embed_.rb, (uint64_t)(uintptr_t)embed_.data + (uint64_t)tok * embed_.rb);
        dequant_row(embed_.t, buf.data(), out, cfg_.hidden);
    }
}

// ------------------------------------------------------------------ matmul

void Model::matmul(const Tensor& W, int T, const float* X, const BlockQ8a* XQ, float* Y, int ldy) {
    const int rows = W.rows, cols = W.cols;
    const int nt = pool_->active();
    int chunk = std::max(4, rows / (nt * 8));
    chunk = (chunk + 3) & ~3;
    const int ntask = (rows + chunk - 1) / chunk;
    const int nbx = cols / QK;
    pool_->run(ntask, [&](int task, int) {
        const int r0 = task * chunk, r1 = std::min(rows, r0 + chunk);
        for (int r = r0; r < r1; r++) {
            const uint8_t* wr = W.row(r);
            if (r + kPrefetchRows < rows) prefetch_row(W.row(r + kPrefetchRows), W.rb);
            for (int t = 0; t < T; t++)
                Y[(size_t)t * ldy + r] = vec_dot(W.t, wr, X + (size_t)t * cols, XQ + (size_t)t * nbx, cols);
        }
    });
}

static void quantize_rows(ThreadPool& pool, const float* X, BlockQ8a* XQ, int T, int cols) {
    pool.run(T, [&](int t, int) { quantize_q8a(X + (size_t)t * cols, XQ + (size_t)t * (cols / QK), cols); });
}

// gate/up -> silu(g)*u, then down. Used for the dense layer and the shared expert.
void Model::dense_mlp(const Tensor& G, const Tensor& U, const Tensor& Dn, int T, float* out, bool accumulate) {
    const int I = G.rows, Hd = cfg_.hidden;
    const int nt = pool_->active();
    int chunk = std::max(4, I / (nt * 8));
    const int ntask = (I + chunk - 1) / chunk;
    pool_->run(ntask, [&](int task, int) {
        const int r0 = task * chunk, r1 = std::min(I, r0 + chunk);
        for (int r = r0; r < r1; r++) {
            if (r + kPrefetchRows < I) {
                prefetch_row(G.row(r + kPrefetchRows), G.rb);
                prefetch_row(U.row(r + kPrefetchRows), U.rb);
            }
            for (int t = 0; t < T; t++) {
                const float* xf = xn_.data() + (size_t)t * Hd;
                const BlockQ8a* xq = xq_.data() + (size_t)t * (Hd / QK);
                float g = vec_dot(G.t, G.row(r), xf, xq, Hd);
                float u = vec_dot(U.t, U.row(r), xf, xq, Hd);
                gbuf_[(size_t)t * I + r] = silu(g) * u;
            }
        }
    });
    if (dtype_quantized(Dn.t)) quantize_rows(*pool_, gbuf_.data(), gq_.data(), T, I);
    float* dst = accumulate ? tmp_.data() : out;
    matmul(Dn, T, gbuf_.data(), gq_.data(), dst, Hd);
    if (accumulate)
        for (size_t i = 0; i < (size_t)T * Hd; i++) out[i] += tmp_[i];
}

// ------------------------------------------------------------------ attention

void Model::attention(int l, int T, int pos) {
    const Config& g = cfg_;
    const Layer& y = L_[l];
    const int Hd = g.hidden, D = g.head_dim, nh = g.heads, kvh = g.kv_heads, half = D / 2;
    const int qgw = 2 * nh * D, kvw = kvh * D;

    {
        ELSERV_TIMED("op.attn.norm", 0);
        pool_->run(T, [&](int t, int) {
            rmsnorm(h_.data() + (size_t)t * Hd, y.in_norm, xn_.data() + (size_t)t * Hd, Hd, g.eps);
            if (dtype_quantized(y.q.t)) quantize_q8a(xn_.data() + (size_t)t * Hd, xq_.data() + (size_t)t * (Hd / QK), Hd);
        });
    }
    {
        ELSERV_TIMED("op.attn.qkv", y.q.bytes() + y.k.bytes() + y.v.bytes());
        matmul(y.q, T, xn_.data(), xq_.data(), qg_.data(), qgw);
        matmul(y.k, T, xn_.data(), xq_.data(), kb_.data(), kvw);
        matmul(y.v, T, xn_.data(), xq_.data(), vb_.data(), kvw);
    }
    {
    ELSERV_TIMED("op.attn.rope_kv", 0);

    // RoPE (rotate_half convention) on q and k, then append k, v to the cache.
    for (int t = 0; t < T; t++) {
        const float p = (float)(pos + t);
        float* cs = rope_cos_.data() + (size_t)t * half;
        float* sn = rope_sin_.data() + (size_t)t * half;
        for (int i = 0; i < half; i++) {
            const float a = p * inv_freq_[i];  // same float product as the reference
            cs[i] = (float)std::cos((double)a);
            sn[i] = (float)std::sin((double)a);
        }
        auto rot = [&](float* v) {
            for (int i = 0; i < half; i++) {
                const float x1 = v[i], x2 = v[i + half];
                v[i] = x1 * cs[i] - x2 * sn[i];
                v[i + half] = x2 * cs[i] + x1 * sn[i];
            }
        };
        for (int h = 0; h < nh; h++) rot(qg_.data() + (size_t)t * qgw + (size_t)h * 2 * D);
        for (int h = 0; h < kvh; h++) {
            float* kv = kb_.data() + (size_t)t * kvw + (size_t)h * D;
            rot(kv);
            const size_t off = (((size_t)l * kvh + h) * opt_.ctx + (pos + t)) * D;
            const float* vv = vb_.data() + (size_t)t * kvw + (size_t)h * D;
            if (opt_.kv_f32) {
                memcpy(&kc32_[off], kv, D * 4);
                memcpy(&vc32_[off], vv, D * 4);
            } else {
                f32_to_f16_row(kv, &kc16_[off], D);
                f32_to_f16_row(vv, &vc16_[off], D);
            }
        }
    }

    }
    const float scale = 1.0f / std::sqrt((float)D);
    const int grp = nh / kvh;
    // Bytes: each token's heads read the K and V of every earlier position once per KV head
    // group (the other heads of a group hit the cache).
    {
    ELSERV_TIMED("op.attn.core", (double)T * kvh * (pos + (T + 1) / 2.0) * D * 2 * (opt_.kv_f32 ? 4 : 2));
    pool_->run(T * nh, [&](int task, int tid) {
        const int t = task / nh, h = task % nh, kh = h / grp;
        const int n = pos + t + 1;
        const float* q = qg_.data() + (size_t)t * qgw + (size_t)h * 2 * D;
        const float* gate = q + D;
        float* sc = scores_.data() + (size_t)tid * opt_.ctx;
        const size_t base = ((size_t)l * kvh + kh) * opt_.ctx * D;
        float mx = -INFINITY;
        for (int j = 0; j < n; j++) {
            float s = (opt_.kv_f32 ? dot_f32(&kc32_[base + (size_t)j * D], q, D)
                                   : dot_f16_f32(&kc16_[base + (size_t)j * D], q, D)) * scale;
            sc[j] = s;
            mx = std::max(mx, s);
        }
        float sum = 0;
        for (int j = 0; j < n; j++) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
        float* out = att_.data() + (size_t)t * nh * D + (size_t)h * D;
        memset(out, 0, D * 4);
        const float inv = 1.0f / sum;
        for (int j = 0; j < n; j++) {
            if (opt_.kv_f32) axpy_f32(out, &vc32_[base + (size_t)j * D], sc[j] * inv, D);
            else axpy_f16(out, &vc16_[base + (size_t)j * D], sc[j] * inv, D);
        }
        for (int i = 0; i < D; i++) out[i] *= sigmoidf(gate[i]);
        if (dtype_quantized(y.o.t)) {
            // quantize this head's slice in place (blocks never straddle heads: D % 32 == 0)
            quantize_q8a(out, aq_.data() + ((size_t)t * nh * D + (size_t)h * D) / QK, D);
        }
    });
    }
    {
        ELSERV_TIMED("op.attn.out", y.o.bytes());
        matmul(y.o, T, att_.data(), aq_.data(), tmp_.data(), Hd);
        for (size_t i = 0; i < (size_t)T * Hd; i++) h_[i] += tmp_[i];
    }
}

// ------------------------------------------------------------------ routing

// Selection uses s + bias, weights use the unbiased s. Ties break toward the lower index.
void Model::route(int l, const float* logit, int* idx, float* w) {
    const Config& g = cfg_;
    const Layer& y = L_[l];
    const int E = g.n_experts, K = g.topk;
    float s[1024], choice[1024];
    for (int e = 0; e < E; e++) {
        s[e] = sigmoidf(logit[e]);
        choice[e] = s[e] + y.router_bias[e];
    }
    if (g.n_group > 1) {
        const int per = E / g.n_group;
        std::vector<std::pair<float, int>> gs(g.n_group);
        for (int gi = 0; gi < g.n_group; gi++) {
            float a = -INFINITY, b = -INFINITY;
            for (int e = gi * per; e < (gi + 1) * per; e++) {
                if (choice[e] > a) { b = a; a = choice[e]; } else if (choice[e] > b) b = choice[e];
            }
            gs[gi] = {a + b, gi};
        }
        std::sort(gs.begin(), gs.end(), [](auto& x, auto& z) { return x.first > z.first || (x.first == z.first && x.second < z.second); });
        for (int r = g.topk_group; r < g.n_group; r++)
            for (int e = gs[r].second * per; e < (gs[r].second + 1) * per; e++) choice[e] = -INFINITY;
    }
    static const bool rnd = getenv("ELSERV_BENCH_RANDOM_ROUTING") != nullptr;  // worst-case I/O benchmark only
    if (rnd) {
        static uint64_t st = 0x9E3779B97F4A7C15ULL;
        for (int e = 0; e < E; e++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            choice[e] = (float)(st >> 40);
        }
    }
    int order[1024];
    std::iota(order, order + E, 0);
    std::partial_sort(order, order + K, order + E, [&](int a, int b) {
        return choice[a] > choice[b] || (choice[a] == choice[b] && a < b);
    });
    std::sort(order, order + K);  // ascending expert id: fixed combine order
    float sum = 0;
    for (int k = 0; k < K; k++) { idx[k] = order[k]; w[k] = s[order[k]]; sum += w[k]; }
    for (int k = 0; k < K; k++) {
        if (g.norm_topk) w[k] /= (sum + 1e-20f);
        w[k] *= g.routed_scale;
    }
}

// Router lookahead: the residual stream changes slowly from layer to layer, so applying
// layer l+d's router to the current hidden state predicts most of its experts. Loads are
// issued now and overlap this layer's compute. A wrong guess costs bandwidth, never accuracy.
void Model::predict_and_prefetch(int l) {
    ELSERV_TIMED("op.moe.lookahead", 0);
    const Config& g = cfg_;
    const int E = g.n_experts, Hd = g.hidden;
    const int want = std::min(E, g.topk + opt_.prefetch_extra);
    std::vector<float> xn(Hd), logit(E);
    std::vector<int> keys;
    for (int d = 1; d <= opt_.prefetch_depth; d++) {
        const int tl = l + d;
        if (tl >= g.layers || !g.moe[tl]) continue;
        const Layer& y = L_[tl];
        // Adaptive: a layer whose predictions have been poor only gets a probe every
        // 8th step (to notice when it improves); wrong guesses would just steal disk
        // bandwidth from demand reads.
        const bool probe = (decode_steps_ % 8) == 0;
        const bool trusted = recall_ema_[tl] >= 0.35f;
        if (!trusted && !probe) { rs_.prefetch_skipped++; continue; }
        rmsnorm(h_.data(), y.post_norm, xn.data(), Hd, g.eps);
        for (int e = 0; e < E; e++) logit[e] = sigmoidf(dot_f32(y.router + (size_t)e * Hd, xn.data(), Hd)) + y.router_bias[e];
        std::vector<int> ord(E);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + want, ord.end(), [&](int a, int b) { return logit[a] > logit[b]; });
        ord.resize(want);
        if (d == 1) predicted_[tl] = ord;
        if (trusted) for (int e : ord) keys.push_back(y.moe_idx * E + e);
    }
    if (!keys.empty()) store_->prefetch(keys.data(), (int)keys.size());
}

// ------------------------------------------------------------------ MoE

void Model::moe(int l, int T) {
    const Layer& y = L_[l];
    router_logits(l, T);
    moe_routed(l, T);
    // shared expert on the same normalised input, added after the routed sum
    ELSERV_TIMED("op.moe.shared", y.sh_gate.bytes() + y.sh_up.bytes() + y.sh_down.bytes());
    dense_mlp(y.sh_gate, y.sh_up, y.sh_down, T, mlp_out_.data(), true);
}

// 1. router logits in fp32 (exactly as the reference: no autocast)
void Model::router_logits(int l, int T) {
    const Config& g = cfg_;
    const Layer& y = L_[l];
    const int Hd = g.hidden, E = g.n_experts;
    ELSERV_TIMED("op.moe.router", (double)E * Hd * 4);
    const int ech = 32, etasks = (E + ech - 1) / ech;
    pool_->run(T * etasks, [&](int task, int) {
        const int t = task / etasks, e0 = (task % etasks) * ech, e1 = std::min(E, e0 + ech);
        for (int e = e0; e < e1; e++)
            rlog_[(size_t)t * E + e] = dot_f32(y.router + (size_t)e * Hd, xn_.data() + (size_t)t * Hd, Hd);
    });
}

void Model::moe_routed(int l, int T, bool routed) {
    const Config& g = cfg_;
    const Layer& y = L_[l];
    const int Hd = g.hidden, E = g.n_experts, K = g.topk, MI = g.moe_inter;
    const bool q = dtype_quantized(expert_t_);
    {
        ELSERV_TIMED("op.moe.route", 0);
        if (!routed)
            for (int t = 0; t < T; t++) route(l, &rlog_[(size_t)t * E], &ridx_[(size_t)t * K], &rw_[(size_t)t * K]);
    }
    if (trace_ && T == 1) {  // record: uint16 moe layer, then K uint16 experts
        uint16_t rec[1 + 64];
        rec[0] = (uint16_t)y.moe_idx;
        for (int k = 0; k < K && k < 64; k++) rec[1 + k] = (uint16_t)ridx_[k];
        fwrite(rec, 2, 1 + std::min(K, 64), trace_);
    }

    if (T == 1 && !predicted_[l].empty()) {
        int hit = 0;
        for (int k = 0; k < K; k++)
            if (std::find(predicted_[l].begin(), predicted_[l].end(), ridx_[k]) != predicted_[l].end()) hit++;
        rs_.predicted_correct += hit;
        rs_.predicted += K;
        recall_ema_[l] = 0.8f * recall_ema_[l] + 0.2f * (float)hit / K;
        predicted_[l].clear();
    }

    // 2. assignments grouped by expert (ascending id), each gets a row in eh_/ey_
    std::vector<int> count(E, 0);
    for (int i = 0; i < T * K; i++) count[ridx_[i]]++;
    std::vector<int> first(E + 1, 0);
    for (int e = 0; e < E; e++) first[e + 1] = first[e] + count[e];
    std::vector<int> a_tok(T * K), a_of(T * K);  // a_of[t*K+k] -> assignment row
    {
        std::vector<int> fill(first.begin(), first.end() - 1);
        for (int t = 0; t < T; t++)
            for (int k = 0; k < K; k++) {
                int e = ridx_[(size_t)t * K + k], a = fill[e]++;
                a_tok[a] = t;
                a_of[(size_t)t * K + k] = a;
            }
    }
    // Experts resident in VRAM run there (queued now, overlapping the CPU work below);
    // the rest run here. The GPU adds its part to the hidden state itself.
    std::vector<char> on_gpu(E, 0);
    if (gpu_) {  // the GPU runs the experts the table it was given has (this step's snapshot)
        const int base = y.moe_idx * E;
        int served = 0;
        for (int e = 0; e < E; e++)
            if (count[e] && p_table_[base + e]) { on_gpu[e] = 1; served += count[e]; }
        if (gcache_) {
            std::vector<int> keys(T * K);
            for (int i = 0; i < T * K; i++) keys[i] = base + ridx_[i];
            gcache_->use(keys.data(), T * K, served);
        }
    }
    std::vector<int> U;
    for (int e = 0; e < E; e++)
        if (count[e] && !on_gpu[e]) U.push_back(e);
    for (int e = 0; e < E; e++) (on_gpu[e] ? rs_.gpu_expert_runs : rs_.cpu_expert_runs) += count[e];
    if (gcache_ && opt_.gpu_adaptive && !U.empty()) {  // offered to the cache once this step is done
        std::vector<int> miss(U.size());
        for (size_t i = 0; i < U.size(); i++) miss[i] = y.moe_idx * E + U[i];
        std::stable_sort(miss.begin(), miss.end(), [&](int a, int b) { return count[a - y.moe_idx * E] > count[b - y.moe_idx * E]; });
        pending_admit_.insert(pending_admit_.end(), miss.begin(), miss.end());
    }

    // 3. process experts in groups that fit the store; prefetch the next group while
    //    this one computes
    const int cap = std::max(1, store_->capacity());
    const int G = (int)U.size() <= cap ? (int)U.size() : std::max(1, cap / 2);
    const size_t rbh = row_bytes(expert_t_, Hd), rbi = row_bytes(expert_t_, MI);
    auto keys_of = [&](int g0) {
        std::vector<int> k;
        for (int i = g0; i < std::min((int)U.size(), g0 + G); i++) k.push_back(y.moe_idx * E + U[i]);
        return k;
    };
    std::vector<int> cur = keys_of(0);
    std::vector<const uint8_t*> blk(E, nullptr);
    if (!U.empty()) {
        ELSERV_TIMED("op.moe.fetch", 0);  // stream mode: waiting for expert reads lands here
        store_->request(cur.data(), (int)cur.size());
    }
    for (int g0 = 0; g0 < (int)U.size(); g0 += G) {
        const int g1 = std::min((int)U.size(), g0 + G);
        {
            ELSERV_TIMED("op.moe.fetch", 0);
            for (int i = g0; i < g1; i++) blk[U[i]] = store_->acquire(y.moe_idx * E + U[i]);
            if (g1 < (int)U.size()) {
                std::vector<int> nxt = keys_of(g1);
                store_->request(nxt.data(), (int)nxt.size());
            }
        }
        // phase 1: h = silu(gate x) * (up x), tasks over (expert, row chunk). Enough tasks
        // to keep every thread busy when only a few experts run here (the rest on a GPU).
        const int ne = g1 - g0, nt = pool_->active();
        const int per_e = std::clamp((4 * nt + ne - 1) / ne, 4, std::max(4, MI / 16));
        const int rch = (MI + per_e - 1) / per_e;
        {
        ELSERV_TIMED("op.moe.gate_up", (double)(g1 - g0) * expert_gu_bytes_);
        pool_->run((g1 - g0) * per_e, [&](int task, int) {
            const int e = U[g0 + task / per_e];
            const int r0 = (task % per_e) * rch, r1 = std::min(MI, r0 + rch);
            const uint8_t* b = blk[e];
            for (int r = r0; r < r1; r++) {
                const uint8_t* gr = b + (size_t)r * rbh;
                const uint8_t* ur = b + (size_t)(MI + r) * rbh;
                if (r + kPrefetchRows < r1) {
                    prefetch_row(gr + kPrefetchRows * rbh, rbh);
                    prefetch_row(ur + kPrefetchRows * rbh, rbh);
                }
                for (int a = first[e]; a < first[e + 1]; a++) {
                    const int t = a_tok[a];
                    const float* xf = xn_.data() + (size_t)t * Hd;
                    const BlockQ8a* xq = xq_.data() + (size_t)t * (Hd / QK);
                    float gv = vec_dot(expert_t_, gr, xf, xq, Hd);
                    float uv = vec_dot(expert_t_, ur, xf, xq, Hd);
                    eh_[(size_t)a * MI + r] = silu(gv) * uv;
                }
            }
        });
        }
        const int a0 = first[U[g0]], a1 = first[U[g1 - 1] + 1];
        if (q) {
            ELSERV_TIMED("op.moe.act_quant", 0);
            auto qa = [&](int i, int) { quantize_q8a(&eh_[(size_t)(a0 + i) * MI], &ehq_[(size_t)(a0 + i) * (MI / QK)], MI); };
            if (a1 - a0 <= 32) for (int i = 0; i < a1 - a0; i++) qa(i, 0);  // microseconds: not worth a pool job
            else pool_->run(a1 - a0, qa);
        }
        // phase 2: y = down h, tasks over (expert, row chunk of hidden)
        const int per_d = std::clamp((4 * nt + ne - 1) / ne, 8, Hd / 16);
        const int dch = (Hd + per_d - 1) / per_d;
        {
        ELSERV_TIMED("op.moe.down", (double)(g1 - g0) * (expert_bytes_ - expert_gu_bytes_));
        pool_->run((g1 - g0) * per_d, [&](int task, int) {
            const int e = U[g0 + task / per_d];
            const int r0 = (task % per_d) * dch, r1 = std::min(Hd, r0 + dch);
            const uint8_t* b = blk[e] + expert_gu_bytes_;
            for (int r = r0; r < r1; r++) {
                const uint8_t* dr = b + (size_t)r * rbi;
                if (r + 4 * kPrefetchRows < r1) prefetch_row(dr + 4 * kPrefetchRows * rbi, rbi);  // short rows
                for (int a = first[e]; a < first[e + 1]; a++)
                    ey_[(size_t)a * Hd + r] =
                        vec_dot(expert_t_, dr, &eh_[(size_t)a * MI], &ehq_[(size_t)a * (MI / QK)], MI);
            }
        });
        }
        for (int i = g0; i < g1; i++) store_->release(y.moe_idx * E + U[i]);
    }

    // 4. combine in ascending expert order (matches the reference's accumulation order)
    {
    ELSERV_TIMED("op.moe.combine", 0);
    pool_->run(T, [&](int t, int) {
        float* o = mlp_out_.data() + (size_t)t * Hd;
        memset(o, 0, Hd * 4);
        for (int k = 0; k < K; k++) {
            if (on_gpu[ridx_[(size_t)t * K + k]]) continue;
            const float w = rw_[(size_t)t * K + k];
            const float* yv = &ey_[(size_t)a_of[(size_t)t * K + k] * Hd];
            for (int i = 0; i < Hd; i++) o[i] += yv[i] * w;
        }
    });
    }
}

// ------------------------------------------------------------------ forward

void Model::forward(const int* tokens, int n, int pos, float* logits, bool all_logits) {
    const Config& g = cfg_;
    const int Hd = g.hidden;
    if (pos + n > opt_.ctx) die("context full: %d + %d > %d (raise --ctx)", pos, n, opt_.ctx);
    if (gpu_) return forward_gpu(tokens, n, pos, logits, all_logits);
    const bool lookahead = opt_.prefetch_depth > 0;
    for (int c0 = 0; c0 < n; c0 += Tmax_) {
        const int T = std::min(Tmax_, n - c0);
        pool_->set_active(T > 1 ? tp_ : td_);
        diag::set_phase(T > 1 ? diag::PREFILL : diag::DECODE);
        diag::add_tokens(diag::phase(), (uint64_t)T);
        if (T > 1) diag::log("model", "prefill chunk %d..%d of %d at position %d (%d threads)", c0, c0 + T, n, pos + c0,
                             pool_->active());
        ELSERV_TIMED("model.forward", 0);
        {
            ELSERV_TIMED("op.embed", (double)T * embed_.rb);
            for (int t = 0; t < T; t++) embed(tokens[c0 + t], h_.data() + (size_t)t * Hd);
        }
        for (int l = 0; l < g.layers; l++) {
            if (lookahead && T == 1 && store_->prefetch_useful()) predict_and_prefetch(l);
            if (T == 1 && l == 0) decode_steps_++;
            double t0 = now_s();
            attention(l, T, pos + c0);
            double t1 = now_s();
            rs_.t_attn += t1 - t0;
            const Layer& y = L_[l];
            {
                ELSERV_TIMED("op.ffn.norm", 0);
                pool_->run(T, [&](int t, int) {
                    rmsnorm(h_.data() + (size_t)t * Hd, y.post_norm, xn_.data() + (size_t)t * Hd, Hd, g.eps);
                    quantize_q8a(xn_.data() + (size_t)t * Hd, xq_.data() + (size_t)t * (Hd / QK), Hd);
                });
            }
            if (g.moe[l]) {
                moe(l, T);
                rs_.t_moe += now_s() - t1;
            } else {
                ELSERV_TIMED("op.dense", y.gate.bytes() + y.up.bytes() + y.down.bytes());
                dense_mlp(y.gate, y.up, y.down, T, mlp_out_.data(), false);
                rs_.t_dense += now_s() - t1;
            }
            {
                ELSERV_TIMED("op.residual", 0);
                for (size_t i = 0; i < (size_t)T * Hd; i++) h_[i] += mlp_out_[i];
            }
            static const bool dbg = getenv("ELSERV_DEBUG") != nullptr;
            if (dbg && c0 == 0)
                fprintf(stderr, "dbg L%d t0 attn_out[0..3] %.6f %.6f %.6f | h[0..3] %.6f %.6f %.6f\n", l, tmp_[0], tmp_[1], tmp_[2], h_[0], h_[1], h_[2]);
        }
        // logits
        double t2 = now_s();
        const int tfirst = all_logits ? 0 : T - 1;
        if (all_logits || c0 + T == n) {
            ELSERV_TIMED("op.head", head_.bytes());
            const int nt = T - tfirst;
            for (int t = tfirst; t < T; t++) {
                rmsnorm(h_.data() + (size_t)t * Hd, final_norm_, xn_.data() + (size_t)(t - tfirst) * Hd, Hd, g.eps);
                quantize_q8a(xn_.data() + (size_t)(t - tfirst) * Hd, xq_.data() + (size_t)(t - tfirst) * (Hd / QK), Hd);
            }
            float* dst = all_logits ? logits + (size_t)c0 * g.vocab : logits;
            matmul(head_, nt, xn_.data(), xq_.data(), dst, g.vocab);
        }
        rs_.t_head += now_s() - t2;
    }
}

}  // namespace elserv
