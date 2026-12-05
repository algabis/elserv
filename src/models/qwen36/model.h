// model.h - Qwen3.6-MoE (Qwen3_5Moe text model) forward pass.
//
//   h = embed(tok)
//   for each layer (3 of every 4 are Gated DeltaNet, the 4th gated full attention):
//     x = rmsnorm(h)
//     linear:  [qkv | z | b | a] = W_in x;  qkv = silu(causal_conv4(qkv))
//              q, k = l2norm per head (q / sqrt(dk));  beta = sigmoid(b);  g = A softplus(a + dt)
//              per value head: S = exp(g) S;  S += k ((v - S^T k) beta)^T;  o = S^T q
//              h += W_out (rmsnorm(o) * w * silu(z))                   (per value head)
//     full:    [q|gate] per head, k, v = W_qkv x;  q, k = rmsnorm per head, rope on the first
//              rope_dim dims;  h += W_o (attn(q, k, v) * sigmoid(gate))     (GQA 16:2, d 256)
//     x = rmsnorm(h)
//     h += sum_k w_k expert_k(x) + sigmoid(w_sg x) shared(x)
//   logits = lm_head(rmsnorm(h))
//
// Router: logits = W_r x in fp32; the top-k logits; weights = softmax over the full row,
// renormalised over the k chosen (= softmax over the k). The RMSNorms are zero-centred
// (x * (1 + w)); the converter stores 1 + w. The recurrent state (S and the conv window per
// linear layer) is the only state besides the KV cache of the full layers.
#pragma once
#include <initializer_list>
#include <memory>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <string>
#include <vector>
#include "experts.h"
#include "gpu.h"
#include "gpu_cache.h"
#include "json.h"
#include "kernels.h"
#include "plan.h"
#include "platform.h"
#include "probe.h"
#include "threadpool.h"

namespace elserv {

struct Config {
    int vocab, hidden, layers, heads, kv_heads, head_dim, rope_dim, moe_inter, shared_inter;
    int n_experts, topk;
    int lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, lin_conv;
    float eps, rope_theta;
    int64_t max_pos;
    std::vector<bool> full;  // per layer: full attention (else Gated DeltaNet)
    std::vector<bool> moe;   // per layer (all MoE)
    int bos;                 // -1: none prepended
    std::vector<int> eos;
    int conv_dim() const { return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }
    int lin_in_rows() const { return conv_dim() + lin_v_heads * lin_v_dim + 2 * lin_v_heads; }
};

struct Tensor {
    DType t = DType::F32;
    int rows = 0, cols = 0;
    const uint8_t* data = nullptr;
    size_t rb = 0;  // bytes per row
    const uint8_t* row(int r) const { return data + (size_t)r * rb; }
    size_t bytes() const { return rb * rows; }
};

struct Layer {
    const float *in_norm, *post_norm;
    // full attention
    int att_idx = -1;  // index among full-attention layers (KV cache)
    Tensor qkv, o;     // qkv: [q|gate per head] (2*nh*D) | k (kvh*D) | v (kvh*D) rows
    const float *q_norm = nullptr, *k_norm = nullptr;
    // Gated DeltaNet
    int lin_idx = -1;  // index among linear layers (recurrent state)
    Tensor lin_in, lin_out;  // lin_in: qkv (conv_dim) | z (nv*dv) | b (nv) | a (nv) rows
    const float *conv = nullptr, *A = nullptr, *dt_bias = nullptr, *lin_norm = nullptr;
    // moe
    int moe_idx = -1;
    const float* router = nullptr;  // E + 1 rows: the router, then the shared expert's gate
    Tensor sh_gu, sh_down;          // shared expert: gate | up rows, down
};

struct Options {
    std::string mode = "auto";  // auto | mmap | stream
    double mem_budget = 0;      // bytes, stream mode
    int threads = 0;            // decode threads (0 = all)
    int threads_prefill = 0;    // prefill threads (0 = same pool size as decode, all active)
    int io_threads = 4;
    int ctx = 4096;
    bool kv_f32 = false;
    int prefetch_depth = 1;     // layers ahead the router predictor looks
    int prefetch_extra = 4;     // speculative candidates beyond top-k
    bool direct_io = true;
    int prefill_chunk = 0;      // tokens per forward step in prefill (0: 64 on the CPU, auto on a GPU)
    bool verbose = true;
    std::string trace_path;     // append routed (layer, expert) ids per decode step
    std::string gpu = "auto";   // auto: use a GPU if one is available | off
    double gpu_reserve = 512e6; // VRAM left free (other apps, driver, fragmentation)
    int gpu_experts = -1;       // routed experts to keep in VRAM (-1: as many as fit)
    bool gpu_adaptive = true;   // VRAM experts follow the router (false: a fixed set)
    StreamRates stream_rates;   // measured link, RAM and CPU rates: stream misses or run them on the CPU
};

struct RunStats {
    uint64_t predicted = 0, predicted_correct = 0;  // router lookahead recall
    uint64_t prefetch_skipped = 0;                  // layers where low recall throttled prefetch
    double t_attn = 0, t_moe = 0, t_head = 0, t_dense = 0;
    uint64_t gpu_expert_runs = 0, cpu_expert_runs = 0;  // routed (token, expert) pairs by device
};

class Model {
   public:
    // What the probe should time for this architecture: one routed expert,
    // gate+up fused (2 x 512 rows over hidden 2048) and down (2048 rows over 512).
    static Workload probe_workload() {
        Workload w;
        w.name = "qwen3.6 routed expert";
        w.matrices = {{1024, 2048}, {2048, 512}};
        w.dtypes = {DType::Q4_0, DType::Q8_0};
        w.block_bytes = 3ull * 512 * 2048 / 32 * sizeof(BlockQ4_0);  // 1.77 MB at q4_0
        return w;
    }
    // What the planner needs to know about a converted file, read from its header only.
    static Footprint footprint(const std::string& path);
    Model(const std::string& path, const Options& opt);
    // Change thread counts between calls to forward() (used by the tuner).
    void set_threads(int decode, int prefill);
    int threads_decode() const { return td_; }
    int threads_prefill() const { return tp_; }
    ~Model();

    // Run `n` tokens starting at position `pos`. Writes logits of the last token (or of
    // every token if all_logits) into `logits`. Positions must be contiguous with the cache.
    void forward(const int* tokens, int n, int pos, float* logits, bool all_logits = false);

    const Config& cfg() const { return cfg_; }
    ExpertStore& store() { return *store_; }
    const RunStats& run_stats() const { return rs_; }
    void print_memory() const;
    // Push store, lookahead and memory figures into diag (call before a report).
    void publish_diag() const;
    void reset_stats() { store_->stats = ExpertStats(); rs_ = RunStats(); }
    std::string describe() const;
    ThreadPool& pool() { return *pool_; }
    int ctx() const { return opt_.ctx; }
    bool on_gpu() const { return gpu_; }
    std::string blob(const std::string& name) const;  // embedded file, "" if absent
    size_t moe_layers() const { size_t n = 0; for (bool b : cfg_.moe) n += b; return n; }
    double expert_block_bytes() const { return (double)expert_stride_; }

   private:
    void load(const std::string& path);
    Tensor bind(const Json& dir, const std::string& name, int rows, int cols, bool resident);
    const float* bind_f32(const Json& dir, const std::string& name, int n);
    void embed(int tok, float* out);

    void matmul(const Tensor& W, int T, const float* X, const BlockQ8a* XQ, float* Y, int ldy);
    void attention(int l, int T, int pos);
    void linear_attention(int l, int T);
    void reset_state();  // position 0: zero the recurrent state
    void gpu_reset_state();
    void shared_mlp(const Layer& y, int T, float* out);
    void moe(int l, int T);
    void router_logits(int l, int T);
    // Route from rlog_, run the routed experts on the CPU (and, with a GPU, queue the ones
    // resident in VRAM there), combine the CPU part into mlp_out_.
    void moe_routed(int l, int T, bool routed = false);  // routed: ridx_/rw_ already set (by the GPU)

    // ---- GPU path: trunk, KV cache and the hottest experts in VRAM, other experts on the CPU
    bool gpu_init();
    void gpu_load();
    void forward_gpu(const int* tokens, int n, int pos, float* logits, bool all_logits);
    const void* gpu_upload(const Tensor& t);
    bool gpu_upload_cat(std::initializer_list<std::pair<const Tensor*, const void**>> parts);
    const float* gpu_upload_f32(const float* p, size_t n);
    void rope_tables(int T, int pos);
    // Queue the routed experts marked on_gpu (all resident in VRAM) and add their weighted
    // sum to the GPU hidden state.
    bool gpu_service(int m, uint32_t seq, int T, bool block);  // the CPU's part of MoE layer m
    void predict_and_prefetch(int l);
    void route(int l, const float* x, int* idx, float* w);

    Config cfg_;
    Options opt_;
    std::vector<Layer> L_;
    Tensor embed_, head_;
    const float* final_norm_ = nullptr;
    DType expert_t_;
    uint64_t expert_off_ = 0, expert_stride_ = 0, expert_gu_bytes_ = 0, expert_bytes_ = 0;

    File file_;
    Mapping mapping_;
    const uint8_t* map_ = nullptr;
    std::vector<void*> owned_;
    double resident_trunk_ = 0, kv_bytes_ = 0, scratch_bytes_ = 0;
    std::string path_;
    std::vector<std::pair<std::string, std::pair<uint64_t, uint64_t>>> blobs_;
    bool mmap_mode_ = true;

    std::unique_ptr<ThreadPool> pool_;
    int td_ = 1, tp_ = 1;
    std::unique_ptr<ExpertStore> store_;

    // KV cache of the full-attention layers: [att layer][kv_head][pos][head_dim], f16 or f32
    std::vector<uint16_t> kc16_, vc16_;
    std::vector<float> kc32_, vc32_;
    // Gated DeltaNet state per linear layer: S [nv][dk][dv], conv window [conv_dim][KC-1]
    std::vector<float> lin_S_, lin_conv_;
    int next_pos_ = 0;  // the recurrent state covers positions < next_pos_
    int n_full_ = 0, n_lin_ = 0;

    // scratch (sized for prefill_chunk tokens)
    int Tmax_ = 0;
    std::vector<float> h_, xn_, qg_, att_, tmp_, gbuf_, mlp_out_, lin_, conv_out_;
    std::vector<BlockQ8a> xq_, aq_, gq_;
    std::vector<float> scores_;  // per thread, ctx
    std::vector<float> rope_cos_, rope_sin_, inv_freq_;
    // moe scratch
    std::vector<int> ridx_;
    std::vector<float> rw_, eh_, ey_, rlog_;
    std::vector<BlockQ8a> ehq_;
    std::vector<std::vector<int>> predicted_;  // per layer, for recall stats
    std::vector<float> recall_ema_;            // per layer: how well lookahead has been doing
    uint64_t decode_steps_ = 0;
    FILE* trace_ = nullptr;
    RunStats rs_;

    struct GpuLayer {
        const void *qkv = nullptr, *o = nullptr, *lin_in = nullptr, *lin_out = nullptr;
        const void *router = nullptr, *sh_gu = nullptr, *sh_down = nullptr;
        const float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const float *conv = nullptr, *A = nullptr, *dt_bias = nullptr, *lin_norm = nullptr;
    };
    bool gpu_ = false;
    gpu::Info gpu_info_;
    std::vector<GpuLayer> GL_;
    const void* g_head_ = nullptr;
    const float* g_final_norm_ = nullptr;
    uint16_t *g_kc_ = nullptr, *g_vc_ = nullptr;
    float *g_h_ = nullptr, *g_xn_ = nullptr, *g_qg_ = nullptr, *g_att_ = nullptr;
    float *g_lin_ = nullptr, *g_conv_ = nullptr, *g_S_ = nullptr, *g_convst_ = nullptr;  // Gated DeltaNet
    float *g_g_ = nullptr, *g_u_ = nullptr, *g_hh_ = nullptr, *g_mo_ = nullptr, *g_rlog_ = nullptr;
    float *g_logits_ = nullptr, *g_cs_ = nullptr, *g_sn_ = nullptr;
    float *g_eg_ = nullptr, *g_eh_ = nullptr, *g_ey_ = nullptr;  // GPU experts: gate|up, h, y
    void *g_xq_ = nullptr, *g_hq_ = nullptr, *g_aq_ = nullptr;  // 8-bit copies of xn / h for the decode matvecs
    int* g_ids_ = nullptr;           // routing on the GPU: T x K expert ids and weights
    float* g_w_ = nullptr;
    const void** g_table_ = nullptr;  // per expert key: its weights in VRAM, or nullptr
    const void** p_table_ = nullptr;  // pinned: the table as uploaded for the current step
    float *p_xn_ = nullptr, *p_logits_ = nullptr, *p_rope_ = nullptr;
    // per MoE layer, for the CPU's part: x, ids, weights (pinned, filled by the GPU) and
    // the result plus flags (host-mapped, read by the GPU)
    float* p_lxn_ = nullptr;
    int* p_lids_ = nullptr;
    float* p_lw_ = nullptr;
    float* m_mo_ = nullptr;
    uint32_t* m_flags_ = nullptr;  // [n_moe] routing ready, [n_moe] CPU part ready, [n_moe] skip
    uint32_t seq_ = 0;
    gpu::Graph* g_graph_ = nullptr;  // the decode step, captured
    bool g_graphs_ = getenv("ELSERV_GPU_NO_GRAPH") == nullptr;
    std::vector<int> moe_layer_;      // moe index -> layer
    std::vector<int> pending_admit_;  // experts the CPU ran this step: offered to the cache after it
    std::vector<void*> g_allocs_;
    std::unique_ptr<GpuExpertCache> gcache_;  // routed experts in VRAM
    std::unique_ptr<GpuExpertStream> gstream_;  // prefill: the experts the cache lacks, copied in per step
    GpuArena arena_;                    // scratch that grows with a step's tokens
    GpuStepMemory step_mem_;            // borrowed for a streamed prefill call
    std::vector<size_t> stream_sizes_;  // what it borrows: arena for Tbig_, then the ring's parts
    std::vector<uint8_t*> stream_ring_;
    int Tbig_ = 0;                      // tokens per streamed prefill step
    int lid_stride_ = 0;                // p_lids_/p_lw_ entries per MoE layer
    bool gpu_stream_step(int T) const;
    static constexpr int kHeadRows = 32;  // output-head rows per pass on the GPU (logits scratch)
    double g_trunk_bytes_ = 0, g_kv_bytes_ = 0, g_expert_bytes_ = 0, g_scratch_bytes_ = 0;
};

}  // namespace elserv
