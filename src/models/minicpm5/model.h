// model.h - MiniCPM5-MoE forward pass.
//
//   h = embed(tok)
//   for each layer:
//     x  = rmsnorm(h)
//     [q|gate] per head = q_proj(x)            (interleaved per head: q 128, gate 128)
//     q,k = rope(q), rope(k);  attn = softmax(qk^T/sqrt(d)) v      (GQA 32:2)
//     h += o_proj(attn * sigmoid(gate))
//     x  = rmsnorm(h)
//     h += dense_mlp(x)                                     layer 0
//     h += sum_k w_k expert_k(x) + shared(x)                layers 1..27
//   logits = lm_head(rmsnorm(h))
//
// Router: s = sigmoid(W_r x) in fp32; experts chosen by top-k of (s + bias); weights are
// the *unbiased* s of the chosen experts, renormalised, times routed_scaling_factor.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "experts.h"
#include "json.h"
#include "kernels.h"
#include "plan.h"
#include "platform.h"
#include "probe.h"
#include "threadpool.h"

namespace elserv {

struct Config {
    int vocab, hidden, layers, heads, kv_heads, head_dim, inter, moe_inter;
    int n_experts, topk, n_shared, n_group, topk_group;
    float routed_scale, eps, rope_theta;
    bool norm_topk;
    int64_t max_pos;
    std::vector<bool> moe;  // per layer
    int bos;
    std::vector<int> eos;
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
    Tensor q, k, v, o;
    // dense
    Tensor gate, up, down;
    // moe
    int moe_idx = -1;
    const float *router = nullptr, *router_bias = nullptr;
    Tensor sh_gate, sh_up, sh_down;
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
    int prefill_chunk = 64;
    bool verbose = true;
    std::string trace_path;     // append routed (layer, expert) ids per decode step
};

struct RunStats {
    uint64_t predicted = 0, predicted_correct = 0;  // router lookahead recall
    uint64_t prefetch_skipped = 0;                  // layers where low recall throttled prefetch
    double t_attn = 0, t_moe = 0, t_head = 0, t_dense = 0;
};

class Model {
   public:
    // What the probe should time for this architecture: one routed expert,
    // gate+up fused (2 x 512 rows over hidden 2048) and down (2048 rows over 512).
    static Workload probe_workload() {
        Workload w;
        w.name = "minicpm5 routed expert";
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
    void dense_mlp(const Tensor& g, const Tensor& u, const Tensor& d, int T, float* out, bool accumulate);
    void moe(int l, int T);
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

    // KV cache: [layer][kv_head][pos][head_dim], f16 or f32
    std::vector<uint16_t> kc16_, vc16_;
    std::vector<float> kc32_, vc32_;

    // scratch (sized for prefill_chunk tokens)
    int Tmax_ = 0;
    std::vector<float> h_, xn_, qg_, kb_, vb_, att_, tmp_, gbuf_, mlp_out_;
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
};

}  // namespace elserv
