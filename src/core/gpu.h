// gpu.h - the GPU as a set of operations, independent of the API underneath.
//
// A backend (CUDA today; Vulkan and Metal later) implements these. Model adapters build
// their GPU forward pass from them, the same way the CPU pass is built from kernels.h, and
// never touch the API itself. A build without any backend links gpu_none.cpp: available()
// is false and the CPU path runs unchanged.
//
// Everything is asynchronous on one in-order stream unless it says otherwise; sync()
// waits for it. Weights are uploaded in their file formats (q8_0, q4_0, f32 blocks)
// and read packed, as on the CPU.
//
// Determinism: every output element comes from one thread group with a fixed reduction
// order and no atomics, so a run repeats exactly. Results are not bit-identical to the
// CPU path (sums are ordered differently, the KV cache is f16, and prefill attention on tensor
// cores rounds its products to f16); tests compare both against the reference model instead.
// Activations for quantized weights are quantized to 8 bits per 32 values, as on the CPU.
// How experts larger than VRAM are cached and streamed: docs/expert-streaming.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include "kernels.h"

namespace elserv {
namespace gpu {

struct Info {
    bool ok = false;
    std::string api, name, error;
    int cc_major = 0, cc_minor = 0;
    double vram_total = 0, vram_free = 0;
};

// Pick and initialise a device (only one is used). Safe to call when none exists.
Info init(int device = 0);
bool available();
const char* api();  // "cuda", or "none"

double vram_free();
double vram_used_by_us();  // bytes this process allocated through alloc()

void* alloc(size_t bytes);  // device memory; nullptr when out of memory
void free(void* p);
void* host_alloc(size_t bytes);  // pinned host memory, for fast async copies
void host_free(void* p);
// Pinned host memory the GPU reads and writes directly (zero-copy), for flags and small
// buffers shared while work runs. The same address is valid on both sides. host_free frees it.
void* host_alloc_mapped(size_t bytes);

// Copies. upload() is synchronous (load time); h2d/d2h are queued on the stream.
void upload(void* dst, const void* src, size_t bytes);
void h2d(void* dst, const void* src, size_t bytes);
void d2h(void* dst, const void* src, size_t bytes);
void memset0(void* dst, size_t bytes);

// Events: record at the current end of the stream, wait on the host.
struct Event;
Event* event_create();
void event_destroy(Event* e);
void record(Event* e);
void wait(Event* e);
void sync();
// Start queued work now. Windows (WDDM) holds commands in a buffer until something forces a
// submit; without this, work queued for overlap with the CPU would sit idle until the next
// wait. Cheap and non-blocking; a no-op where the driver submits immediately.
void flush();

// A second stream for copies (a copy engine), concurrent with the main stream. upload_side
// waits until the main stream has passed `after` (record()ed there; may be nullptr), copies
// from pinned host memory and records `done`. Safe to call from one helper thread while the
// main thread queues work. query() tells, without blocking, whether `done` has passed.
void upload_side(void* dst, const void* pinned_src, size_t bytes, Event* after, Event* done);
bool query(Event* e);
void sync_side();
// Hold the main stream until `e` (recorded on any stream, e.g. upload_side's `done`) has passed.
// The host does not wait. `e` must have been recorded before this call.
void stream_wait(Event* e);

// Profiling (diagnostics): when on, every operation is timed on the device with events and
// reported to diag as "gk.<label>.<kernel>" counters (device time and bytes), resolved at the
// next wait()/sync(). label() names the part of the model that the following operations
// belong to (a string literal; it stays until changed). Costs two events per operation.
void profile(bool on);
// Size the backend's internal scratch for activations of up to act_values floats per
// operation and attention over `heads` heads of head_dim. Call once after loading, before
// queuing work (allocating later could stall behind queued work that waits on the host).
void reserve_scratch(size_t act_values, int heads, int head_dim);
bool profiling();
void label(const char* l);
// Size the scratch moe_experts needs to sort many tokens' (token, expert) items by expert:
// up to `items` items (tokens x top-k) over `experts` experts per layer. Call once after
// loading, like reserve_scratch. Every moe_experts call must use exactly `experts` per layer.
void reserve_moe_scratch(int items, int experts);

// ---- operations (all queued on the stream)

// y[t] = w * x[t] / rms(x[t]), rows of n, T rows.
// If q: also an 8-bit copy of y for matvec_q / moe_experts (q8_bytes(T, n)).
void rmsnorm(const float* x, const float* w, float* y, int T, int n, float eps, void* q = nullptr);

// Y[t*ldy + r] = sum_c W[r][c] * X[t*ldx + c] for r < rows, t < T. W is in `t`'s packed
// row format (rows of row_bytes(t, cols)). If accumulate, adds to Y instead.
// With quantized weights and several vectors (prefill) X is rounded to 8 bits per 32-block,
// as for one vector, and the product is tiled so each weight is read once per 32 vectors.
void matvec(DType t, const void* W, int rows, int cols, const float* X, int ldx, int T, float* Y, int ldy,
            bool accumulate = false);

// One vector already in 8-bit form (from rmsnorm/silu_mul): Y (+)= W x. q8_0/q4_0 weights.
void matvec_q(DType t, const void* W, int rows, int cols, const void* Q, float* Y, bool accumulate = false);

// Many small matrix-vector products in one launch: item i multiplies the matrix at
// W[i] (device pointer to packed rows; `rows` x `cols`) by X + xrow[i]*ldx and writes
// Y + i*ldy. W and xrow are device arrays of n entries; X has nx rows (xrow[i] < nx).
void matvec_batched(DType t, const void* const* W, int rows, int cols, const float* X, int ldx, int nx,
                    const int* xrow, int n, float* Y, int ldy);

// h[i*n + j] = silu(g[i*ldg + j]) * u[i*ldg + j], i < m, j < n.
void silu_mul(const float* g, const float* u, int ldg, float* h, int m, int n, void* q = nullptr);  // q: as rmsnorm
size_t q8_bytes(int rows, int cols);
// y[i] += a[i] (+ b[i] when b != nullptr), i < n.
void add(float* y, const float* a, const float* b, size_t n);

// Rotary embedding (rotate-half) on q heads and k heads, then append k, v (f16) to the
// cache [layer][kv_head][ctx][D] at positions pos..pos+T-1. cs/sn: T x D/2 cos and sin.
// qg: T rows of width qw, head h's q at h*qstride. k, v: T rows of kvh*D.
void rope_kv(float* qg, int qw, int qstride, int nh, float* k, const float* v, int kvh, int D, int T, int pos,
             const float* cs, const float* sn, uint16_t* kc, uint16_t* vc, int layer, int ctx);

// Per head: optional RMSNorm over D (weights qn for q heads, kn for k heads; nullptr: none),
// then rotate-half RoPE over the first `rot` dims (cs/sn: T x rot/2); q in place, k and v
// appended to the f16 cache as rope_kv. k and v rows are ldk apart (e.g. inside a fused q|k|v).
void norm_rope_kv(float* qg, int qw, int qstride, int nh, float* k, const float* v, int ldk, int kvh, int D, int rot,
                  const float* qn, const float* kn, float eps, int T, int pos, const float* cs, const float* sn,
                  uint16_t* kc, uint16_t* vc, int layer, int ctx);

// Depthwise causal convolution with kernel KC, then SiLU, over T tokens in order: channel c of
// token t is sum_j w[c*KC + j] * x[t - KC + 1 + j]; `state` (C x (KC-1)) holds the inputs
// before token 0 and is updated. in: T rows of ldin (first C used); out: T rows of C.
void conv_silu(const float* in, int ldin, int C, int T, int KC, const float* w, float* state, float* out);

// Gated delta rule (Gated DeltaNet linear attention) over T tokens in order, then the gated
// RMSNorm. cv: T rows of ldc holding q (nk x dk), k (nk x dk), v (nv x dv) after conv_silu;
// zab: T rows of ldz holding z (nv x dv), b (nv), a (nv). A = -exp(A_log), dtb: per value
// head. S: nv x dk x dv state, updated. out: T rows of nv*dv; q: its 8-bit copy (or nullptr).
void gated_delta(const float* cv, int ldc, int nk, int nv, int dk, int dv, const float* zab, int ldz, const float* A,
                 const float* dtb, const float* nw, float eps, float* S, int T, float* out, void* q = nullptr);

// y[t*n + i] += sigmoid(g[t*ldg]) * x[t*n + i] (a scalar gate per token, e.g. a shared expert's).
void add_gated(float* y, const float* x, const float* g, int ldg, int T, int n);

// Causal attention for T new tokens at positions pos.. over the f16 cache, GQA
// (nh query heads, kvh kv heads). Query h of token t at qg + t*qw + h*qstride; if
// gate_off >= 0 the output is multiplied by sigmoid(qg[... + gate_off + d]). Output:
// out[t*nh*D + h*D + d].
// If q: also out's 8-bit copy (as rmsnorm).
void attention(const float* qg, int qw, int qstride, int gate_off, const uint16_t* kc, const uint16_t* vc, int layer,
               int ctx, int nh, int kvh, int D, int T, int pos, float* out, void* q = nullptr);

// out[t][j] = sum over the items of token t of w[i] * y[i*ldy + j], items listed per token
// as tok_first[t]..tok_first[t+1]-1 in ascending order (fixed sum order). out is n wide.
void weighted_sum(const float* y, int ldy, const float* w, const int* tok_first, int T, int n, float* out,
                  bool accumulate);

// ---- mixture of experts with the routing on the GPU

// Per token: s = sigmoid(logit), selection by s + bias (optionally group-limited: the
// topk_group groups with the largest sum of their top two), the K best in ascending expert
// id, weights s (normalised to sum 1 if norm), times scale. Ties go to the lower id.
// If pub: also writes ids, w and x (T rows of xn floats from xsrc) to host-mapped memory and,
// once all of it is out, sets *flag = v (like signal()).
struct RoutePublish {
    int* ids;
    float* w;
    float* x;
    const float* xsrc;
    int xn;
    uint32_t* flag;
    uint32_t v;
};
void moe_route(const float* logits, const float* bias, int T, int E, int K, int n_group, int topk_group, bool norm,
               float scale, int* ids, float* w, const RoutePublish* pub = nullptr);
// Softmax routing (Qwen, Mixtral style): the K largest logits (row stride ld), ties to the lower
// id, in ascending id; weights = softmax over the K chosen (the full softmax renormalised).
void moe_route_softmax(const float* logits, int ld, int T, int E, int K, int* ids, float* w,
                       const RoutePublish* pub = nullptr);

// Routed experts whose weights are in VRAM, located through a device table: item i is
// token i/K with expert ids[i] at table[base + ids[i]] (gate|up rows 2*MI x Hd, then down
// rows Hd x MI at +gu_bytes), or nullptr when not resident (skipped: the host computes it).
// out[t] += sum over resident k, in ascending k, of w[i] * down(silu(gate x) * up x).
// Many tokens: the items are sorted by expert on the GPU and each resident expert's weights are
// read once per 32 of its items (needs reserve_moe_scratch).
// eg, eh, ey: scratch of T*K*2*MI, T*K*MI, T*K*Hd floats.
// Xq: X's 8-bit copy if the caller has it (else made here). out == nullptr: the weighted sum is
// left to wait_combine_add.
void moe_experts(DType t, const void* const* table, int base, const int* ids, const float* w, int T, int K,
                 const float* X, const void* Xq, int Hd, int MI, size_t gu_bytes, float* eg, float* eh, float* ey,
                 float* out);

// out[t] += sum over k (ascending) of w[i] * ey[i] for items i = t*K + k whose table entry
// table[base + ids[i]] is non-null: the weighted sum moe_experts(out = nullptr) leaves to the
// caller, once several calls (e.g. one per group of streamed experts) have filled ey.
void moe_combine(const float* ey, const float* w, const int* ids, const void* const* table, int base, int T, int K,
                 int Hd, float* out);

// Host <-> GPU hand-off without a round trip through the host's queue. signal() writes v to
// *flag (host-mapped) once the work queued before it is done. wait_add() holds the stream
// until the host has set *flag == v, then adds src (host-mapped, n floats) to y unless the
// host set *skip != 0.
void signal(uint32_t* flag, uint32_t v);
void wait_add(const uint32_t* flag, uint32_t v, const uint32_t* skip, const float* src, float* y, size_t n);
// The same, adding first the weighted sum moe_experts(out = nullptr) left in ey (T x Hd out).
void wait_combine_add(const uint32_t* flag, uint32_t v, const uint32_t* skip, const float* src, float* y, int T,
                      int Hd, const float* ey, const float* w, const int* ids, int K, const void* const* table,
                      int base);

// ---- graphs: a step's work captured once and replayed with one launch
//
// Between capture_begin and capture_end operations are recorded, not run, and the ones that
// depend on the step (rope_kv and attention: the position; signal and wait_add: the value)
// read it from device memory that set_step() fills before each launch. Attention is captured
// in its split form for one token, sized for any position. No profiling while capturing.
struct Graph;
void set_step(int pos, uint32_t seq);  // queued: for graphs launched after it
void capture_begin();
Graph* capture_end();
void graph_launch(Graph* g);
void graph_destroy(Graph* g);

}  // namespace gpu
}  // namespace elserv
