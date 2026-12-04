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
// CPU path (activations stay f32 instead of being quantized to 8 bits, and sums are
// ordered differently); tests compare both against the reference model instead.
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

// Profiling (diagnostics): when on, every operation is timed on the device with events and
// reported to diag as "gk.<label>.<kernel>" counters (device time and bytes), resolved at the
// next wait()/sync(). label() names the part of the model that the following operations
// belong to (a string literal; it stays until changed). Costs two events per operation.
void profile(bool on);
bool profiling();
void label(const char* l);

// ---- operations (all queued on the stream)

// y[t] = w * x[t] / rms(x[t]), rows of n, T rows.
void rmsnorm(const float* x, const float* w, float* y, int T, int n, float eps);

// Y[t*ldy + r] = sum_c W[r][c] * X[t*ldx + c] for r < rows, t < T. W is in `t`'s packed
// row format (rows of row_bytes(t, cols)). If accumulate, adds to Y instead.
void matvec(DType t, const void* W, int rows, int cols, const float* X, int ldx, int T, float* Y, int ldy,
            bool accumulate = false);

// Many small matrix-vector products in one launch: item i multiplies the matrix at
// W[i] (device pointer to packed rows; `rows` x `cols`) by X + xrow[i]*ldx and writes
// Y + i*ldy. W and xrow are device arrays of n entries.
void matvec_batched(DType t, const void* const* W, int rows, int cols, const float* X, int ldx, const int* xrow,
                    int n, float* Y, int ldy);

// h[i*n + j] = silu(g[i*ldg + j]) * u[i*ldg + j], i < m, j < n.
void silu_mul(const float* g, const float* u, int ldg, float* h, int m, int n);
// y[i] += a[i] (+ b[i] when b != nullptr), i < n.
void add(float* y, const float* a, const float* b, size_t n);

// Rotary embedding (rotate-half) on q heads and k heads, then append k, v (f16) to the
// cache [layer][kv_head][ctx][D] at positions pos..pos+T-1. cs/sn: T x D/2 cos and sin.
// qg: T rows of width qw, head h's q at h*qstride. k, v: T rows of kvh*D.
void rope_kv(float* qg, int qw, int qstride, int nh, float* k, const float* v, int kvh, int D, int T, int pos,
             const float* cs, const float* sn, uint16_t* kc, uint16_t* vc, int layer, int ctx);

// Causal attention for T new tokens at positions pos.. over the f16 cache, GQA
// (nh query heads, kvh kv heads). Query h of token t at qg + t*qw + h*qstride; if
// gate_off >= 0 the output is multiplied by sigmoid(qg[... + gate_off + d]). Output:
// out[t*nh*D + h*D + d].
void attention(const float* qg, int qw, int qstride, int gate_off, const uint16_t* kc, const uint16_t* vc, int layer,
               int ctx, int nh, int kvh, int D, int T, int pos, float* out);

// out[t][j] = sum over the items of token t of w[i] * y[i*ldy + j], items listed per token
// as tok_first[t]..tok_first[t+1]-1 in ascending order (fixed sum order). out is n wide.
void weighted_sum(const float* y, int ldy, const float* w, const int* tok_first, int T, int n, float* out,
                  bool accumulate);

}  // namespace gpu
}  // namespace elserv
