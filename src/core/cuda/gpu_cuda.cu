// gpu_cuda.cu - the gpu.h operations on CUDA.
//
// The runtime is linked statically and talks to the driver (nvcuda.dll / libcuda.so)
// that it loads itself, so a machine without an NVIDIA driver still runs elserv on the
// CPU: init() just reports why the GPU is unavailable.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>
#include "common.h"
#include "diag.h"
#include "gpu.h"

namespace elserv {
namespace gpu {

namespace {

cudaStream_t g_stream = nullptr;
cudaStream_t g_side = nullptr;  // copies that overlap the main stream
int g_dev = 0;
bool g_ok = false;

// Step parameters in device memory, for work captured once into a graph and replayed: kernels
// captured in graph mode read the position and step number from here instead of their
// launch arguments.
struct StepParams {
    int pos;
    uint32_t seq;
};
StepParams* g_dp = nullptr;      // device
StepParams* g_hp = nullptr;      // pinned staging
bool g_capturing = false;        // inside capture_begin/capture_end
inline const StepParams* dpm() { return g_capturing ? g_dp : nullptr; }
std::mutex g_mu;
std::unordered_map<void*, size_t> g_allocs;
double g_used = 0;

#define CK(call)                                                                              \
    do {                                                                                      \
        cudaError_t e_ = (call);                                                              \
        if (e_ != cudaSuccess) die("CUDA error %s at %s:%d: %s", cudaGetErrorName(e_), __FILE__, \
                                   __LINE__, cudaGetErrorString(e_));                         \
    } while (0)
#define CKL() CK(cudaGetLastError())

// ---- profiling: events around each operation, resolved into diag counters at sync points
bool g_prof = false;
const char* g_label = "";
struct Pending {
    diag::Counter* c;
    int phase;
    double bytes;
    cudaEvent_t a, b;
};
std::vector<Pending> g_pend;
std::vector<cudaEvent_t> g_evpool;

cudaEvent_t ev_get() {
    if (!g_evpool.empty()) {
        cudaEvent_t e = g_evpool.back();
        g_evpool.pop_back();
        return e;
    }
    die("gpu profiling: out of events (resolve more often)");
}

struct Prof {
    bool on = false;
    Pending p{};
    Prof(const char* kernel, double bytes) {
        if (!g_prof || g_capturing) return;
        on = true;
        const std::string name = std::string("gk.") + g_label + "." + kernel;
        p.c = &diag::counter(name.c_str());
        p.phase = diag::phase();
        p.bytes = bytes;
        p.a = ev_get();
        p.b = ev_get();
        CK(cudaEventRecord(p.a, g_stream));
    }
    ~Prof() {
        if (!on) return;
        CK(cudaEventRecord(p.b, g_stream));
        g_pend.push_back(p);
    }
};

void resolve() {  // call only after the stream has finished the pending operations
    for (const Pending& p : g_pend) {
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, p.a, p.b));
        p.c->calls[p.phase]++;
        p.c->seconds[p.phase] += ms / 1e3;
        p.c->bytes[p.phase] += p.bytes;
        g_evpool.push_back(p.a);
        g_evpool.push_back(p.b);
    }
    g_pend.clear();
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float half_at(const uint8_t* p) {  // 2-byte aligned f16
    return __half2float(*(const __half*)p);
}

// One weight row against one activation vector, reduced over the warp (every lane gets
// the sum). Lane layout per 32-wide block: 8 lanes x 4 values, 4 blocks per iteration,
// so a warp reads contiguous bytes of weights and of x.
template <int DT>
__device__ __forceinline__ float row_dot(const uint8_t* __restrict__ w, const float* __restrict__ x, int cols, int lane) {
    float s = 0.f;
    if (DT == (int)DType::F32) {
        const float4* w4 = (const float4*)w;
        const float4* x4 = (const float4*)x;
        for (int i = lane; i < cols / 4; i += 32) {
            const float4 a = w4[i], b = x4[i];
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else if (DT == (int)DType::Q8_0) {
        const int nb = cols / 32, sub = lane & 7;
#pragma unroll 4
        for (int b = lane >> 3; b < nb; b += 4) {
            const uint8_t* blk = w + (size_t)b * 34;
            const uint16_t q01 = *(const uint16_t*)(blk + 2 + 4 * sub);
            const uint16_t q23 = *(const uint16_t*)(blk + 4 + 4 * sub);
            const float4 xv = *(const float4*)(x + b * 32 + 4 * sub);
            const float p = (float)(int8_t)(q01 & 0xff) * xv.x + (float)(int8_t)(q01 >> 8) * xv.y +
                            (float)(int8_t)(q23 & 0xff) * xv.z + (float)(int8_t)(q23 >> 8) * xv.w;
            s += half_at(blk) * p;
        }
    } else {  // Q4_0: qs[j] low nibble = element j, high nibble = element j+16
        const int nb = cols / 32, sub = lane & 7;
#pragma unroll 4
        for (int b = lane >> 3; b < nb; b += 4) {
            const uint8_t* blk = w + (size_t)b * 18;
            const uint16_t q = *(const uint16_t*)(blk + 2 + 2 * sub);
            const float2 xl = *(const float2*)(x + b * 32 + 2 * sub);
            const float2 xh = *(const float2*)(x + b * 32 + 16 + 2 * sub);
            const float p = (float)((int)(q & 0xf) - 8) * xl.x + (float)((int)((q >> 8) & 0xf) - 8) * xl.y +
                            (float)((int)((q >> 4) & 0xf) - 8) * xh.x + (float)((int)(q >> 12) - 8) * xh.y;
            s += half_at(blk) * p;
        }
    }
    return warp_sum(s);
}

size_t rbytes(DType t, int cols) { return row_bytes(t, cols); }

constexpr int kWarps = 8;  // 256 threads per block

// Single vector (T == 1): x staged in shared memory, each warp takes rows_per_warp rows.
template <int DT>
__global__ void k_matvec1(const uint8_t* __restrict__ W, size_t rb, int rows, int cols, const float* __restrict__ X,
                          float* __restrict__ Y, int rows_per_warp, bool acc) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = X[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * kWarps + warp) * rows_per_warp;
    for (int r = r0; r < min(rows, r0 + rows_per_warp); r++) {
        const float s = row_dot<DT>(W + (size_t)r * rb, xs, cols, lane);
        if (lane == 0) Y[r] = acc ? Y[r] + s : s;
    }
}

// Several vectors (prefill): x read through the cache; one warp per row, all T tokens.
template <int DT>
__global__ void k_matvecT(const uint8_t* __restrict__ W, size_t rb, int rows, int cols, const float* __restrict__ X,
                          int ldx, int T, float* __restrict__ Y, int ldy, bool acc) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * kWarps + warp;
    if (r >= rows) return;
    const uint8_t* wr = W + (size_t)r * rb;
    for (int t = 0; t < T; t++) {
        const float s = row_dot<DT>(wr, X + (size_t)t * ldx, cols, lane);
        if (lane == 0) {
            float* y = Y + (size_t)t * ldy + r;
            *y = acc ? *y + s : s;
        }
    }
}

template <int DT>
__global__ void k_matvec_batched(const void* const* __restrict__ Wp, size_t rb, int rows, int cols,
                                 const float* __restrict__ X, int ldx, const int* __restrict__ xrow,
                                 float* __restrict__ Y, int ldy, int rows_per_warp) {
    extern __shared__ float xs[];
    const int item = blockIdx.y;
    const float* x = X + (size_t)xrow[item] * ldx;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const uint8_t* W = (const uint8_t*)Wp[item];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * kWarps + warp) * rows_per_warp;
    float* y = Y + (size_t)item * ldy;
    for (int r = r0; r < min(rows, r0 + rows_per_warp); r++) {
        const float s = row_dot<DT>(W + (size_t)r * rb, xs, cols, lane);
        if (lane == 0) y[r] = s;
    }
}

struct BQ8 {
    int qs[8];  // 32 int8
    float d;
};

// One warp quantizes the 32 values v (one per lane) into *q.
__device__ __forceinline__ void quant_warp(float v, BQ8* q, int lane) {
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float id = a > 0.f ? 127.f / a : 0.f;
    ((int8_t*)q->qs)[lane] = (int8_t)__float2int_rn(v * id);
    if (lane == 0) q->d = a / 127.f;
}

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n,
                          float eps, BQ8* __restrict__ q) {
    __shared__ float part[32];
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) part[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(part[0] / n + eps);
    if (!q) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = w[i] * (xr[i] * r);
        return;
    }
    const int lane = threadIdx.x & 31, nb = n / 32;  // also the 8-bit copy, one warp per block
    BQ8* qr = q + (size_t)blockIdx.x * nb;
    for (int b = threadIdx.x >> 5; b < nb; b += blockDim.x >> 5) {
        const int i = b * 32 + lane;
        const float v = w[i] * (xr[i] * r);
        yr[i] = v;
        quant_warp(v, qr + b, lane);
    }
}

// h = silu(g) * u and its 8-bit copy; grid (blocks of 8 x 32 values, m rows)
__global__ void k_silu_mul_q(const float* __restrict__ g, const float* __restrict__ u, int ldg, float* __restrict__ h,
                             int n, BQ8* __restrict__ q) {
    const int r = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, nb = n / 32;
    if (b >= nb) return;
    const int c = b * 32 + lane;
    const float gv = g[(size_t)r * ldg + c];
    const float v = gv / (1.f + __expf(-gv)) * u[(size_t)r * ldg + c];
    h[(size_t)r * n + c] = v;
    quant_warp(v, q + (size_t)r * nb + b, lane);
}

__global__ void k_silu_mul(const float* __restrict__ g, const float* __restrict__ u, int ldg, float* __restrict__ h,
                           int m, int n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)m * n) return;
    const size_t r = i / n, c = i % n;
    const float gv = g[r * ldg + c];
    h[i] = gv / (1.f + __expf(-gv)) * u[r * ldg + c];
}

__global__ void k_add(float* __restrict__ y, const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] += b ? a[i] + b[i] : a[i];
}

// grid (T, nh + kvh), D/2 threads.
__global__ void k_rope_kv(float* qg, int qw, int qstride, int nh, float* k, const float* v, int kvh, int D, int pos,
                          const float* cs, const float* sn, __half* kc, __half* vc, int layer, int ctx,
                          const StepParams* dp) {
    if (dp) pos = dp->pos;
    const int t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x, half = D / 2;
    const float c = cs[t * half + i], s = sn[t * half + i];
    float* p;
    if (hh < nh) p = qg + (size_t)t * qw + (size_t)hh * qstride;
    else p = k + ((size_t)t * kvh + (hh - nh)) * D;
    const float x1 = p[i], x2 = p[i + half];
    const float r1 = x1 * c - x2 * s, r2 = x2 * c + x1 * s;
    p[i] = r1;
    p[i + half] = r2;
    if (hh >= nh) {
        const int kh = hh - nh;
        const size_t off = (((size_t)layer * kvh + kh) * ctx + (pos + t)) * D;
        kc[off + i] = __float2half_rn(r1);
        kc[off + i + half] = __float2half_rn(r2);
        const float* vv = v + ((size_t)t * kvh + kh) * D;
        vc[off + i] = __float2half_rn(vv[i]);
        vc[off + i + half] = __float2half_rn(vv[i + half]);
    }
}

// grid (nh, T), 8 warps. Flash-style: each warp walks positions w, w+8, ... with an online
// softmax; lane l owns dims VPL*l .. VPL*l+VPL-1 (VPL = D/32). Warps merge in a fixed order.
template <int D>
__global__ void k_attention(const float* __restrict__ qg, int qw, int qstride, int gate_off,
                            const __half* __restrict__ kc, const __half* __restrict__ vc, int layer, int ctx, int nh,
                            int kvh, int pos, float* __restrict__ out) {
    constexpr int VPL = D / 32;
    __shared__ float sm[kWarps], sl[kWarps], sacc[kWarps][D];
    const int h = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kh = h / (nh / kvh), n = pos + t + 1;
    const float* q = qg + (size_t)t * qw + (size_t)h * qstride;
    const float scale = rsqrtf((float)D);
    float qv[VPL], acc[VPL];
#pragma unroll
    for (int i = 0; i < VPL; i++) { qv[i] = q[VPL * lane + i]; acc[i] = 0.f; }
    const size_t base = ((size_t)layer * kvh + kh) * ctx * D;
    float m = -INFINITY, l = 0.f;
    for (int j = warp; j < n; j += kWarps) {
        const __half2* kp = (const __half2*)(kc + base + (size_t)j * D + VPL * lane);
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < VPL / 2; i++) {
            const float2 kk = __half22float2(kp[i]);
            d += qv[2 * i] * kk.x + qv[2 * i + 1] * kk.y;
        }
        const float s = warp_sum(d) * scale;
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn), p = __expf(s - mn);
        const __half2* vp = (const __half2*)(vc + base + (size_t)j * D + VPL * lane);
#pragma unroll
        for (int i = 0; i < VPL / 2; i++) {
            const float2 vv = __half22float2(vp[i]);
            acc[2 * i] = acc[2 * i] * corr + p * vv.x;
            acc[2 * i + 1] = acc[2 * i + 1] * corr + p * vv.y;
        }
        l = l * corr + p;
        m = mn;
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int i = 0; i < VPL; i++) sacc[warp][VPL * lane + i] = acc[i];
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float M = -INFINITY;
        for (int w = 0; w < kWarps; w++) M = fmaxf(M, sm[w]);
        float L = 0.f, o = 0.f;
        for (int w = 0; w < kWarps; w++) {
            if (sl[w] == 0.f) continue;  // this warp saw no positions
            const float f = __expf(sm[w] - M);
            L += sl[w] * f;
            o += sacc[w][d] * f;
        }
        o /= L;
        if (gate_off >= 0) o *= 1.f / (1.f + __expf(-q[gate_off + d]));
        out[((size_t)t * nh + h) * D + d] = o;
    }
}

// Decode (one query) over a long cache: positions split into S chunks, one block per
// (head, chunk), each leaving (m, l, acc[D]) for k_attn_combine to merge in chunk order.
template <int D>
__global__ void k_attention_split(const float* __restrict__ qg, int qstride, const __half* __restrict__ kc,
                                  const __half* __restrict__ vc, int layer, int ctx, int nh, int kvh, int n, int chunk,
                                  float* __restrict__ part, const StepParams* dp, int per_split) {
    constexpr int VPL = D / 32;
    __shared__ float sm[kWarps], sl[kWarps], sacc[kWarps][D];
    const int h = blockIdx.x, sidx = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (dp) {  // graph mode: the grid has the most splits; the position decides how many work
        n = dp->pos + 1;
        const int S = min((int)gridDim.y, max(2, (n + per_split - 1) / per_split));
        chunk = (n + S - 1) / S;
        if (sidx >= S) {
            if (threadIdx.x == 0) part[((size_t)h * gridDim.y + sidx) * (D + 2) + D + 1] = 0.f;  // empty
            return;
        }
    }
    const int kh = h / (nh / kvh);
    const int j0 = sidx * chunk, j1 = min(n, j0 + chunk);
    const float* q = qg + (size_t)h * qstride;
    const float scale = rsqrtf((float)D);
    float qv[VPL], acc[VPL];
#pragma unroll
    for (int i = 0; i < VPL; i++) { qv[i] = q[VPL * lane + i]; acc[i] = 0.f; }
    const size_t base = ((size_t)layer * kvh + kh) * ctx * D;
    float m = -INFINITY, l = 0.f;
    for (int j = j0 + warp; j < j1; j += kWarps) {
        const __half2* kp = (const __half2*)(kc + base + (size_t)j * D + VPL * lane);
        float d = 0.f;
#pragma unroll
        for (int i = 0; i < VPL / 2; i++) {
            const float2 kk = __half22float2(kp[i]);
            d += qv[2 * i] * kk.x + qv[2 * i + 1] * kk.y;
        }
        const float s = warp_sum(d) * scale;
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn), p = __expf(s - mn);
        const __half2* vp = (const __half2*)(vc + base + (size_t)j * D + VPL * lane);
#pragma unroll
        for (int i = 0; i < VPL / 2; i++) {
            const float2 vv = __half22float2(vp[i]);
            acc[2 * i] = acc[2 * i] * corr + p * vv.x;
            acc[2 * i + 1] = acc[2 * i + 1] * corr + p * vv.y;
        }
        l = l * corr + p;
        m = mn;
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int i = 0; i < VPL; i++) sacc[warp][VPL * lane + i] = acc[i];
    __syncthreads();
    float* out = part + ((size_t)h * gridDim.y + sidx) * (D + 2);
    float M = -INFINITY;
    for (int w = 0; w < kWarps; w++) M = fmaxf(M, sm[w]);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.f;
        for (int w = 0; w < kWarps; w++)
            if (sl[w] != 0.f) o += sacc[w][d] * __expf(sm[w] - M);
        out[d] = o;
    }
    if (threadIdx.x == 0) {
        float L = 0.f;
        for (int w = 0; w < kWarps; w++)
            if (sl[w] != 0.f) L += sl[w] * __expf(sm[w] - M);
        out[D] = M;
        out[D + 1] = L;
    }
}

template <int D>
__global__ void k_attn_combine(const float* __restrict__ part, int S, const float* __restrict__ qg, int qstride,
                               int gate_off, float* __restrict__ out, BQ8* __restrict__ q) {
    const int h = blockIdx.x, d = threadIdx.x;
    const float* p = part + (size_t)h * S * (D + 2);
    float M = -INFINITY;
    for (int s = 0; s < S; s++)
        if (p[s * (D + 2) + D + 1] != 0.f) M = fmaxf(M, p[s * (D + 2) + D]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < S; s++) {
        const float* ps = p + s * (D + 2);
        if (ps[D + 1] == 0.f) continue;
        const float f = __expf(ps[D] - M);
        L += ps[D + 1] * f;
        o += ps[d] * f;
    }
    o /= L;
    if (gate_off >= 0) o *= 1.f / (1.f + __expf(-qg[(size_t)h * qstride + gate_off + d]));
    out[(size_t)h * D + d] = o;
    if (q) quant_warp(o, q + (size_t)h * (D / 32) + (d >> 5), d & 31);  // the 8-bit copy for o_proj
}

float* g_attn_part = nullptr;
size_t g_attn_part_n = 0;

__global__ void k_weighted_sum(const float* __restrict__ y, int ldy, const float* __restrict__ w,
                               const int* __restrict__ first, int n, float* __restrict__ out, bool acc) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float s = 0.f;
    for (int i = first[t]; i < first[t + 1]; i++) s += w[i] * y[(size_t)i * ldy + j];
    float* o = out + (size_t)t * n + j;
    *o = acc ? *o + s : s;
}

unsigned nblk(size_t n, int b) { return (unsigned)((n + b - 1) / b); }

// One block per token, one thread per expert (E <= 1024).
// ---- Qwen3.5-style blocks: per-head q/k RMSNorm with partial rotary, causal conv, Gated DeltaNet

// grid (T, nh + kvh), D threads. Per head: optional RMSNorm over D (weights qn / kn), then
// rotate-half RoPE over the first `rot` dims; q in place, k (and v) appended to the f16 cache.
// cs/sn: T x rot/2. q at qg + t*qw + h*qstride; k, v at k/v + t*ldk + kh*D.
__global__ void k_norm_rope_kv(float* qg, int qw, int qstride, int nh, float* k, const float* v, int ldk, int kvh, int D,
                               int rot, const float* qn, const float* kn, float eps, int pos, const float* cs,
                               const float* sn, __half* kc, __half* vc, int layer, int ctx, const StepParams* dp) {
    extern __shared__ float xs[];  // D
    __shared__ float part[32];
    if (dp) pos = dp->pos;
    const int t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x, half = rot / 2;
    const bool isk = hh >= nh;
    const int kh = hh - nh;
    float* p = isk ? k + (size_t)t * ldk + (size_t)kh * D : qg + (size_t)t * qw + (size_t)hh * qstride;
    const float* nw = isk ? kn : qn;
    float x = p[i];
    if (nw) {
        float s = warp_sum(x * x);
        if ((i & 31) == 0) part[i >> 5] = s;
        __syncthreads();
        if (i < 32) {
            float a = i < (blockDim.x >> 5) ? part[i] : 0.f;
            a = warp_sum(a);
            if (i == 0) part[0] = a;
        }
        __syncthreads();
        x = nw[i] * (x * rsqrtf(part[0] / D + eps));
    }
    xs[i] = x;
    __syncthreads();
    float r = x;
    if (i < rot) {
        const int j = i < half ? i : i - half;
        const float c = cs[t * half + j], s = sn[t * half + j];
        r = i < half ? x * c - xs[i + half] * s : x * c + xs[i - half] * s;
    }
    p[i] = r;
    if (isk) {
        const size_t off = (((size_t)layer * kvh + kh) * ctx + (pos + t)) * D;
        kc[off + i] = __float2half_rn(r);
        vc[off + i] = __float2half_rn(v[(size_t)t * ldk + (size_t)kh * D + i]);
    }
}

// Depthwise causal conv (kernel KC) + SiLU, one thread per channel, T tokens in order.
// state: per channel the last KC-1 inputs (updated). in: T rows of ldin; out: T rows of C.
__global__ void k_conv_silu(const float* __restrict__ in, int ldin, int C, int T, int KC, const float* __restrict__ w,
                            float* __restrict__ state, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float win[16];  // KC <= 16
    for (int j = 0; j < KC - 1; j++) win[j] = state[(size_t)c * (KC - 1) + j];
    float wc[16];
    for (int j = 0; j < KC; j++) wc[j] = w[(size_t)c * KC + j];
    for (int t = 0; t < T; t++) {
        win[KC - 1] = in[(size_t)t * ldin + c];
        float s = 0.f;
        for (int j = 0; j < KC; j++) s += wc[j] * win[j];
        out[(size_t)t * C + c] = s / (1.f + expf(-s));
        for (int j = 0; j < KC - 1; j++) win[j] = win[j + 1];
    }
    for (int j = 0; j < KC - 1; j++) state[(size_t)c * (KC - 1) + j] = win[j];
}

__device__ __forceinline__ float block_sum(float v, float* part) {  // all threads get the sum
    v = warp_sum(v);
    __syncthreads();  // part may still be read from a previous call
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float a = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) a += part[i];  // fixed order
    return a;
}

// Gated delta rule, one block per value head (DV threads, one value column each; the head's
// DK x DV state lives in registers, column j in thread j). Per token, as the reference:
//   q, k = l2norm(q), l2norm(k); q /= sqrt(DK); beta = sigmoid(b); decay = exp(A softplus(a + dt))
//   S *= decay; d = (v - S^T k) beta; S += k d^T; o = S^T q
// then the gated RMSNorm o = w * norm(o) * silu(z), optional 8-bit copy for the out matvec.
template <int DK>
__global__ void k_gated_delta(const float* __restrict__ cv, int ldc, int nk, int nv, const float* __restrict__ zab,
                              int ldz, const float* __restrict__ A, const float* __restrict__ dtb,
                              const float* __restrict__ nw, float eps, float* __restrict__ S, int T,
                              float* __restrict__ out, BQ8* __restrict__ q) {
    __shared__ float qs[DK], ks[DK], part[32];
    const int hv = blockIdx.x, j = threadIdx.x, DV = blockDim.x, kh = hv / (nv / nk);
    float s[DK];
    float* Sh = S + (size_t)hv * DK * DV;
#pragma unroll
    for (int i = 0; i < DK; i++) s[i] = Sh[(size_t)i * DV + j];
    for (int t = 0; t < T; t++) {
        const float* row = cv + (size_t)t * ldc;
        float qq = 0.f, kk = 0.f;
        for (int i = j; i < DK; i += DV) {
            const float a = row[(size_t)kh * DK + i], b = row[(size_t)nk * DK + (size_t)kh * DK + i];
            qs[i] = a;
            ks[i] = b;
            qq += a * a;
            kk += b * b;
        }
        qq = block_sum(qq, part);
        kk = block_sum(kk, part);
        const float rq = rsqrtf(qq + 1e-6f) * rsqrtf((float)DK), rk = rsqrtf(kk + 1e-6f);
        const float* z = zab + (size_t)t * ldz;
        const float beta = 1.f / (1.f + expf(-z[(size_t)nv * DV + hv]));
        const float x = z[(size_t)nv * DV + nv + hv] + dtb[hv];
        const float decay = expf(A[hv] * (x > 20.f ? x : log1pf(expf(x))));
        const float vj = row[(size_t)2 * nk * DK + (size_t)hv * DV + j];
        float kv = 0.f;
#pragma unroll
        for (int i = 0; i < DK; i++) {
            s[i] *= decay;
            kv += s[i] * (ks[i] * rk);
        }
        const float d = (vj - kv) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < DK; i++) {
            s[i] += (ks[i] * rk) * d;
            o += s[i] * (qs[i] * rq);
        }
        const float ss = block_sum(o * o, part);
        const float zz = z[(size_t)hv * DV + j];
        const float y = nw[j] * (o * rsqrtf(ss / DV + eps)) * (zz / (1.f + expf(-zz)));
        float* orow = out + (size_t)t * nv * DV;
        orow[(size_t)hv * DV + j] = y;
        if (q) quant_warp(y, q + ((size_t)t * nv * DV + (size_t)hv * DV + j) / 32, j & 31);
        __syncthreads();  // qs/ks reused by the next token
    }
#pragma unroll
    for (int i = 0; i < DK; i++) Sh[(size_t)i * DV + j] = s[i];
}

// y[t][i] += sigmoid(g[t*ldg]) * x[t][i]
__global__ void k_add_gated(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ g, int ldg,
                            int n) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = 1.f / (1.f + expf(-g[(size_t)t * ldg]));
    y[(size_t)t * n + i] += a * x[(size_t)t * n + i];
}

struct RoutePub {  // where k_moe_route also writes for the host (host-mapped), or flag == nullptr
    int* ids = nullptr;
    float* w = nullptr;
    float* x = nullptr;
    const float* xsrc = nullptr;
    int xn = 0;
    uint32_t* flag = nullptr;
    uint32_t* count = nullptr;  // device: blocks done, for the last one to raise the flag
    uint32_t v = 0;
};

// softmax: score = logit (no bias), weights softmax over the K chosen (= the full softmax
// renormalised over them); else score = sigmoid(logit), selection by score + bias.
__global__ void k_moe_route(const float* __restrict__ logits, int ld, int softmax, const float* __restrict__ bias, int E,
                            int K, int n_group, int topk_group, int norm, float scale, int* __restrict__ ids,
                            float* __restrict__ w, RoutePub pub, const StepParams* dp) {
    extern __shared__ float sh[];
    float* s = sh;           // E: sigmoid
    float* choice = sh + E;  // E: selection score
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int sel[64];
    __shared__ unsigned char taken[1024];
    const int t = blockIdx.x, e = threadIdx.x;
    if (e < 1024) taken[e] = 0;
    if (e < E) {
        const float l = logits[(size_t)t * ld + e];
        const float v = softmax ? l : 1.0f / (1.0f + expf(-l));
        s[e] = v;
        choice[e] = softmax ? v : v + bias[e];
    }
    __syncthreads();
    if (n_group > 1 && e == 0) {  // few groups: serial, same order as the CPU
        const int per = E / n_group;
        float gsum[64];
        bool keep[64];
        for (int g = 0; g < n_group; g++) {
            float a = -INFINITY, b = -INFINITY;
            for (int i = g * per; i < (g + 1) * per; i++) {
                if (choice[i] > a) { b = a; a = choice[i]; } else if (choice[i] > b) b = choice[i];
            }
            gsum[g] = a + b;
            keep[g] = false;
        }
        for (int r = 0; r < topk_group; r++) {
            int best = -1;
            for (int g = 0; g < n_group; g++)
                if (!keep[g] && (best < 0 || gsum[g] > gsum[best])) best = g;
            keep[best] = true;
        }
        for (int g = 0; g < n_group; g++)
            if (!keep[g])
                for (int i = g * per; i < (g + 1) * per; i++) choice[i] = -INFINITY;
    }
    __syncthreads();
    const int lane = e & 31, warp = e >> 5, nw = (blockDim.x + 31) >> 5;
    for (int k = 0; k < K; k++) {  // K rounds of arg-max (ties: lower id)
        const bool ok = e < E && !taken[e];
        float v = ok ? choice[e] : -INFINITY;
        int id = ok ? e : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, id, o);
            if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
        }
        if (lane == 0) { bv[warp] = v; bi[warp] = id; }
        __syncthreads();
        if (e == 0) {
            float bvv = bv[0];
            int bid = bi[0];
            for (int i = 1; i < nw; i++)
                if (bv[i] > bvv || (bv[i] == bvv && bi[i] < bid)) { bvv = bv[i]; bid = bi[i]; }
            sel[k] = bid;
            taken[bid] = 1;
        }
        __syncthreads();
    }
    if (e == 0) {
        for (int i = 1; i < K; i++) {  // ascending id: fixed combine order
            const int x = sel[i];
            int j = i - 1;
            while (j >= 0 && sel[j] > x) { sel[j + 1] = sel[j]; j--; }
            sel[j + 1] = x;
        }
        float mx = -INFINITY;
        if (softmax)
            for (int k = 0; k < K; k++) mx = fmaxf(mx, s[sel[k]]);
        float sum = 0.f;
        for (int k = 0; k < K; k++) sum += softmax ? expf(s[sel[k]] - mx) : s[sel[k]];
        for (int k = 0; k < K; k++) {
            float v = softmax ? expf(s[sel[k]] - mx) : s[sel[k]];
            if (softmax || norm) v /= (sum + (softmax ? 0.f : 1e-20f));
            ids[(size_t)t * K + k] = sel[k];
            w[(size_t)t * K + k] = v * scale;
            if (pub.flag) {
                pub.ids[(size_t)t * K + k] = sel[k];
                pub.w[(size_t)t * K + k] = v * scale;
            }
        }
    }
    if (!pub.flag) return;
    for (int i = e; i < pub.xn; i += blockDim.x) pub.x[(size_t)t * pub.xn + i] = pub.xsrc[(size_t)t * pub.xn + i];
    __threadfence_system();  // this block's writes reach the host before the flag
    __syncthreads();
    if (e == 0) {
        const uint32_t done = atomicAdd(pub.count, 1u) + 1;
        if (done == gridDim.x) {  // the last block: everything is out
            *pub.count = 0;
            __threadfence_system();
            *(volatile uint32_t*)pub.flag = dp ? dp->seq : pub.v;
            __threadfence_system();
        }
    }
}

// out[t][j] += sum over k (ascending) of resident experts: w * y
__global__ void k_moe_combine(const float* __restrict__ y, const float* __restrict__ w, const int* __restrict__ ids,
                              const void* const* __restrict__ tab, int base, int K, int n, float* __restrict__ out) {
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float s = 0.f;
    for (int k = 0; k < K; k++) {
        const int i = t * K + k;
        if (tab[base + ids[i]]) s += w[i] * y[(size_t)i * n + j];
    }
    out[(size_t)t * n + j] += s;
}

__global__ void k_signal(uint32_t* flag, uint32_t v, const StepParams* dp) {
    if (dp) v = dp->seq;
    __threadfence_system();
    *(volatile uint32_t*)flag = v;
    __threadfence_system();
}

struct Combine {  // the GPU experts' weighted sum, added first (tab == nullptr: none)
    const float* ey = nullptr;
    const float* w = nullptr;
    const int* ids = nullptr;
    const void* const* tab = nullptr;
    int base = 0, K = 0, hd = 0;
};

__global__ void k_wait_add(const uint32_t* flag, uint32_t v, const uint32_t* skip, const float* src, float* y,
                           size_t n, const StepParams* dp, Combine cb) {
    __shared__ int go;
    if (dp) v = dp->seq;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
    if (cb.tab && i < n) {  // fixed order: ascending k over resident experts
        const int t = (int)(i / cb.hd), j = (int)(i % cb.hd);
        for (int k = 0; k < cb.K; k++) {
            const int a = t * cb.K + k;
            if (cb.tab[cb.base + cb.ids[a]]) acc += cb.w[a] * cb.ey[(size_t)a * cb.hd + j];
        }
    }
    if (threadIdx.x == 0) {
        while (*(volatile const uint32_t*)flag != v) __nanosleep(200);
        __threadfence_system();
        go = *(volatile const uint32_t*)skip == 0;
    }
    __syncthreads();
    if (i >= n) return;
    float o = y[i] + acc;
    if (go) o += ((volatile const float*)src)[i];
    y[i] = o;
}

}  // namespace

// ------------------------------------------------------------------ device and memory

Info init(int device) {
    Info info;
    info.api = "cuda";
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n == 0) {
        info.error = e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA device";
        cudaGetLastError();
        return info;
    }
    if (device >= n) { info.error = "no such device"; return info; }
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, device));
    // Spin while waiting: the host waits ~50 times per token for results that take tens of
    // microseconds, and a sleeping wait adds more than that.
    cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    cudaGetLastError();
    e = cudaSetDevice(device);
    if (e != cudaSuccess) { info.error = cudaGetErrorString(e); return info; }
    CK(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&g_side, cudaStreamNonBlocking));
    CK(cudaMalloc(&g_dp, sizeof(StepParams)));
    CK(cudaHostAlloc(&g_hp, sizeof(StepParams), cudaHostAllocDefault));
    g_dev = device;
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    info.ok = true;
    info.name = p.name;
    info.cc_major = p.major;
    info.cc_minor = p.minor;
    info.vram_total = (double)tot;
    info.vram_free = (double)fr;
    g_ok = true;
    return info;
}

bool available() { return g_ok; }
const char* api() { return "cuda"; }

double vram_free() {
    size_t fr = 0, tot = 0;
    if (!g_ok || cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0;
    return (double)fr;
}
double vram_used_by_us() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_used;
}

void* alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes ? bytes : 1) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    g_allocs[p] = bytes;
    g_used += (double)bytes;
    return p;
}
void free(void* p) {
    if (!p) return;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_allocs.find(p);
        if (it != g_allocs.end()) { g_used -= (double)it->second; g_allocs.erase(it); }
    }
    cudaFree(p);
}
void* host_alloc(size_t bytes) {
    void* p = nullptr;
    CK(cudaHostAlloc(&p, bytes ? bytes : 1, cudaHostAllocDefault));
    return p;
}
void host_free(void* p) { if (p) cudaFreeHost(p); }
void* host_alloc_mapped(size_t bytes) {
    void* p = nullptr;
    CK(cudaHostAlloc(&p, bytes ? bytes : 1, cudaHostAllocMapped));
    void* d = nullptr;
    CK(cudaHostGetDevicePointer(&d, p, 0));
    if (d != p) die("cuda: mapped host memory has a different device address (no unified addressing)");
    return p;
}

void upload(void* dst, const void* src, size_t bytes) { CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); }
void h2d(void* dst, const void* src, size_t bytes) {
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_stream));
}
void d2h(void* dst, const void* src, size_t bytes) {
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_stream));
}
void memset0(void* dst, size_t bytes) { CK(cudaMemsetAsync(dst, 0, bytes, g_stream)); }

struct Event { cudaEvent_t e; };
Event* event_create() {
    Event* ev = new Event;
    CK(cudaEventCreateWithFlags(&ev->e, cudaEventDisableTiming));
    return ev;
}
void event_destroy(Event* ev) {
    if (!ev) return;
    cudaEventDestroy(ev->e);
    delete ev;
}
void record(Event* ev) { CK(cudaEventRecord(ev->e, g_stream)); }
void wait(Event* ev) {
    CK(cudaEventSynchronize(ev->e));
    if (g_prof) {  // operations queued before ev are done; later ones may still run
        std::vector<Pending> done, keep;
        for (const Pending& p : g_pend) (cudaEventQuery(p.b) == cudaSuccess ? done : keep).push_back(p);
        cudaGetLastError();  // clear cudaErrorNotReady from the queries
        g_pend.swap(done);
        resolve();
        g_pend.swap(keep);
    }
}
void sync() {
    if (!g_ok) return;
    CK(cudaStreamSynchronize(g_stream));
    if (g_prof) resolve();
}
void flush() {
    if (!g_ok || g_capturing) return;
    cudaStreamQuery(g_stream);  // submits the WDDM batch; "not ready" is the expected answer
    cudaGetLastError();
}
void upload_side(void* dst, const void* src, size_t bytes, Event* after, Event* done) {
    cudaSetDevice(g_dev);  // the calling thread may be new to the device
    if (after) CK(cudaStreamWaitEvent(g_side, after->e, 0));
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_side));
    if (done) CK(cudaEventRecord(done->e, g_side));
    cudaStreamQuery(g_side);  // submit now (WDDM)
    cudaGetLastError();
}
bool query(Event* ev) {
    const cudaError_t e = cudaEventQuery(ev->e);
    if (e == cudaSuccess) return true;
    cudaGetLastError();
    if (e != cudaErrorNotReady) die("cuda: %s", cudaGetErrorString(e));
    return false;
}
void sync_side() {
    if (g_ok && g_side) cudaStreamSynchronize(g_side);
}
void profile(bool on) {
    g_prof = on && g_ok;
    // Events are made up front: creating one while queued work runs can stall (see q8_scratch).
    while (g_prof && g_evpool.size() < 65536) {
        cudaEvent_t e;
        CK(cudaEventCreate(&e));
        g_evpool.push_back(e);
    }
}
bool profiling() { return g_prof; }
void label(const char* l) { g_label = l ? l : ""; }

// ------------------------------------------------------------------ operations

void rmsnorm(const float* x, const float* w, float* y, int T, int n, float eps, void* q) {
    Prof pr("rmsnorm", 8.0 * T * n);
    if (q && n % 32) die("gpu rmsnorm: %d not a multiple of 32", n);
    k_rmsnorm<<<T, 256, 0, g_stream>>>(x, w, y, n, eps, (BQ8*)q);
    CKL();
}

// ---- matrix-vector products with 8-bit activations (the decode path)
//
// x is quantized to blocks of 32 int8 with one f32 scale (as the CPU path does), and each
// weight block is dotted with dp4a: 4 multiply-adds per instruction, 1 byte of x per weight
// instead of 4. TPR threads share a row (a fixed-order reduction: deterministic).

// Rows r < nrows of X (r*ldx) to Q[r*nb + b]; one warp per 32-block.
__global__ void k_quant_q8(const float* __restrict__ X, int ldx, int nb, BQ8* __restrict__ Q) {
    const int r = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float v = X[(size_t)r * ldx + b * 32 + lane];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a / 127.f, id = a > 0.f ? 127.f / a : 0.f;
    BQ8* q = Q + (size_t)r * nb + b;
    ((int8_t*)q->qs)[lane] = (int8_t)__float2int_rn(v * id);
    if (lane == 0) q->d = d;
}

__device__ __forceinline__ int ld_int_b2(const uint8_t* p) {  // 2-byte aligned 32-bit load
    const uint16_t* h = (const uint16_t*)p;
    return (int)h[0] | ((int)h[1] << 16);
}

// Weights of item i: Wp[i], or (table) tab[base + ids[i]] + woff (nullptr: skipped), or W0.
// x row of item i: xrow[i], or i / xdiv (xdiv 0: row 0).
struct MvArgs {
    const void* const* Wp = nullptr;
    const uint8_t* W0 = nullptr;
    const void* const* tab = nullptr;
    const int* ids = nullptr;
    int base = 0;
    size_t woff = 0;
    const int* xrow = nullptr;
    int xdiv = 0;
};

template <int DT, int TPR>
__global__ void k_mmvq(MvArgs A, size_t rb, int rows, int nb, const BQ8* __restrict__ Q, float* __restrict__ Y,
                       int ldy, int acc) {
    constexpr int RPB = 128 / TPR, NW = TPR / 32;
    const int item = blockIdx.y;
    const uint8_t* W;
    if (A.tab) {
        W = (const uint8_t*)A.tab[A.base + A.ids[item]];
        if (!W) return;  // uniform over the block
        W += A.woff;
    } else {
        W = A.Wp ? (const uint8_t*)A.Wp[item] : A.W0;
    }
    const int xr = A.xrow ? A.xrow[item] : (A.xdiv ? item / A.xdiv : 0);
    const BQ8* xq = Q + (size_t)xr * nb;
    float* y = Y + (size_t)item * ldy;
    const int rl = threadIdx.x / TPR, lr = threadIdx.x % TPR;
    const int r = blockIdx.x * RPB + rl;
    float s = 0.f;
    if (r < rows) {
        const uint8_t* w = W + (size_t)r * rb;
        if (DT == (int)DType::Q4_0) {  // 2 tasks per block: ints {0,1}+{4,5} or {2,3}+{6,7} of x
#pragma unroll 2
            for (int task = lr; task < nb * 2; task += TPR) {
                const int ib = task >> 1, i0 = (task & 1) * 2;
                const uint8_t* blk = w + (size_t)ib * 18;
                const int v0 = ld_int_b2(blk + 2 + 4 * i0), v1 = ld_int_b2(blk + 6 + 4 * i0);
                const BQ8* xb = xq + ib;
                const int u0 = xb->qs[i0], u1 = xb->qs[i0 + 1], h0 = xb->qs[i0 + 4], h1 = xb->qs[i0 + 5];
                int si = __dp4a(v0 & 0x0F0F0F0F, u0, 0);
                si = __dp4a(v1 & 0x0F0F0F0F, u1, si);
                si = __dp4a((v0 >> 4) & 0x0F0F0F0F, h0, si);
                si = __dp4a((v1 >> 4) & 0x0F0F0F0F, h1, si);
                int sx = __dp4a(0x01010101, u0, 0);
                sx = __dp4a(0x01010101, u1, sx);
                sx = __dp4a(0x01010101, h0, sx);
                sx = __dp4a(0x01010101, h1, sx);
                s += half_at(blk) * xb->d * (float)(si - 8 * sx);
            }
        } else {  // Q8_0: 4 tasks per block, 2 ints each
#pragma unroll 2
            for (int task = lr; task < nb * 4; task += TPR) {
                const int ib = task >> 2, i0 = (task & 3) * 2;
                const uint8_t* blk = w + (size_t)ib * 34;
                const BQ8* xb = xq + ib;
                int si = __dp4a(ld_int_b2(blk + 2 + 4 * i0), xb->qs[i0], 0);
                si = __dp4a(ld_int_b2(blk + 6 + 4 * i0), xb->qs[i0 + 1], si);
                s += half_at(blk) * xb->d * (float)si;
            }
        }
    }
    s = warp_sum(s);
    if (NW > 1) {
        __shared__ float part[4];
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
        __syncthreads();
        if (lr == 0) {
            s = 0.f;
            for (int i = 0; i < NW; i++) s += part[rl * NW + i];
        }
    }
    if (lr == 0 && r < rows) y[r] = acc ? y[r] + s : s;
}

static BQ8* g_q8 = nullptr;
static uint32_t* g_route_count = nullptr;  // moe_route: blocks done, for the last to raise the flag
static size_t g_q8_n = 0;
static BQ8* q8_scratch(size_t nblocks) {
    // Allocating while queued work runs can stall until the GPU idles (WDDM), and a step's
    // work waits on the host: reserve_scratch() sizes this up front.
    if (nblocks > g_q8_n) die("gpu: activation scratch not reserved (%zu > %zu blocks)", nblocks, g_q8_n);
    return g_q8;
}

static void quant_q8(const float* X, int ldx, int nrows, int cols, BQ8* Q) {
    Prof pr("quant_q8", 0);
    const int nb = cols / 32;
    k_quant_q8<<<dim3(nblk(nb, 8), nrows), 256, 0, g_stream>>>(X, ldx, nb, Q);
    CKL();
}

template <int DT>
static void mmvq_a(const MvArgs& A, size_t rb, int rows, int cols, const BQ8* Q, int n, float* Y, int ldy, bool acc) {
    static const int tpt = getenv("ELSERV_GPU_MMVQ_TPT") ? atoi(getenv("ELSERV_GPU_MMVQ_TPT")) : 1;  // tasks per thread
    const int nb = cols / 32, tasks = nb * (DT == (int)DType::Q4_0 ? 2 : 4) / tpt;
    const int tpr = tasks >= 128 ? 128 : tasks >= 64 ? 64 : 32;
    const dim3 grid(nblk(rows, 128 / tpr), n);
    if (tpr == 128) k_mmvq<DT, 128><<<grid, 128, 0, g_stream>>>(A, rb, rows, nb, Q, Y, ldy, acc);
    else if (tpr == 64) k_mmvq<DT, 64><<<grid, 128, 0, g_stream>>>(A, rb, rows, nb, Q, Y, ldy, acc);
    else k_mmvq<DT, 32><<<grid, 128, 0, g_stream>>>(A, rb, rows, nb, Q, Y, ldy, acc);
    CKL();
}
template <int DT>
static void mmvq(const void* const* Wp, const void* W0, size_t rb, int rows, int cols, const BQ8* Q, const int* xrow,
                 int n, float* Y, int ldy, bool acc) {
    MvArgs A;
    A.Wp = Wp;
    A.W0 = (const uint8_t*)W0;
    A.xrow = xrow;
    mmvq_a<DT>(A, rb, rows, cols, Q, n, Y, ldy, acc);
}

static bool g_mmvq_on = getenv("ELSERV_GPU_F32_ACT") == nullptr;  // diagnostics: f32 activations instead

template <int DT>
static void matvec_t(const void* W, int rows, int cols, const float* X, int ldx, int T, float* Y, int ldy, bool acc) {
    if (T == 1 && DT != (int)DType::F32 && g_mmvq_on) {
        BQ8* Q = q8_scratch(cols / 32);
        quant_q8(X, ldx, 1, cols, Q);
        Prof pr("matvec", (double)rows * rbytes((DType)DT, cols));
        mmvq<DT>(nullptr, W, rbytes((DType)DT, cols), rows, cols, Q, nullptr, 1, Y, ldy, acc);
        return;
    }
    const size_t rb = rbytes((DType)DT, cols);
    Prof pr(T == 1 ? "matvec" : "matvecT", (double)rows * rb);
    if (T == 1) {
        const int rpw = rows >= 8192 ? 4 : 1;
        k_matvec1<DT><<<nblk(rows, kWarps * rpw), 32 * kWarps, cols * sizeof(float), g_stream>>>(
            (const uint8_t*)W, rb, rows, cols, X, Y, rpw, acc);
    } else {
        k_matvecT<DT><<<nblk(rows, kWarps), 32 * kWarps, 0, g_stream>>>((const uint8_t*)W, rb, rows, cols, X, ldx, T,
                                                                          Y, ldy, acc);
    }
    CKL();
}

void matvec(DType t, const void* W, int rows, int cols, const float* X, int ldx, int T, float* Y, int ldy,
            bool accumulate) {
    if (cols % 32) die("gpu matvec: cols %d not a multiple of 32", cols);
    if (cols * sizeof(float) > 48 * 1024 && T == 1) die("gpu matvec: %d columns exceed shared memory", cols);
    switch (t) {
        case DType::Q8_0: matvec_t<(int)DType::Q8_0>(W, rows, cols, X, ldx, T, Y, ldy, accumulate); break;
        case DType::Q4_0: matvec_t<(int)DType::Q4_0>(W, rows, cols, X, ldx, T, Y, ldy, accumulate); break;
        case DType::F32: matvec_t<(int)DType::F32>(W, rows, cols, X, ldx, T, Y, ldy, accumulate); break;
        default: die("gpu matvec: weight type %s not supported", dtype_name(t));
    }
}

void matvec_q(DType t, const void* W, int rows, int cols, const void* Q, float* Y, bool accumulate) {
    if (t != DType::Q4_0 && t != DType::Q8_0) die("gpu matvec_q: weight type %s unsupported", dtype_name(t));
    const size_t rb = rbytes(t, cols);
    Prof pr("matvec", (double)rows * rb);
    if (t == DType::Q4_0) mmvq<(int)DType::Q4_0>(nullptr, W, rb, rows, cols, (const BQ8*)Q, nullptr, 1, Y, 0, accumulate);
    else mmvq<(int)DType::Q8_0>(nullptr, W, rb, rows, cols, (const BQ8*)Q, nullptr, 1, Y, 0, accumulate);
}

void matvec_batched(DType t, const void* const* W, int rows, int cols, const float* X, int ldx, int nx,
                    const int* xrow, int n, float* Y, int ldy) {
    if (n <= 0) return;
    const size_t rb = rbytes(t, cols);
    if ((t == DType::Q4_0 || t == DType::Q8_0) && g_mmvq_on) {
        BQ8* Q = q8_scratch((size_t)nx * (cols / 32));
        quant_q8(X, ldx, nx, cols, Q);
        Prof pr("matvec_batched", (double)n * rows * rb);
        if (t == DType::Q4_0) mmvq<(int)DType::Q4_0>(W, nullptr, rb, rows, cols, Q, xrow, n, Y, ldy, false);
        else mmvq<(int)DType::Q8_0>(W, nullptr, rb, rows, cols, Q, xrow, n, Y, ldy, false);
        return;
    }
    Prof pr("matvec_batched", (double)n * rows * rb);
    const int rpw = 1;
    const dim3 grid(nblk(rows, kWarps * rpw), n);
    const size_t sh = cols * sizeof(float);
    switch (t) {
        case DType::Q8_0:
            k_matvec_batched<(int)DType::Q8_0><<<grid, 32 * kWarps, sh, g_stream>>>(W, rb, rows, cols, X, ldx, xrow, Y, ldy, rpw);
            break;
        case DType::Q4_0:
            k_matvec_batched<(int)DType::Q4_0><<<grid, 32 * kWarps, sh, g_stream>>>(W, rb, rows, cols, X, ldx, xrow, Y, ldy, rpw);
            break;
        case DType::F32:
            k_matvec_batched<(int)DType::F32><<<grid, 32 * kWarps, sh, g_stream>>>(W, rb, rows, cols, X, ldx, xrow, Y, ldy, rpw);
            break;
        default: die("gpu matvec_batched: weight type %s not supported", dtype_name(t));
    }
    CKL();
}

void silu_mul(const float* g, const float* u, int ldg, float* h, int m, int n, void* q) {
    Prof pr("silu_mul", 12.0 * m * n);
    if (q) {
        if (n % 32) die("gpu silu_mul: %d not a multiple of 32", n);
        k_silu_mul_q<<<dim3(nblk(n / 32, 8), m), 256, 0, g_stream>>>(g, u, ldg, h, n, (BQ8*)q);
    } else {
        k_silu_mul<<<nblk((size_t)m * n, 256), 256, 0, g_stream>>>(g, u, ldg, h, m, n);
    }
    CKL();
}

size_t q8_bytes(int rows, int cols) { return (size_t)rows * (cols / 32) * sizeof(BQ8); }

void add(float* y, const float* a, const float* b, size_t n) {
    Prof pr("add", (b ? 16.0 : 12.0) * n);
    k_add<<<nblk(n, 256), 256, 0, g_stream>>>(y, a, b, n);
    CKL();
}

void rope_kv(float* qg, int qw, int qstride, int nh, float* k, const float* v, int kvh, int D, int T, int pos,
             const float* cs, const float* sn, uint16_t* kc, uint16_t* vc, int layer, int ctx) {
    Prof pr("rope_kv", 0);
    k_rope_kv<<<dim3(T, nh + kvh), D / 2, 0, g_stream>>>(qg, qw, qstride, nh, k, v, kvh, D, pos, cs, sn, (__half*)kc,
                                                          (__half*)vc, layer, ctx, dpm());
    CKL();
}

void norm_rope_kv(float* qg, int qw, int qstride, int nh, float* k, const float* v, int ldk, int kvh, int D, int rot,
                  const float* qn, const float* kn, float eps, int T, int pos, const float* cs, const float* sn,
                  uint16_t* kc, uint16_t* vc, int layer, int ctx) {
    if (D % 32 || D > 1024 || rot > D || rot % 2) die("gpu norm_rope_kv: head_dim %d, rotary %d unsupported", D, rot);
    Prof pr("norm_rope_kv", 0);
    k_norm_rope_kv<<<dim3(T, nh + kvh), D, D * sizeof(float), g_stream>>>(qg, qw, qstride, nh, k, v, ldk, kvh, D, rot,
                                                                         qn, kn, eps, pos, cs, sn, (__half*)kc,
                                                                         (__half*)vc, layer, ctx, dpm());
    CKL();
}

void conv_silu(const float* in, int ldin, int C, int T, int KC, const float* w, float* state, float* out) {
    if (KC < 1 || KC > 16) die("gpu conv_silu: kernel %d unsupported", KC);
    Prof pr("conv", (double)C * KC * 4);
    k_conv_silu<<<nblk(C, 128), 128, 0, g_stream>>>(in, ldin, C, T, KC, w, state, out);
    CKL();
}

void gated_delta(const float* cv, int ldc, int nk, int nv, int dk, int dv, const float* zab, int ldz, const float* A,
                 const float* dtb, const float* nw, float eps, float* S, int T, float* out, void* q) {
    if (dv % 32 || dv > 1024 || nv % nk) die("gpu gated_delta: %d/%d heads of %d/%d unsupported", nk, nv, dk, dv);
    Prof pr("gated_delta", (double)nv * dk * dv * 8);
    switch (dk) {
        case 32: k_gated_delta<32><<<nv, dv, 0, g_stream>>>(cv, ldc, nk, nv, zab, ldz, A, dtb, nw, eps, S, T, out, (BQ8*)q); break;
        case 64: k_gated_delta<64><<<nv, dv, 0, g_stream>>>(cv, ldc, nk, nv, zab, ldz, A, dtb, nw, eps, S, T, out, (BQ8*)q); break;
        case 128: k_gated_delta<128><<<nv, dv, 0, g_stream>>>(cv, ldc, nk, nv, zab, ldz, A, dtb, nw, eps, S, T, out, (BQ8*)q); break;
        default: die("gpu gated_delta: key head dim %d not implemented (32, 64, 128)", dk);
    }
    CKL();
}

void add_gated(float* y, const float* x, const float* g, int ldg, int T, int n) {
    Prof pr("add_gated", 0);
    k_add_gated<<<dim3(nblk(n, 256), T), 256, 0, g_stream>>>(y, x, g, ldg, n);
    CKL();
}

void attention(const float* qg, int qw, int qstride, int gate_off, const uint16_t* kc, const uint16_t* vc, int layer,
               int ctx, int nh, int kvh, int D, int T, int pos, float* out, void* q) {
    Prof pr("attention", (double)T * kvh * (pos + (T + 1) / 2.0) * D * 4);
    const int n = pos + 1;
    static const int split_min = getenv("ELSERV_GPU_ATTN_SPLIT_MIN") ? atoi(getenv("ELSERV_GPU_ATTN_SPLIT_MIN")) : 512;
    const StepParams* dp = dpm();
    if (T == 1 && (n >= split_min || dp)) {
        // Split the positions so ~4 blocks per SM run (32 heads alone fill few SMs).
        static const int per_split = getenv("ELSERV_GPU_ATTN_CHUNK") ? atoi(getenv("ELSERV_GPU_ATTN_CHUNK")) : 256;
        const int S = dp ? 64 : std::min(64, std::max(2, (n + per_split - 1) / per_split));
        const int chunk = (n + S - 1) / S;
        const size_t need = (size_t)nh * S * (D + 2);
        if (need > g_attn_part_n) die("gpu attention: scratch not reserved (reserve_scratch)");
        const __half *k = (const __half*)kc, *v = (const __half*)vc;
        const dim3 grid(nh, S);
        switch (D) {
            case 64:
                k_attention_split<64><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qstride, k, v, layer, ctx, nh, kvh, n, chunk, g_attn_part, dp, per_split);
                k_attn_combine<64><<<nh, 64, 0, g_stream>>>(g_attn_part, S, qg, qstride, gate_off, out, (BQ8*)q);
                break;
            case 128:
                k_attention_split<128><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qstride, k, v, layer, ctx, nh, kvh, n, chunk, g_attn_part, dp, per_split);
                k_attn_combine<128><<<nh, 128, 0, g_stream>>>(g_attn_part, S, qg, qstride, gate_off, out, (BQ8*)q);
                break;
            case 256:
                k_attention_split<256><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qstride, k, v, layer, ctx, nh, kvh, n, chunk, g_attn_part, dp, per_split);
                k_attn_combine<256><<<nh, 256, 0, g_stream>>>(g_attn_part, S, qg, qstride, gate_off, out, (BQ8*)q);
                break;
            default: die("gpu attention: head_dim %d not implemented (64, 128, 256)", D);
        }
        CKL();
        return;
    }
    const dim3 grid(nh, T);
    const __half *k = (const __half*)kc, *v = (const __half*)vc;
    switch (D) {
        case 64: k_attention<64><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qw, qstride, gate_off, k, v, layer, ctx, nh, kvh, pos, out); break;
        case 128: k_attention<128><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qw, qstride, gate_off, k, v, layer, ctx, nh, kvh, pos, out); break;
        case 256: k_attention<256><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qw, qstride, gate_off, k, v, layer, ctx, nh, kvh, pos, out); break;
        default: die("gpu attention: head_dim %d not implemented (64, 128, 256)", D);
    }
    CKL();
    if (q) quant_q8(out, nh * D, T, nh * D, (BQ8*)q);
}

void weighted_sum(const float* y, int ldy, const float* w, const int* tok_first, int T, int n, float* out,
                  bool accumulate) {
    Prof pr("weighted_sum", 0);
    k_weighted_sum<<<dim3(nblk(n, 256), T), 256, 0, g_stream>>>(y, ldy, w, tok_first, n, out, accumulate);
    CKL();
}

void reserve_scratch(size_t act_values, int heads, int head_dim) {
    if (!g_route_count) {
        CK(cudaMalloc(&g_route_count, sizeof(uint32_t)));
        CK(cudaMemset(g_route_count, 0, sizeof(uint32_t)));
    }
    const size_t nb = act_values / 32 + 64;
    if (nb > g_q8_n) {
        if (g_q8) cudaFree(g_q8);
        CK(cudaMalloc(&g_q8, nb * sizeof(BQ8)));
        g_q8_n = nb;
    }
    const size_t na = (size_t)heads * 64 * (head_dim + 2);
    if (na > g_attn_part_n) {
        if (g_attn_part) cudaFree(g_attn_part);
        CK(cudaMalloc(&g_attn_part, na * sizeof(float)));
        g_attn_part_n = na;
    }
}
static void route_launch(const float* logits, int ld, int softmax, const float* bias, int T, int E, int K, int n_group,
                         int topk_group, bool norm, float scale, int* ids, float* w, const RoutePublish* pub);

void moe_route(const float* logits, const float* bias, int T, int E, int K, int n_group, int topk_group, bool norm,
               float scale, int* ids, float* w, const RoutePublish* pub) {
    route_launch(logits, E, 0, bias, T, E, K, n_group, topk_group, norm, scale, ids, w, pub);
}

void moe_route_softmax(const float* logits, int ld, int T, int E, int K, int* ids, float* w, const RoutePublish* pub) {
    route_launch(logits, ld, 1, nullptr, T, E, K, 1, 1, true, 1.f, ids, w, pub);
}

static void route_launch(const float* logits, int ld, int softmax, const float* bias, int T, int E, int K, int n_group,
                         int topk_group, bool norm, float scale, int* ids, float* w, const RoutePublish* pub) {
    if (E > 1024 || K > 64 || n_group > 64) die("gpu moe_route: %d experts, top %d, %d groups unsupported", E, K, n_group);
    Prof pr("moe_route", 0);
    const int th = std::max(128, (E + 31) / 32 * 32);
    RoutePub p;
    if (pub) {
        if (!g_route_count) die("gpu moe_route: publishing needs reserve_scratch first");
        p.ids = pub->ids;
        p.w = pub->w;
        p.x = pub->x;
        p.xsrc = pub->xsrc;
        p.xn = pub->xn;
        p.flag = pub->flag;
        p.v = pub->v;
        p.count = g_route_count;
    }
    k_moe_route<<<T, th, 2 * E * sizeof(float), g_stream>>>(logits, ld, softmax, bias, E, K, n_group, topk_group,
                                                         norm ? 1 : 0, scale, ids, w, p, dpm());
    CKL();
}

void moe_experts(DType t, const void* const* table, int base, const int* ids, const float* w, int T, int K,
                 const float* X, const void* Xq, int Hd, int MI, size_t gu_bytes, float* eg, float* eh, float* ey,
                 float* out) {
    // out == nullptr: leave ey for wait_combine_add
    if (t != DType::Q4_0 && t != DType::Q8_0) die("gpu moe_experts: expert type %s unsupported", dtype_name(t));
    const int A = T * K;
    const size_t rbh = rbytes(t, Hd), rbi = rbytes(t, MI);
    MvArgs a;
    a.tab = table;
    a.ids = ids;
    a.base = base;
    BQ8* Qs = q8_scratch((size_t)A * (MI / 32) + (size_t)T * (Hd / 32));
    {  // gate|up
        const BQ8* Q = (const BQ8*)Xq;
        if (!Q) {
            quant_q8(X, Hd, T, Hd, Qs + (size_t)A * (MI / 32));
            Q = Qs + (size_t)A * (MI / 32);
        }
        Prof pr("matvec_batched", 0);
        a.xdiv = K;
        if (t == DType::Q4_0) mmvq_a<(int)DType::Q4_0>(a, rbh, 2 * MI, Hd, Q, A, eg, 2 * MI, false);
        else mmvq_a<(int)DType::Q8_0>(a, rbh, 2 * MI, Hd, Q, A, eg, 2 * MI, false);
    }
    silu_mul(eg, eg + MI, 2 * MI, eh, A, MI, Qs);  // with the 8-bit copy for down
    {  // down
        const BQ8* Q = Qs;
        Prof pr("matvec_batched", 0);
        a.xdiv = 1;
        a.woff = gu_bytes;
        if (t == DType::Q4_0) mmvq_a<(int)DType::Q4_0>(a, rbi, Hd, MI, Q, A, ey, Hd, false);
        else mmvq_a<(int)DType::Q8_0>(a, rbi, Hd, MI, Q, A, ey, Hd, false);
    }
    if (!out) return;
    Prof pr("combine", 0);
    k_moe_combine<<<dim3(nblk(Hd, 256), T), 256, 0, g_stream>>>(ey, w, ids, table, base, K, Hd, out);
    CKL();
}

void signal(uint32_t* flag, uint32_t v) {
    k_signal<<<1, 1, 0, g_stream>>>(flag, v, dpm());
    CKL();
}
void wait_combine_add(const uint32_t* flag, uint32_t v, const uint32_t* skip, const float* src, float* y, int T,
                      int Hd, const float* ey, const float* w, const int* ids, int K, const void* const* table,
                      int base) {
    Prof pr("wait_add", 0);
    Combine cb;
    cb.ey = ey;
    cb.w = w;
    cb.ids = ids;
    cb.tab = table;
    cb.base = base;
    cb.K = K;
    cb.hd = Hd;
    const size_t n = (size_t)T * Hd;
    k_wait_add<<<nblk(n, 256), 256, 0, g_stream>>>(flag, v, skip, src, y, n, dpm(), cb);
    CKL();
}

void wait_add(const uint32_t* flag, uint32_t v, const uint32_t* skip, const float* src, float* y, size_t n) {
    Prof pr("wait_add", 0);
    k_wait_add<<<nblk(n, 256), 256, 0, g_stream>>>(flag, v, skip, src, y, n, dpm(), Combine{});
    CKL();
}

// ---- graphs

void set_step(int pos, uint32_t seq) {
    g_hp->pos = pos;
    g_hp->seq = seq;
    CK(cudaMemcpyAsync(g_dp, g_hp, sizeof(StepParams), cudaMemcpyHostToDevice, g_stream));
}

struct Graph {
    cudaGraphExec_t exec = nullptr;
};

void capture_begin() {
    if (g_prof) die("gpu: graph capture with profiling on");
    CK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal));
    g_capturing = true;
}
Graph* capture_end() {
    cudaGraph_t gr = nullptr;
    g_capturing = false;
    CK(cudaStreamEndCapture(g_stream, &gr));
    Graph* g = new Graph;
    CK(cudaGraphInstantiate(&g->exec, gr, 0));
    cudaGraphDestroy(gr);
    CK(cudaGraphUpload(g->exec, g_stream));  // device-side setup now, not in the first launch
    return g;
}
void graph_launch(Graph* g) { CK(cudaGraphLaunch(g->exec, g_stream)); }
void graph_destroy(Graph* g) {
    if (!g) return;
    cudaGraphExecDestroy(g->exec);
    delete g;
}

}  // namespace gpu
}  // namespace elserv
