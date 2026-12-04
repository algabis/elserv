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
bool g_ok = false;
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
    cudaEvent_t e;
    CK(cudaEventCreate(&e));
    return e;
}

struct Prof {
    bool on = false;
    Pending p{};
    Prof(const char* kernel, double bytes) {
        if (!g_prof) return;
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

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n,
                          float eps) {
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
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = w[i] * (xr[i] * r);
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
                          const float* cs, const float* sn, __half* kc, __half* vc, int layer, int ctx) {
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
                                  float* __restrict__ part) {
    constexpr int VPL = D / 32;
    __shared__ float sm[kWarps], sl[kWarps], sacc[kWarps][D];
    const int h = blockIdx.x, sidx = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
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
                               int gate_off, float* __restrict__ out) {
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
    if (!g_ok) return;
    cudaStreamQuery(g_stream);  // submits the WDDM batch; "not ready" is the expected answer
    cudaGetLastError();
}
void profile(bool on) { g_prof = on && g_ok; }
bool profiling() { return g_prof; }
void label(const char* l) { g_label = l ? l : ""; }

// ------------------------------------------------------------------ operations

void rmsnorm(const float* x, const float* w, float* y, int T, int n, float eps) {
    Prof pr("rmsnorm", 8.0 * T * n);
    k_rmsnorm<<<T, 256, 0, g_stream>>>(x, w, y, n, eps);
    CKL();
}

template <int DT>
static void matvec_t(const void* W, int rows, int cols, const float* X, int ldx, int T, float* Y, int ldy, bool acc) {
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

void matvec_batched(DType t, const void* const* W, int rows, int cols, const float* X, int ldx, const int* xrow,
                    int n, float* Y, int ldy) {
    if (n <= 0) return;
    const size_t rb = rbytes(t, cols);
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

void silu_mul(const float* g, const float* u, int ldg, float* h, int m, int n) {
    Prof pr("silu_mul", 12.0 * m * n);
    k_silu_mul<<<nblk((size_t)m * n, 256), 256, 0, g_stream>>>(g, u, ldg, h, m, n);
    CKL();
}

void add(float* y, const float* a, const float* b, size_t n) {
    Prof pr("add", (b ? 16.0 : 12.0) * n);
    k_add<<<nblk(n, 256), 256, 0, g_stream>>>(y, a, b, n);
    CKL();
}

void rope_kv(float* qg, int qw, int qstride, int nh, float* k, const float* v, int kvh, int D, int T, int pos,
             const float* cs, const float* sn, uint16_t* kc, uint16_t* vc, int layer, int ctx) {
    Prof pr("rope_kv", 0);
    k_rope_kv<<<dim3(T, nh + kvh), D / 2, 0, g_stream>>>(qg, qw, qstride, nh, k, v, kvh, D, pos, cs, sn, (__half*)kc,
                                                          (__half*)vc, layer, ctx);
    CKL();
}

void attention(const float* qg, int qw, int qstride, int gate_off, const uint16_t* kc, const uint16_t* vc, int layer,
               int ctx, int nh, int kvh, int D, int T, int pos, float* out) {
    Prof pr("attention", (double)T * kvh * (pos + (T + 1) / 2.0) * D * 4);
    const int n = pos + 1;
    static const int split_min = getenv("ELSERV_GPU_ATTN_SPLIT_MIN") ? atoi(getenv("ELSERV_GPU_ATTN_SPLIT_MIN")) : 512;
    if (T == 1 && n >= split_min) {
        // Split the positions so ~4 blocks per SM run (32 heads alone fill few SMs).
        const int S = std::min(64, std::max(2, n / 256));
        const int chunk = (n + S - 1) / S;
        const size_t need = (size_t)nh * S * (D + 2);
        if (need > g_attn_part_n) {
            if (g_attn_part) cudaFree(g_attn_part);
            CK(cudaMalloc(&g_attn_part, need * sizeof(float)));
            g_attn_part_n = need;
        }
        const __half *k = (const __half*)kc, *v = (const __half*)vc;
        const dim3 grid(nh, S);
        switch (D) {
            case 64:
                k_attention_split<64><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qstride, k, v, layer, ctx, nh, kvh, n, chunk, g_attn_part);
                k_attn_combine<64><<<nh, 64, 0, g_stream>>>(g_attn_part, S, qg, qstride, gate_off, out);
                break;
            case 128:
                k_attention_split<128><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qstride, k, v, layer, ctx, nh, kvh, n, chunk, g_attn_part);
                k_attn_combine<128><<<nh, 128, 0, g_stream>>>(g_attn_part, S, qg, qstride, gate_off, out);
                break;
            case 256:
                k_attention_split<256><<<grid, 32 * kWarps, 0, g_stream>>>(qg, qstride, k, v, layer, ctx, nh, kvh, n, chunk, g_attn_part);
                k_attn_combine<256><<<nh, 256, 0, g_stream>>>(g_attn_part, S, qg, qstride, gate_off, out);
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
}

void weighted_sum(const float* y, int ldy, const float* w, const int* tok_first, int T, int n, float* out,
                  bool accumulate) {
    Prof pr("weighted_sum", 0);
    k_weighted_sum<<<dim3(nblk(n, 256), T), 256, 0, g_stream>>>(y, ldy, w, tok_first, n, out, accumulate);
    CKL();
}

}  // namespace gpu
}  // namespace elserv
