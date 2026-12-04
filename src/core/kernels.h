// kernels.h - weight formats and the dot products everything else is built on.
//
// Weights are consumed in their packed form and never widened: a matrix-vector product
// is memory bound, so reading 4.5 bits per weight instead of 16 is the speed-up.
// Activations are quantized once per row to Q8 (block 32, float scale, plus the block's
// integer sum, which lets Q4 weights skip the per-element "-8" offset).
//
// Determinism contract: every output element is produced by exactly one call, with a
// fixed summation order. Thread count and memory budget therefore never change a bit
// of the result, only the build's instruction set does.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include "common.h"

namespace elserv {

constexpr int QK = 32;

enum class DType : uint8_t { F32, BF16, Q8_0, Q4_0 };

#pragma pack(push, 1)
struct BlockQ8_0 { uint16_t d; int8_t q[QK]; };       // 34 bytes
struct BlockQ4_0 { uint16_t d; uint8_t qs[QK / 2]; };  // 18 bytes; lo nibble = j, hi = j+16
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "q8_0 block");
static_assert(sizeof(BlockQ4_0) == 18, "q4_0 block");

struct BlockQ8a { float d; int32_t s; int8_t q[QK]; };  // activation block, 40 bytes

DType dtype_from_string(const std::string& s);
const char* dtype_name(DType t);
size_t row_bytes(DType t, int cols);
inline bool dtype_quantized(DType t) { return t == DType::Q8_0 || t == DType::Q4_0; }

// x[n] -> y[n/32]
void quantize_q8a(const float* x, BlockQ8a* y, int n);

// One weight row against one activation row. `xq` is used for quantized weights, `xf`
// for float weights; the caller supplies whichever the weight type needs.
float vec_dot(DType wt, const void* wrow, const float* xf, const BlockQ8a* xq, int n);

// Dequantize a row (embedding lookup, tests).
void dequant_row(DType wt, const void* wrow, float* y, int n);

// KV-cache helpers (f16 storage).
void f32_to_f16_row(const float* x, uint16_t* y, int n);
float dot_f16_f32(const uint16_t* a, const float* b, int n);
void axpy_f16(float* y, const uint16_t* x, float a, int n);  // y += a*x
float dot_f32(const float* a, const float* b, int n);
void axpy_f32(float* y, const float* x, float a, int n);

const char* kernel_isa();

// Software prefetch of a weight row a couple of rows ahead. Decode is DRAM-bandwidth
// bound, and a single core's hardware prefetcher leaves a lot on the table: measured
// +59% (q4_0) / +77% (q8_0) streaming throughput on a Xeon at distance 2.
inline void prefetch_row(const void* p, size_t bytes) {
    const char* c = (const char*)p;
    for (size_t o = 0; o < bytes; o += 64) ELSERV_PREFETCH(c + o);
}
constexpr int kPrefetchRows = 2;  // e.g. "avx2+vnni+f16c"

}  // namespace elserv
