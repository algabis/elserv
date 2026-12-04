// kernels.cpp - scalar reference + AVX2 (+AVX-VNNI, F16C) + NEON (+dotprod) paths.
#include "kernels.h"
#include <cmath>
#include "common.h"

namespace elserv {

DType dtype_from_string(const std::string& s) {
    if (s == "f32") return DType::F32;
    if (s == "bf16") return DType::BF16;
    if (s == "q8_0") return DType::Q8_0;
    if (s == "q4_0") return DType::Q4_0;
    die("unknown dtype '%s'", s.c_str());
}

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "f32";
        case DType::BF16: return "bf16";
        case DType::Q8_0: return "q8_0";
        case DType::Q4_0: return "q4_0";
    }
    return "?";
}

size_t row_bytes(DType t, int cols) {
    switch (t) {
        case DType::F32: return (size_t)cols * 4;
        case DType::BF16: return (size_t)cols * 2;
        case DType::Q8_0: return (size_t)cols / QK * sizeof(BlockQ8_0);
        case DType::Q4_0: return (size_t)cols / QK * sizeof(BlockQ4_0);
    }
    return 0;
}

const char* kernel_isa() {
#if defined(ELSERV_X86) && defined(__AVX2__)
#if defined(ELSERV_AVXVNNI) || defined(__AVX512VNNI__)
    return "avx2+fma+vnni";
#else
    return "avx2+fma";
#endif
#elif defined(ELSERV_NEON)
#if defined(__ARM_FEATURE_DOTPROD)
    return "neon+dotprod";
#else
    return "neon";
#endif
#else
    return "scalar";
#endif
}

static inline float h2f(uint16_t h) {
#if defined(ELSERV_F16C)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
#else
    return f16_to_f32(h);
#endif
}

// ------------------------------------------------------------------ activation quant

void quantize_q8a(const float* x, BlockQ8a* y, int n) {
    const int nb = n / QK;
    for (int b = 0; b < nb; b++) {
        const float* xb = x + b * QK;
#if defined(ELSERV_X86) && defined(__AVX2__)
        __m256 v[4];
        __m256 mx = _mm256_setzero_ps();
        const __m256 sgn = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < 4; i++) {
            v[i] = _mm256_loadu_ps(xb + 8 * i);
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(sgn, v[i]));
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        const float d = amax / 127.0f;
        const float id = d > 0 ? 1.0f / d : 0.0f;
        y[b].d = d;
        const __m256 vid = _mm256_set1_ps(id);
        __m256i q32[4];
        for (int i = 0; i < 4; i++)
            q32[i] = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v[i], vid),
                                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i s = _mm256_add_epi32(_mm256_add_epi32(q32[0], q32[1]), _mm256_add_epi32(q32[2], q32[3]));
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        s4 = _mm_hadd_epi32(s4, s4);
        s4 = _mm_hadd_epi32(s4, s4);
        y[b].s = _mm_cvtsi128_si32(s4);
        __m256i p01 = _mm256_packs_epi32(q32[0], q32[1]);
        __m256i p23 = _mm256_packs_epi32(q32[2], q32[3]);
        __m256i p = _mm256_packs_epi16(p01, p23);
        // packs works per 128-bit lane: undo the interleave.
        p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i*)y[b].q, p);
#else
        float amax = 0;
        for (int i = 0; i < QK; i++) amax = std::fmax(amax, std::fabs(xb[i]));
        const float d = amax / 127.0f;
        const float id = d > 0 ? 1.0f / d : 0.0f;
        y[b].d = d;
        int32_t s = 0;
        for (int i = 0; i < QK; i++) {
            int q = (int)std::nearbyint(xb[i] * id);
            y[b].q[i] = (int8_t)q;
            s += q;
        }
        y[b].s = s;
#endif
    }
}

// ------------------------------------------------------------------ helpers

#if defined(ELSERV_X86) && defined(__AVX2__)
static inline float hsum256(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}
// u8 x s8 -> 8 x int32 partial sums
static inline __m256i dot_u8s8(__m256i u, __m256i s) {
#if defined(ELSERV_AVXVNNI)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}
#endif

// ------------------------------------------------------------------ q8_0 x q8a

static float dot_q8_0(const BlockQ8_0* w, const BlockQ8a* x, int nb) {
#if defined(ELSERV_X86) && defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        __m256i w0 = _mm256_loadu_si256((const __m256i*)w[b].q);
        __m256i x0 = _mm256_loadu_si256((const __m256i*)x[b].q);
        __m256i w1 = _mm256_loadu_si256((const __m256i*)w[b + 1].q);
        __m256i x1 = _mm256_loadu_si256((const __m256i*)x[b + 1].q);
        __m256i p0 = dot_u8s8(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x0, w0));
        __m256i p1 = dot_u8s8(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(x1, w1));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(w[b].d) * x[b].d), _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(w[b + 1].d) * x[b + 1].d), _mm256_cvtepi32_ps(p1), acc1);
    }
    for (; b < nb; b++) {
        __m256i w0 = _mm256_loadu_si256((const __m256i*)w[b].q);
        __m256i x0 = _mm256_loadu_si256((const __m256i*)x[b].q);
        __m256i p0 = dot_u8s8(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x0, w0));
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(w[b].d) * x[b].d), _mm256_cvtepi32_ps(p0), acc0);
    }
    return hsum256(_mm256_add_ps(acc0, acc1));
#elif defined(ELSERV_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    for (int b = 0; b < nb; b++) {
        int8x16_t w0 = vld1q_s8(w[b].q), w1 = vld1q_s8(w[b].q + 16);
        int8x16_t x0 = vld1q_s8(x[b].q), x1 = vld1q_s8(x[b].q + 16);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, x0), w1, x1);
#else
        int16x8_t a = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
        a = vmlal_s8(a, vget_high_s8(w0), vget_high_s8(x0));
        int16x8_t c = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
        c = vmlal_s8(c, vget_high_s8(w1), vget_high_s8(x1));
        int32x4_t p = vaddq_s32(vpaddlq_s16(a), vpaddlq_s16(c));
#endif
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), h2f(w[b].d) * x[b].d);
    }
    return vaddvq_f32(acc);
#else
    float sum = 0;
    for (int b = 0; b < nb; b++) {
        int32_t s = 0;
        for (int i = 0; i < QK; i++) s += (int32_t)w[b].q[i] * x[b].q[i];
        sum += (float)s * (h2f(w[b].d) * x[b].d);
    }
    return sum;
#endif
}

// ------------------------------------------------------------------ q4_0 x q8a
// sum((q-8)*x) = sum(q*x) - 8*sum(x): unsigned nibbles feed u8 x s8 directly.

static float dot_q4_0(const BlockQ4_0* w, const BlockQ8a* x, int nb) {
#if defined(ELSERV_X86) && defined(__AVX2__)
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float off = 0;
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        __m128i r0 = _mm_loadu_si128((const __m128i*)w[b].qs);
        __m128i r1 = _mm_loadu_si128((const __m128i*)w[b + 1].qs);
        __m256i n0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), m4);
        __m256i n1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), m4);
        __m256i p0 = dot_u8s8(n0, _mm256_loadu_si256((const __m256i*)x[b].q));
        __m256i p1 = dot_u8s8(n1, _mm256_loadu_si256((const __m256i*)x[b + 1].q));
        const float d0 = h2f(w[b].d) * x[b].d, d1 = h2f(w[b + 1].d) * x[b + 1].d;
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
        off += d0 * (float)x[b].s + d1 * (float)x[b + 1].s;
    }
    for (; b < nb; b++) {
        __m128i r0 = _mm_loadu_si128((const __m128i*)w[b].qs);
        __m256i n0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), m4);
        __m256i p0 = dot_u8s8(n0, _mm256_loadu_si256((const __m256i*)x[b].q));
        const float d0 = h2f(w[b].d) * x[b].d;
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);
        off += d0 * (float)x[b].s;
    }
    return hsum256(_mm256_add_ps(acc0, acc1)) - 8.0f * off;
#elif defined(ELSERV_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    for (int b = 0; b < nb; b++) {
        uint8x16_t r = vld1q_u8(w[b].qs);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r, m4)), s8);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r, 4)), s8);
        int8x16_t x0 = vld1q_s8(x[b].q), x1 = vld1q_s8(x[b].q + 16);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, x0), hi, x1);
#else
        int16x8_t a = vmull_s8(vget_low_s8(lo), vget_low_s8(x0));
        a = vmlal_s8(a, vget_high_s8(lo), vget_high_s8(x0));
        int16x8_t c = vmull_s8(vget_low_s8(hi), vget_low_s8(x1));
        c = vmlal_s8(c, vget_high_s8(hi), vget_high_s8(x1));
        int32x4_t p = vaddq_s32(vpaddlq_s16(a), vpaddlq_s16(c));
#endif
        acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), h2f(w[b].d) * x[b].d);
    }
    return vaddvq_f32(acc);
#else
    float sum = 0;
    for (int b = 0; b < nb; b++) {
        int32_t s = 0;
        for (int i = 0; i < QK / 2; i++) {
            s += ((int32_t)(w[b].qs[i] & 0x0F) - 8) * x[b].q[i];
            s += ((int32_t)(w[b].qs[i] >> 4) - 8) * x[b].q[i + 16];
        }
        sum += (float)s * (h2f(w[b].d) * x[b].d);
    }
    return sum;
#endif
}

// ------------------------------------------------------------------ float weights

float dot_f32(const float* a, const float* b, int n) {
    int i = 0;
#if defined(ELSERV_X86) && defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    float s = hsum256(_mm256_add_ps(acc0, acc1));
#elif defined(ELSERV_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    for (; i + 4 <= n; i += 4) acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(acc);
#else
    float s = 0;
#endif
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static float dot_bf16(const uint16_t* w, const float* x, int n) {
    int i = 0;
#if defined(ELSERV_X86) && defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256i a = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i)));
        __m256i b = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i + 8)));
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(a, 16)), _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(b, 16)), _mm256_loadu_ps(x + i + 8), acc1);
    }
    float s = hsum256(_mm256_add_ps(acc0, acc1));
#elif defined(ELSERV_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    for (; i + 4 <= n; i += 4) {
        uint32x4_t u = vshll_n_u16(vld1_u16(w + i), 16);
        acc = vfmaq_f32(acc, vreinterpretq_f32_u32(u), vld1q_f32(x + i));
    }
    float s = vaddvq_f32(acc);
#else
    float s = 0;
#endif
    for (; i < n; i++) s += bf16_to_f32(w[i]) * x[i];
    return s;
}

float vec_dot(DType wt, const void* wrow, const float* xf, const BlockQ8a* xq, int n) {
    switch (wt) {
        case DType::Q4_0: return dot_q4_0((const BlockQ4_0*)wrow, xq, n / QK);
        case DType::Q8_0: return dot_q8_0((const BlockQ8_0*)wrow, xq, n / QK);
        case DType::BF16: return dot_bf16((const uint16_t*)wrow, xf, n);
        case DType::F32: return dot_f32((const float*)wrow, xf, n);
    }
    return 0;
}

void dequant_row(DType wt, const void* wrow, float* y, int n) {
    switch (wt) {
        case DType::F32: memcpy(y, wrow, n * 4); break;
        case DType::BF16:
            for (int i = 0; i < n; i++) y[i] = bf16_to_f32(((const uint16_t*)wrow)[i]);
            break;
        case DType::Q8_0: {
            const BlockQ8_0* b = (const BlockQ8_0*)wrow;
            for (int i = 0; i < n / QK; i++) {
                float d = f16_to_f32(b[i].d);
                for (int j = 0; j < QK; j++) y[i * QK + j] = d * b[i].q[j];
            }
            break;
        }
        case DType::Q4_0: {
            const BlockQ4_0* b = (const BlockQ4_0*)wrow;
            for (int i = 0; i < n / QK; i++) {
                float d = f16_to_f32(b[i].d);
                for (int j = 0; j < QK / 2; j++) {
                    y[i * QK + j] = d * ((int)(b[i].qs[j] & 0x0F) - 8);
                    y[i * QK + j + 16] = d * ((int)(b[i].qs[j] >> 4) - 8);
                }
            }
            break;
        }
    }
}

// ------------------------------------------------------------------ f16 KV helpers

void f32_to_f16_row(const float* x, uint16_t* y, int n) {
    int i = 0;
#if defined(ELSERV_F16C)
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i*)(y + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
#endif
    for (; i < n; i++) y[i] = f32_to_f16(x[i]);
}

float dot_f16_f32(const uint16_t* a, const float* b, int n) {
    int i = 0;
#if defined(ELSERV_F16C) && defined(ELSERV_FMA)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a + i))), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a + i + 8))),
                               _mm256_loadu_ps(b + i + 8), acc1);
    }
    float s = hsum256(_mm256_add_ps(acc0, acc1));
#elif defined(ELSERV_NEON) && defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0);
    for (; i + 4 <= n; i += 4)
        acc = vfmaq_f32(acc, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a + i))), vld1q_f32(b + i));
    float s = vaddvq_f32(acc);
#else
    float s = 0;
#endif
    for (; i < n; i++) s += f16_to_f32(a[i]) * b[i];
    return s;
}

void axpy_f16(float* y, const uint16_t* x, float a, int n) {
    int i = 0;
#if defined(ELSERV_F16C) && defined(ELSERV_FMA)
    __m256 va = _mm256_set1_ps(a);
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))),
                                                _mm256_loadu_ps(y + i)));
#elif defined(ELSERV_NEON) && defined(__aarch64__)
    for (; i + 4 <= n; i += 4)
        vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i))), a));
#endif
    for (; i < n; i++) y[i] += a * f16_to_f32(x[i]);
}

void axpy_f32(float* y, const float* x, float a, int n) {
    int i = 0;
#if defined(ELSERV_X86) && defined(__AVX2__)
    __m256 va = _mm256_set1_ps(a);
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
#endif
    for (; i < n; i++) y[i] += a * x[i];
}

}  // namespace elserv
