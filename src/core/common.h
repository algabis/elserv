// common.h - small shared utilities: errors, timing, f16/bf16 conversion.
#pragma once
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define ELSERV_X86 1
#endif
#if defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define ELSERV_NEON 1
#endif

// A hint for spin-wait loops (frees the core's shared resources for its sibling thread).
inline void cpu_relax() {
#if defined(ELSERV_X86)
    _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
    __asm__ __volatile__("yield");
#endif
}

// Instruction-set features as one set of names for every compiler. GCC and Clang define
// __FMA__/__F16C__/__AVXVNNI__ from -m flags; MSVC only defines __AVX2__ for /arch:AVX2
// (which permits FMA and F16C), and needs ELSERV_AVXVNNI from the build for VNNI.
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
#define ELSERV_FMA 1
#endif
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
#define ELSERV_F16C 1
#endif
#if defined(__AVXVNNI__) && !defined(ELSERV_AVXVNNI)
#define ELSERV_AVXVNNI 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define ELSERV_PRINTF(a, b) __attribute__((format(printf, a, b)))
#define ELSERV_PREFETCH(p) __builtin_prefetch((p), 0, 3)
#elif defined(ELSERV_X86)
#define ELSERV_PRINTF(a, b)
#define ELSERV_PREFETCH(p) _mm_prefetch((const char*)(p), _MM_HINT_T0)
#else
#define ELSERV_PRINTF(a, b)
#define ELSERV_PREFETCH(p) ((void)(p))
#endif

namespace elserv {

[[noreturn]] inline void die(const char* fmt, ...) ELSERV_PRINTF(1, 2);
[[noreturn]] inline void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "elserv: error: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(2);
}

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// IEEE half <-> float, exact, no hardware needed.
inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {  // subnormal
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; exp--; }
            man &= 0x3ff;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000 | (man << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_f16(float f) {
#if defined(ELSERV_F16C)
    return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0);
#else
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) return sign | 0x7c00 | (man ? 0x200 : 0);
    if (exp >= 31) return sign | 0x7c00;
    if (exp <= 0) {
        if (exp < -10) return sign;
        man |= 0x800000;
        uint32_t shift = 14 - exp;
        uint32_t half = man >> shift, rem = man & ((1u << shift) - 1), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1))) half++;
        return sign | half;
    }
    uint32_t half = sign | (exp << 10) | (man >> 13);
    uint32_t rem = man & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (half & 1))) half++;
    return half;
#endif
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

inline std::string human_bytes(double b) {
    char buf[32];
    if (b >= 1e9) snprintf(buf, sizeof buf, "%.2f GB", b / 1e9);
    else if (b >= 1e6) snprintf(buf, sizeof buf, "%.1f MB", b / 1e6);
    else snprintf(buf, sizeof buf, "%.0f KB", b / 1e3);
    return buf;
}

// Parses "4G", "512M", "1.5g", "2048" (bytes).
inline double parse_bytes(const char* s) {
    char* end;
    double v = strtod(s, &end);
    switch (*end) {
        case 'k': case 'K': v *= 1e3; break;
        case 'm': case 'M': v *= 1e6; break;
        case 'g': case 'G': v *= 1e9; break;
        case 't': case 'T': v *= 1e12; break;
        case 0: break;
        default: die("cannot parse size '%s'", s);
    }
    return v;
}

}  // namespace elserv
