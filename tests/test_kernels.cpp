// test_kernels.cpp - quantized dot products against a float reference on dequantized data.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "common.h"
#include "kernels.h"

using namespace elserv;

static void quant_q8_0(const float* x, BlockQ8_0* y, int n) {
    for (int b = 0; b < n / QK; b++) {
        float amax = 0;
        for (int i = 0; i < QK; i++) amax = std::fmax(amax, std::fabs(x[b * QK + i]));
        float d = amax / 127;
        y[b].d = f32_to_f16(d);
        float df = f16_to_f32(y[b].d), id = df ? 1 / df : 0;
        for (int i = 0; i < QK; i++) y[b].q[i] = (int8_t)std::lrint(std::fmax(-127.f, std::fmin(127.f, x[b * QK + i] * id)));
    }
}
static void quant_q4_0(const float* x, BlockQ4_0* y, int n) {
    for (int b = 0; b < n / QK; b++) {
        float mx = 0;
        for (int i = 0; i < QK; i++) if (std::fabs(x[b * QK + i]) > std::fabs(mx)) mx = x[b * QK + i];
        y[b].d = f32_to_f16(mx / -8);
        float df = f16_to_f32(y[b].d), id = df ? 1 / df : 0;
        for (int i = 0; i < QK / 2; i++) {
            int lo = (int)std::fmin(15, std::fmax(0, std::lrint(x[b * QK + i] * id) + 8));
            int hi = (int)std::fmin(15, std::fmax(0, std::lrint(x[b * QK + i + 16] * id) + 8));
            y[b].qs[i] = (uint8_t)(lo | (hi << 4));
        }
    }
}

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd;
    int fails = 0;
    for (int n : {32, 64, 96, 512, 2048, 8192}) {
        std::vector<float> w(n), x(n), wd(n), xd(n);
        for (auto& v : w) v = nd(rng);
        for (auto& v : x) v = nd(rng) * 3;
        std::vector<BlockQ8a> xq(n / QK);
        quantize_q8a(x.data(), xq.data(), n);
        for (int b = 0; b < n / QK; b++) {
            int s = 0;
            for (int i = 0; i < QK; i++) { xd[b * QK + i] = xq[b].d * xq[b].q[i]; s += xq[b].q[i]; }
            if (s != xq[b].s) { printf("FAIL q8a block sum n=%d\n", n); fails++; }
            for (int i = 0; i < QK; i++)
                if (std::fabs(xd[b * QK + i] - x[b * QK + i]) > xq[b].d * 0.51f) { printf("FAIL q8a value n=%d\n", n); fails++; break; }
        }
        std::vector<BlockQ8_0> w8(n / QK);
        std::vector<BlockQ4_0> w4(n / QK);
        quant_q8_0(w.data(), w8.data(), n);
        quant_q4_0(w.data(), w4.data(), n);
        for (int which = 0; which < 2; which++) {
            DType t = which ? DType::Q4_0 : DType::Q8_0;
            const void* row = which ? (const void*)w4.data() : (const void*)w8.data();
            dequant_row(t, row, wd.data(), n);
            double ref = 0;
            for (int i = 0; i < n; i++) ref += (double)wd[i] * xd[i];
            float got = vec_dot(t, row, x.data(), xq.data(), n);
            double tol = 1e-4 * std::sqrt((double)n) * 10 + 1e-3;
            bool ok = std::fabs(got - ref) <= tol;
            printf("%s %-5s n=%-5d got %12.5f ref %12.5f\n", ok ? "PASS" : "FAIL", dtype_name(t), n, got, ref);
            fails += !ok;
        }
        // bf16
        std::vector<uint16_t> wb(n);
        for (int i = 0; i < n; i++) { uint32_t u; memcpy(&u, &w[i], 4); wb[i] = (uint16_t)(u >> 16); }
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double)bf16_to_f32(wb[i]) * x[i];
        float got = vec_dot(DType::BF16, wb.data(), x.data(), nullptr, n);
        bool ok = std::fabs(got - ref) <= 1e-3 * std::sqrt((double)n);
        printf("%s bf16  n=%-5d got %12.5f ref %12.5f\n", ok ? "PASS" : "FAIL", n, got, ref);
        fails += !ok;
    }
    // f16 helpers
    {
        std::vector<float> a(128), b(128), y(128, 0.f);
        for (auto& v : a) v = nd(rng);
        for (auto& v : b) v = nd(rng);
        std::vector<uint16_t> ah(128);
        f32_to_f16_row(a.data(), ah.data(), 128);
        double ref = 0;
        for (int i = 0; i < 128; i++) ref += (double)f16_to_f32(ah[i]) * b[i];
        float got = dot_f16_f32(ah.data(), b.data(), 128);
        bool ok = std::fabs(got - ref) < 1e-3;
        printf("%s f16 dot\n", ok ? "PASS" : "FAIL");
        fails += !ok;
        axpy_f16(y.data(), ah.data(), 0.5f, 128);
        ok = true;
        for (int i = 0; i < 128; i++) ok &= std::fabs(y[i] - 0.5f * f16_to_f32(ah[i])) < 1e-6;
        printf("%s f16 axpy\n", ok ? "PASS" : "FAIL");
        fails += !ok;
    }
    printf("%s (%s)\n", fails ? "KERNEL TESTS FAILED" : "ALL KERNEL TESTS PASSED", kernel_isa());
    return fails != 0;
}
