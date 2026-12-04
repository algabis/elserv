// bench_kernels.cpp - single-thread matrix-vector throughput per weight format.
// Reports weight bytes streamed per second: the number that bounds decode speed.
#include <cstdio>
#include <random>
#include <vector>
#include "common.h"
#include "kernels.h"

using namespace elserv;

int main() {
    const int rows = 4096, cols = 2048;  // ~ one q_proj half; larger than L2
    std::mt19937 rng(1);
    std::vector<float> x(cols);
    for (auto& v : x) v = (rng() % 2000) / 1000.0f - 1;
    std::vector<BlockQ8a> xq(cols / QK);
    quantize_q8a(x.data(), xq.data(), cols);
    printf("isa: %s, matrix %dx%d\n", kernel_isa(), rows, cols);
    for (DType t : {DType::Q4_0, DType::Q8_0, DType::BF16}) {
        size_t rb = row_bytes(t, cols);
        std::vector<uint8_t> w(rb * rows);
        for (auto& b : w) b = (uint8_t)rng();
        // sane scales so floats stay finite
        if (t == DType::Q4_0 || t == DType::Q8_0) {
            size_t bs = t == DType::Q4_0 ? 18 : 34;
            for (size_t i = 0; i < w.size(); i += bs) { uint16_t h = f32_to_f16(0.01f); memcpy(&w[i], &h, 2); }
        } else
            for (size_t i = 0; i < w.size(); i += 2) w[i + 1] = 0x3c;
        std::vector<float> y(rows);
        int iters = 0;
        double t0 = now_s(), el;
        do {
            for (int r = 0; r < rows; r++) y[r] = vec_dot(t, &w[r * rb], x.data(), xq.data(), cols);
            iters++;
        } while ((el = now_s() - t0) < 1.0);
        double gbs = (double)w.size() * iters / el / 1e9;
        double gmac = (double)rows * cols * iters / el / 1e9;
        printf("%-5s %6.2f GB/s weights  %6.2f GMAC/s  (%.3f ms per matvec)  [y0=%g]\n", dtype_name(t), gbs, gmac,
               el / iters * 1e3, y[0]);
    }
    return 0;
}
