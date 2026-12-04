// sampler.h - temperature / top-k / top-p sampling with a seeded PCG32. temp <= 0 is greedy.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace elserv {

struct Sampler {
    float temp = 1.0f, top_p = 0.95f;  // MiniCPM5 generation_config defaults
    int top_k = 0;                     // 0 = off
    float rep_penalty = 1.0f;
    uint64_t state = 0x853c49e6748fea9bULL, inc = 0xda3e39cb94b95bdbULL;

    void seed(uint64_t s) { state = 0; inc = (s << 1u) | 1u; next(); state += s; next(); }
    uint32_t next() {
        uint64_t old = state;
        state = old * 6364136223846793005ULL + inc;
        uint32_t xs = (uint32_t)(((old >> 18u) ^ old) >> 27u), rot = (uint32_t)(old >> 59u);
        return (xs >> rot) | (xs << ((0u - rot) & 31));
    }
    float uniform() { return (next() >> 8) * (1.0f / 16777216.0f); }

    int sample(float* logits, int n, const std::vector<int>& recent) {
        if (rep_penalty != 1.0f)
            for (int t : recent)
                if (t >= 0 && t < n) logits[t] = logits[t] > 0 ? logits[t] / rep_penalty : logits[t] * rep_penalty;
        if (temp <= 0) return (int)(std::max_element(logits, logits + n) - logits);
        // Keep a candidate pool: everything within ~30 nats of the max (beyond that the
        // probability is < 1e-13 and can never matter for top-p <= 1).
        float mx = *std::max_element(logits, logits + n);
        std::vector<std::pair<float, int>> c;
        c.reserve(1024);
        const float cut = mx - 30.0f * temp;
        for (int i = 0; i < n; i++)
            if (logits[i] >= cut) c.push_back({logits[i], i});
        std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        if (top_k > 0 && (int)c.size() > top_k) c.resize(top_k);
        double sum = 0;
        std::vector<double> p(c.size());
        for (size_t i = 0; i < c.size(); i++) sum += p[i] = std::exp((double)(c[i].first - mx) / temp);
        size_t keep = c.size();
        if (top_p < 1.0f) {
            double acc = 0;
            for (size_t i = 0; i < c.size(); i++) {
                acc += p[i] / sum;
                if (acc >= top_p) { keep = i + 1; break; }
            }
        }
        double tot = 0;
        for (size_t i = 0; i < keep; i++) tot += p[i];
        double r = uniform() * tot;
        for (size_t i = 0; i < keep; i++) {
            r -= p[i];
            if (r <= 0) return c[i].second;
        }
        return c[keep - 1].second;
    }
};

}  // namespace elserv
