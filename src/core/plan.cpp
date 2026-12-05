// plan.cpp - the cost model and solver. See plan.h.
#include "plan.h"
#include "gpu.h"
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <sstream>
#include "common.h"
#include "json.h"
#include "platform.h"

namespace elserv {

namespace {

// Measured on the laptop: real decode reaches ~0.8 of the kernel micro-benchmark's
// bandwidth (norms, routing, attention over the cache, thread hand-offs). Used only for the
// prediction; the tuning run measures the real number.
constexpr double kDecodeEfficiency = 0.8;
constexpr double GB = 1e9;

std::string fmt(const char* f, ...) ELSERV_PRINTF(1, 2);
std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if ((unsigned char)c < 0x20) { o += ' '; continue; }
        o += c;
    }
    return o + "\"";
}

// Kernel throughput for a dtype at (or just below) a thread count.
double kernel_gbs(const MachineProfile& m, const std::string& dtype, int threads) {
    double best = 0;
    int best_t = 0;
    for (auto& k : m.kernels) {
        if (dtype_name(k.dtype) != dtype || k.threads > threads) continue;
        if (k.threads >= best_t) { best_t = k.threads; best = k.gbs; }
    }
    if (best > 0) return best;
    // Not measured: fall back to RAM bandwidth, or a conservative guess.
    for (size_t i = 0; i < m.ram_gbs.size(); i++)
        if (m.ram_threads[i] <= threads) best = m.ram_gbs[i];
    return best > 0 ? best : 10.0;
}

void uniq_sorted(std::vector<int>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    v.erase(std::remove_if(v.begin(), v.end(), [](int x) { return x < 1; }), v.end());
}

}  // namespace

Plan make_plan(const MachineProfile& m, const Footprint& f) {
    Plan p;
    p.fingerprint = m.fingerprint();
    p.model_id = f.id;
    p.backend = "cpu";

    // ---- threads. Decode is bandwidth-bound and split into hundreds of small jobs per
    // token: on a hybrid CPU the efficiency cores and second hyper-threads finish last and
    // every job waits for them. Prefill has big jobs and wants every core.
    const CpuInfo& c = m.cpu;
    const int logical = std::max(1, c.logical), physical = std::max(1, c.physical ? c.physical : logical);
    const int perf = c.hybrid && c.perf_cores > 0 ? c.perf_cores : physical;
    p.cand_decode = {perf, physical, logical};
    p.cand_prefill = {physical, logical};
    uniq_sorted(p.cand_decode);
    uniq_sorted(p.cand_prefill);
    p.threads_decode = perf;
    p.threads_prefill = logical;
    p.reasons.push_back(c.hybrid ? fmt("decode on the %d performance cores, prefill on all %d threads", perf, logical)
                                 : fmt("decode on %d cores, prefill on all %d threads", perf, logical));

    // ---- memory. Keep room for the OS and the user's other programs.
    const double avail = (double)m.mem.available;
    const double reserve = std::max(1.5 * GB, 0.10 * (double)m.mem.total);
    const double room = avail - reserve;
    const double scratch = 0.3 * GB;
    const int ctx_options[] = {32768, 16384, 8192, 4096};
    // With a GPU backend in this build, the trunk, the KV cache and the hottest experts live in
    // VRAM; the CPU then touches only the rest of the file. mmap'ed pages are the OS page cache
    // (no commit charge, warm across runs), so if that rest fits, mapping beats a private cache.
    auto vram_takes = [&](int ctx) -> double {
        if (m.primary_gpu < 0) return 0;
        const GpuInfo& g = m.gpus[m.primary_gpu];
        if (g.api != gpu::api()) return 0;
        const double vram = (double)(g.vram_free ? g.vram_free : g.vram_total) - 0.6 * GB;
        const double kv = f.kv_bytes_per_token * ctx, dense = f.dense_bytes_per_token;
        if (vram <= dense + kv) return 0;
        const double hot = std::min<double>(f.experts_total, std::floor((vram - dense - kv) / f.expert_bytes));
        return dense + hot * f.expert_bytes;
    };
    bool placed = false;
    for (int ctx : ctx_options) {
        if (f.max_ctx > 0 && ctx > f.max_ctx) continue;
        const double on_gpu = vram_takes(ctx);
        const double kv = on_gpu > 0 ? 0 : f.kv_bytes_per_token * ctx;  // the KV cache goes to VRAM too
        const double host = f.file_bytes - on_gpu;
        if (host + kv + scratch <= room) {
            p.mode = "mmap";
            p.ctx = ctx;
            if (on_gpu > 0)
                p.reasons.push_back(fmt("model mapped: of the %s file, %s goes to VRAM and the CPU's %s fits in %s "
                                        "available (context %d)", human_bytes(f.file_bytes).c_str(),
                                        human_bytes(on_gpu).c_str(), human_bytes(host).c_str(),
                                        human_bytes(avail).c_str(), ctx));
            else
                p.reasons.push_back(fmt("whole model in RAM: %s file + %s KV cache (%d tokens) fit in %s available",
                                        human_bytes(f.file_bytes).c_str(), human_bytes(kv).c_str(), ctx,
                                        human_bytes(avail).c_str()));
            placed = true;
            break;
        }
    }
    if (!placed) {
        // Stream: the dense part stays resident, routed experts go through a cache.
        p.ctx = 4096;
        const double kv = f.kv_bytes_per_token * p.ctx;
        const double dense = f.dense_bytes_per_token;
        p.mode = "stream";
        p.mem_budget = std::max(room, dense + kv + scratch + 64 * f.expert_bytes);
        const double slots = (p.mem_budget - dense - kv - scratch) / std::max(1.0, f.expert_bytes);
        p.reasons.push_back(fmt("model (%s) does not fit in %s available: experts stream from disk through a "
                                "%s cache (%.0f of %d experts)",
                                human_bytes(f.file_bytes).c_str(), human_bytes(avail).c_str(),
                                human_bytes(p.mem_budget).c_str(), slots, f.experts_total));
        if (room < dense + kv + scratch) p.notes.push_back("warning: very little free RAM; expect heavy disk traffic");
    }

    // ---- predicted decode speed (CPU)
    const double expert_bytes_tok = f.experts_per_token * f.expert_bytes;
    const double bytes_tok = f.dense_bytes_per_token + expert_bytes_tok;
    const double bw = kernel_gbs(m, f.expert_dtype, p.threads_decode) * GB * kDecodeEfficiency;
    double t_tok = bytes_tok / bw;
    if (p.mode == "stream") {
        const double slots = (p.mem_budget - f.dense_bytes_per_token - f.kv_bytes_per_token * p.ctx - scratch) /
                             std::max(1.0, f.expert_bytes);
        const double hit = std::clamp(slots / std::max(1, f.experts_total), 0.0, 1.0);
        const double disk = m.disk_gbs > 0 ? m.disk_gbs * GB : 0.5 * GB;
        t_tok += (1 - hit) * expert_bytes_tok / disk;
        p.prefetch_depth = 1;
    } else {
        p.prefetch_depth = 1;  // mmap: warms the file once at load, then predicting stops
    }
    p.predicted_decode_tps = 1.0 / t_tok;
    p.reasons.push_back(fmt("predicted decode %.1f tok/s: %s of weights per token at %.0f GB/s", p.predicted_decode_tps,
                            human_bytes(bytes_tok).c_str(), bw / GB));

    // ---- GPU: what it takes on (applied at load when this build has the backend)
    if (m.primary_gpu >= 0) {
        const GpuInfo& g = m.gpus[m.primary_gpu];
        const double vram = (double)(g.vram_free ? g.vram_free : g.vram_total) - 0.6 * GB;
        const double kv = f.kv_bytes_per_token * p.ctx;
        const double dense = f.dense_bytes_per_token;
        if (vram > dense + kv) {
            const int hot = (int)std::min<double>(f.experts_total, (vram - dense - kv) / f.expert_bytes);
            const double cover = (double)hot / std::max(1, f.experts_total);
            // The VRAM expert cache follows the router: share of expert work it serves at a
            // given share of experts resident, measured on MiniCPM5 routing traces (decode).
            static const double kx[] = {0, 0.25, 0.5, 0.69, 1}, ky[] = {0, 0.73, 0.93, 0.97, 1};
            double hit = 1;
            for (int i = 1; i < 5; i++)
                if (cover <= kx[i]) { hit = ky[i - 1] + (ky[i] - ky[i - 1]) * (cover - kx[i - 1]) / (kx[i] - kx[i - 1]); break; }
            const double gpu_bw = (g.vram_gbs_spec > 0 ? g.vram_gbs_spec : 200) * GB * 0.45;  // measured: ~half (many small kernels)
            // The GPU reads the trunk and the cached experts; the misses run on the CPU while
            // the GPU waits for them (the layer cannot finish without them).
            const double t = (dense + hit * expert_bytes_tok) / gpu_bw + (1 - hit) * expert_bytes_tok / bw;
            const bool built = g.api == gpu::api();
            p.notes.push_back(fmt("%s %s (%s free): attention, shared experts and output head (%s) plus %d experts "
                                  "(%.0f%%) in VRAM, serving ~%.0f%% of expert work (adaptive cache); predicted "
                                  "~%.0f tok/s. %s",
                                  g.api.c_str(), g.name.c_str(), human_bytes((double)g.vram_free).c_str(),
                                  human_bytes(dense).c_str(), hot, 100 * cover, 100 * hit, 1.0 / t,
                                  built ? "Applied at load (--gpu off for CPU only)."
                                        : ("Needs the " + g.api + " backend; this build has none.").c_str()));
        } else {
            p.notes.push_back(fmt("%s %s: too little free VRAM for the attention weights; CPU only",
                                  g.api.c_str(), g.name.c_str()));
        }
    }
    return p;
}

// ------------------------------------------------------------------ persistence

std::string Plan::to_json() const {
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(3);
    auto pts = [&](const std::vector<TunePoint>& v) {
        o << "[";
        for (size_t i = 0; i < v.size(); i++) o << (i ? ", " : "") << "{\"threads\": " << v[i].threads << ", \"tps\": " << v[i].tps << "}";
        o << "]";
    };
    o << "{\n  \"fingerprint\": " << jstr(fingerprint) << ",\n  \"model_id\": " << jstr(model_id)
      << ",\n  \"backend\": " << jstr(backend) << ",\n  \"mode\": " << jstr(mode) << ",\n  \"mem_budget\": " << mem_budget
      << ",\n  \"ctx\": " << ctx << ",\n  \"threads_decode\": " << threads_decode
      << ",\n  \"threads_prefill\": " << threads_prefill << ",\n  \"prefetch_depth\": " << prefetch_depth
      << ",\n  \"predicted_decode_tps\": " << predicted_decode_tps << ",\n  \"tuned\": " << (tuned ? "true" : "false")
      << ",\n  \"tune_decode\": ";
    pts(tune_decode);
    o << ",\n  \"tune_prefill\": ";
    pts(tune_prefill);
    o << ",\n  \"reasons\": [";
    for (size_t i = 0; i < reasons.size(); i++) o << (i ? ", " : "") << jstr(reasons[i]);
    o << "],\n  \"notes\": [";
    for (size_t i = 0; i < notes.size(); i++) o << (i ? ", " : "") << jstr(notes[i]);
    o << "]\n}\n";
    return o.str();
}

bool Plan::from_json(const std::string& js) {
    if (js.empty()) return false;
    Json j = Json::parse(js.data(), js.size());
    if (j.type != Json::Obj || !j.has("fingerprint") || !j.has("threads_decode")) return false;
    fingerprint = j["fingerprint"].str();
    model_id = j["model_id"].str();
    backend = j["backend"].str();
    mode = j["mode"].str();
    mem_budget = j["mem_budget"].num();
    ctx = (int)j["ctx"].i64();
    threads_decode = (int)j["threads_decode"].i64();
    threads_prefill = (int)j["threads_prefill"].i64();
    prefetch_depth = (int)j["prefetch_depth"].i64();
    predicted_decode_tps = j["predicted_decode_tps"].num();
    tuned = j["tuned"].boolean();
    auto pts = [&](const char* k, std::vector<TunePoint>& v) {
        v.clear();
        if (const Json* a = j.get(k))
            for (auto& e : a->a) v.push_back({(int)e["threads"].i64(), e["tps"].num()});
    };
    pts("tune_decode", tune_decode);
    pts("tune_prefill", tune_prefill);
    reasons.clear();
    notes.clear();
    if (const Json* a = j.get("reasons")) for (auto& e : a->a) reasons.push_back(e.str());
    if (const Json* a = j.get("notes")) for (auto& e : a->a) notes.push_back(e.str());
    return true;
}

std::string Plan::summary() const {
    std::ostringstream o;
    o << "plan: " << backend << ", " << mode << (mode == "stream" ? " (" + human_bytes(mem_budget) + " RAM)" : "")
      << ", context " << ctx << ", threads " << threads_decode << " decode / " << threads_prefill << " prefill"
      << (tuned ? " (tuned)" : "") << "\n";
    for (auto& r : reasons) o << "  - " << r << "\n";
    if (tuned) {
        o << "  - measured decode:";
        for (auto& t : tune_decode) o << fmt(" %dt %.1f", t.threads, t.tps);
        o << " tok/s; prefill:";
        for (auto& t : tune_prefill) o << fmt(" %dt %.1f", t.threads, t.tps);
        o << " tok/s\n";
    }
    for (auto& n : notes) o << "  * " << n << "\n";
    return o.str();
}

bool merge_measurements(MachineProfile& live, const std::string& saved) {
    if (saved.empty()) return false;
    Json j = Json::parse(saved.data(), saved.size());
    if (j.type != Json::Obj || !j.has("kernels")) return false;
    live.ram_gbs.clear();
    live.ram_threads.clear();
    if (const Json* a = j.get("ram_read_gbs"))
        for (auto& e : a->a) {
            live.ram_threads.push_back((int)e["threads"].i64());
            live.ram_gbs.push_back(e["gbs"].num());
        }
    live.kernels.clear();
    for (auto& e : j["kernels"].a) {
        KernelPoint k;
        k.dtype = dtype_from_string(e["dtype"].str());
        k.threads = (int)e["threads"].i64();
        k.gbs = e["weight_gbs"].num();
        k.gmacs = e["gmacs"].num();
        live.kernels.push_back(k);
    }
    if (const Json* d = j.get("disk")) live.disk_gbs = (*d)["read_gbs"].num();
    if (const Json* gs = j.get("gpus"))
        for (auto& g : gs->a)
            for (auto& lg : live.gpus)
                if (lg.api == g["api"].str() && lg.name == g["name"].str() && lg.h2d_gbs == 0) lg.h2d_gbs = g["h2d_gbs"].num();
    live.probe_seconds = j.has("probe_seconds") ? j["probe_seconds"].num() : 0;
    return !live.kernels.empty();
}

std::string profile_path(const std::string& fp) { return cache_dir() + "/profile-" + fp + ".json"; }
std::string plan_path(const std::string& fp, const std::string& id) { return cache_dir() + "/plan-" + fp + "-" + id + ".json"; }

}  // namespace elserv
