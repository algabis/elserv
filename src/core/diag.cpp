// diag.cpp - see diag.h.
#include "diag.h"
#include <mutex>
#include <algorithm>
#include <cstdarg>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <sstream>
#include "platform.h"

namespace elserv {
namespace diag {

namespace {

struct Snap {
    std::string label;
    double t;
    ProcMem mem;
    double vram;
};

struct Ev {
    const char* name;
    double t0, t1, bytes;
};

struct State {
    std::deque<Counter> counters;  // deque: references stay valid as it grows
    std::map<std::string, Counter*> by_name;
    Phase ph = DECODE;
    uint64_t tokens[NPHASE] = {0, 0};
    PoolStats pool;
    bool log_all = false;
    std::vector<std::string> log_comps;
    std::function<double()> vram;
    std::vector<Snap> snaps;
    std::map<std::string, double> gauges;
    std::map<std::string, std::string> notes;
    std::string trace_path;
    std::vector<Ev> events;
    double t_start = now_s();
};

State& S() {
    static State s;
    return s;
}

constexpr size_t kMaxEvents = 4u << 20;  // ~128 MB of events at most

std::string jesc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if ((unsigned char)c < 0x20) { o += ' '; continue; }
        o += c;
    }
    return o;
}

std::string f(const char* fmt, ...) ELSERV_PRINTF(1, 2);
std::string f(const char* fmt, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    return b;
}

bool is_op(const std::string& n) { return n.rfind("op.", 0) == 0; }
bool is_gk(const std::string& n) { return n.rfind("gk.", 0) == 0; }  // GPU kernels (device time)

}  // namespace

// Counters are created from more than one thread (each scope's first use); updates are not
// locked: a counter is only updated by one thread at a time.
static std::mutex g_counter_mu;

Counter& counter(const char* name) {
    std::lock_guard<std::mutex> lk(g_counter_mu);
    State& s = S();
    auto it = s.by_name.find(name);
    if (it != s.by_name.end()) return *it->second;
    s.counters.emplace_back();
    Counter& c = s.counters.back();
    c.name = name;
    s.by_name[name] = &c;
    return c;
}

void set_phase(Phase p) { S().ph = p; }
Phase phase() { return S().ph; }
void add_tokens(Phase p, uint64_t n) { S().tokens[p] += n; }
PoolStats& pool() { return S().pool; }

// ------------------------------------------------------------------ trace

void enable_trace(const std::string& path) {
    S().trace_path = path;
    S().events.reserve(1 << 16);
}
bool tracing() { return !S().trace_path.empty(); }
void trace_event(const char* name, double t0, double t1, double bytes) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    State& s = S();
    if (s.events.size() < kMaxEvents) s.events.push_back({name, t0, t1, bytes});
}
void write_trace() {
    State& s = S();
    if (s.trace_path.empty()) return;
    FILE* fp = fopen(s.trace_path.c_str(), "wb");
    if (!fp) { fprintf(stderr, "diag: cannot write trace %s\n", s.trace_path.c_str()); return; }
    fprintf(fp, "{\"traceEvents\":[\n");
    for (size_t i = 0; i < s.events.size(); i++) {
        const Ev& e = s.events[i];
        fprintf(fp, "%s{\"name\":\"%s\",\"ph\":\"X\",\"pid\":1,\"tid\":1,\"ts\":%.3f,\"dur\":%.3f,\"args\":{\"bytes\":%.0f}}\n",
                i ? "," : "", e.name, (e.t0 - s.t_start) * 1e6, (e.t1 - e.t0) * 1e6, e.bytes);
    }
    for (auto& sn : s.snaps)  // memory as counter tracks
        fprintf(fp, ",{\"name\":\"memory GiB\",\"ph\":\"C\",\"pid\":1,\"ts\":%.3f,\"args\":{\"rss\":%.3f,\"private\":%.3f,\"vram\":%.3f}}\n",
                (sn.t - s.t_start) * 1e6, sn.mem.rss / (1 << 30), sn.mem.private_bytes / (1 << 30), sn.vram / (1 << 30));
    fprintf(fp, "],\"displayTimeUnit\":\"ms\"}\n");
    fclose(fp);
    fprintf(stderr, "trace: %zu events written to %s (open in https://ui.perfetto.dev or chrome://tracing)\n",
            s.events.size(), s.trace_path.c_str());
}

// ------------------------------------------------------------------ logging

void enable_log(const std::string& comps) {
    State& s = S();
    size_t p = 0;
    while (p <= comps.size()) {
        size_t q = comps.find(',', p);
        if (q == std::string::npos) q = comps.size();
        std::string c = comps.substr(p, q - p);
        if (c == "all" || c == "1") s.log_all = true;
        else if (!c.empty()) s.log_comps.push_back(c);
        p = q + 1;
    }
}

bool log_on(const char* comp) {
    static bool env_done = false;
    if (!env_done) {
        env_done = true;
        if (const char* e = getenv("ELSERV_LOG")) enable_log(e);
    }
    const State& s = S();
    if (s.log_all) return true;
    for (auto& c : s.log_comps)
        if (c == comp) return true;
    return false;
}

void log(const char* comp, const char* fmt, ...) {
    if (!log_on(comp)) return;
    char b[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    fprintf(stderr, "[%8.3f %-6s] %s\n", now_s() - S().t_start, comp, b);
}

// ------------------------------------------------------------------ memory, gauges

void set_vram_reader(std::function<double()> fn) { S().vram = std::move(fn); }

void snapshot(const char* label) {
    State& s = S();
    Snap sn{label, now_s(), proc_mem(), s.vram ? s.vram() : 0.0};
    s.snaps.push_back(sn);
    log("mem", "%s: rss %s, private %s, faults %llu%s", label, human_bytes(sn.mem.rss).c_str(),
        human_bytes(sn.mem.private_bytes).c_str(), (unsigned long long)sn.mem.page_faults,
        s.vram ? (", vram " + human_bytes(sn.vram)).c_str() : "");
}

void gauge(const std::string& name, double v) { S().gauges[name] = v; }
void note(const std::string& name, const std::string& v) { S().notes[name] = v; }

void reset() {
    State& s = S();
    for (auto& c : s.counters) {
        c.calls[0] = c.calls[1] = 0;
        c.seconds[0] = c.seconds[1] = 0;
        c.bytes[0] = c.bytes[1] = 0;
    }
    s.tokens[0] = s.tokens[1] = 0;
    s.pool = PoolStats();
}

// ------------------------------------------------------------------ reports

std::string report_text() {
    const State& s = S();
    std::ostringstream o;
    const char* pn[NPHASE] = {"prefill", "decode"};
    o << "== diagnostics ==\n";
    for (int p = 0; p < NPHASE; p++) {
        const Counter* fw = nullptr;
        for (auto& c : s.counters)
            if (c.name == "model.forward") fw = &c;
        const double total = fw ? fw->seconds[p] : 0;
        const double tok = (double)s.tokens[p];
        if (tok == 0 || total == 0) continue;
        o << f("%s: %llu tokens in %.3f s (%.2f tok/s, %.2f ms/token)\n", pn[p], (unsigned long long)s.tokens[p],
               total, tok / total, 1e3 * total / tok);
        o << f("  %-22s %8s %9s %10s %9s %7s\n", "op", "calls", "ms/token", "MB/token", "GB/s", "share");
        std::vector<const Counter*> ops;
        double sum = 0;
        for (auto& c : s.counters)
            if (is_op(c.name) && c.calls[p]) { ops.push_back(&c); sum += c.seconds[p]; }
        std::sort(ops.begin(), ops.end(), [&](const Counter* a, const Counter* b) { return a->seconds[p] > b->seconds[p]; });
        for (const Counter* c : ops)
            o << f("  %-22s %8llu %9.3f %10.2f %9.1f %6.1f%%\n", c->name.c_str() + 3, (unsigned long long)c->calls[p],
                   1e3 * c->seconds[p] / tok, c->bytes[p] / tok / 1e6,
                   c->seconds[p] > 0 ? c->bytes[p] / c->seconds[p] / 1e9 : 0.0, 100 * c->seconds[p] / total);
        o << f("  %-22s %8s %9.3f %10s %9s %6.1f%%\n", "(not in an op)", "", 1e3 * (total - sum) / tok, "", "",
               100 * (total - sum) / total);
        std::vector<const Counter*> gks;
        double gsum = 0;
        for (auto& c : s.counters)
            if (is_gk(c.name) && c.calls[p]) { gks.push_back(&c); gsum += c.seconds[p]; }
        if (!gks.empty()) {
            std::sort(gks.begin(), gks.end(), [&](const Counter* a, const Counter* b) { return a->seconds[p] > b->seconds[p]; });
            o << f("  gpu kernels (device time %.3f ms/token = %.1f%% of the phase; the rest the GPU is idle or the host waits):\n",
                   1e3 * gsum / tok, 100 * gsum / total);
            for (const Counter* c : gks)
                o << f("    %-22s %8llu %9.3f %10.2f %9.1f %6.1f%%\n", c->name.c_str() + 3, (unsigned long long)c->calls[p],
                       1e3 * c->seconds[p] / tok, c->bytes[p] / tok / 1e6,
                       c->seconds[p] > 0 ? c->bytes[p] / c->seconds[p] / 1e9 : 0.0, 100 * c->seconds[p] / total);
        }
        const PoolStats& ps = s.pool;
        if (ps.jobs[p])
            o << f("  thread pool: %.0f jobs/token, %.1f tasks/job, straggler wait %.3f ms/token (%.1f%% of the phase)\n",
                   ps.jobs[p] / tok, (double)ps.tasks[p] / ps.jobs[p], 1e3 * ps.straggler_s[p] / tok,
                   100 * ps.straggler_s[p] / total);
    }
    bool other = false;
    for (auto& c : s.counters) {
        if (is_op(c.name) || is_gk(c.name) || c.name == "model.forward" || !(c.calls[0] + c.calls[1])) continue;
        if (!other) { o << "other components:\n"; other = true; }
        const uint64_t n = c.calls[0] + c.calls[1];
        const double t = c.seconds[0] + c.seconds[1], b = c.bytes[0] + c.bytes[1];
        o << f("  %-22s %8llu calls %9.3f ms total%s\n", c.name.c_str(), (unsigned long long)n, 1e3 * t,
               b > 0 ? f("  %s, %.2f GB/s", human_bytes(b).c_str(), t > 0 ? b / t / 1e9 : 0.0).c_str() : "");
    }
    if (!s.snaps.empty()) {
        o << "memory:\n";
        for (auto& sn : s.snaps)
            o << f("  %8.3f s  %-16s rss %10s  peak %10s  private %10s  faults %9llu%s\n", sn.t - s.t_start,
                   sn.label.c_str(), human_bytes(sn.mem.rss).c_str(), human_bytes(sn.mem.peak_rss).c_str(),
                   human_bytes(sn.mem.private_bytes).c_str(), (unsigned long long)sn.mem.page_faults,
                   s.vram ? ("  vram " + human_bytes(sn.vram)).c_str() : "");
    }
    if (!s.gauges.empty() || !s.notes.empty()) {
        o << "gauges:\n";
        for (auto& g : s.notes) o << "  " << g.first << ": " << g.second << "\n";
        for (auto& g : s.gauges) o << f("  %s: %.6g\n", g.first.c_str(), g.second);
    }
    return o.str();
}

std::string report_json() {
    const State& s = S();
    std::ostringstream o;
    o.precision(9);
    o << "{\"tokens\": {\"prefill\": " << s.tokens[0] << ", \"decode\": " << s.tokens[1] << "}, \"counters\": [";
    bool first = true;
    for (auto& c : s.counters) {
        if (!(c.calls[0] + c.calls[1])) continue;
        o << (first ? "" : ", ") << "{\"name\": \"" << jesc(c.name) << "\"";
        for (int p = 0; p < NPHASE; p++)
            o << ", \"" << (p ? "decode" : "prefill") << "\": {\"calls\": " << c.calls[p] << ", \"s\": " << c.seconds[p]
              << ", \"bytes\": " << c.bytes[p] << "}";
        o << "}";
        first = false;
    }
    o << "], \"pool\": {";
    for (int p = 0; p < NPHASE; p++)
        o << (p ? ", " : "") << "\"" << (p ? "decode" : "prefill") << "\": {\"jobs\": " << s.pool.jobs[p]
          << ", \"tasks\": " << s.pool.tasks[p] << ", \"s\": " << s.pool.seconds[p]
          << ", \"straggler_s\": " << s.pool.straggler_s[p] << "}";
    o << "}, \"snapshots\": [";
    for (size_t i = 0; i < s.snaps.size(); i++) {
        auto& sn = s.snaps[i];
        o << (i ? ", " : "") << "{\"label\": \"" << jesc(sn.label) << "\", \"t\": " << sn.t - s.t_start
          << ", \"rss\": " << sn.mem.rss << ", \"peak_rss\": " << sn.mem.peak_rss
          << ", \"private\": " << sn.mem.private_bytes << ", \"page_faults\": " << sn.mem.page_faults
          << ", \"major_faults\": " << sn.mem.major_faults << ", \"vram\": " << sn.vram << "}";
    }
    o << "], \"gauges\": {";
    first = true;
    for (auto& g : s.gauges) { o << (first ? "" : ", ") << "\"" << jesc(g.first) << "\": " << g.second; first = false; }
    o << "}, \"notes\": {";
    first = true;
    for (auto& g : s.notes) { o << (first ? "" : ", ") << "\"" << jesc(g.first) << "\": \"" << jesc(g.second) << "\""; first = false; }
    o << "}}";
    return o.str();
}

}  // namespace diag
}  // namespace elserv
