// diag.h - one place every component reports to.
//
//   ELSERV_TIMED("moe.down", bytes);   time this scope; bytes = weights/data it reads
//   diag::log("store", "evicted %d", n);   printed when the component is enabled
//   diag::snapshot("after load");          memory (and VRAM, once a GPU backend registers)
//   diag::gauge("experts.hit_rate", 0.93); any number worth keeping
//
// Timed scopes are kept apart for prefill and decode (diag::set_phase), so the report can
// say ms per decoded token and GB/s per operation: how close each one runs to the memory
// bandwidth the probe measured. Scopes cost two clock reads (~50 ns); with ~330 per token
// that is under 0.1% of a decode step. Logging and the event trace cost nothing until
// enabled.
//
// Output: report_text() for --stats, report_json() for --diag-json (the benchmark harness
// stores it with every run), and a Chrome/Perfetto trace for --trace.
//
// Not thread-safe by design: scopes and counters are touched only by the thread that
// drives the model (workers run inside a scope, not around one). ThreadPool reports its own
// numbers through PoolStats.
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
#include "common.h"

namespace elserv {
namespace diag {

enum Phase : int { PREFILL = 0, DECODE = 1, NPHASE = 2 };

struct Counter {
    std::string name;
    uint64_t calls[NPHASE] = {0, 0};
    double seconds[NPHASE] = {0, 0};
    double bytes[NPHASE] = {0, 0};
};

// Registered once per call site; the reference stays valid for the process lifetime.
Counter& counter(const char* name);

void set_phase(Phase p);
Phase phase();
// Tokens processed per phase, so per-token figures can be derived.
void add_tokens(Phase p, uint64_t n);

// Event trace (Chrome trace format). Off unless enable_trace() was called.
void enable_trace(const std::string& path);
bool tracing();
void trace_event(const char* name, double t0, double t1, double bytes);
void write_trace();

class Scope {
   public:
    Scope(Counter& c, double bytes) : c_(c), bytes_(bytes), t0_(now_s()) {}
    ~Scope() {
        const double t1 = now_s();
        const int p = phase();
        c_.calls[p]++;
        c_.seconds[p] += t1 - t0_;
        c_.bytes[p] += bytes_;
        if (tracing()) trace_event(c_.name.c_str(), t0_, t1, bytes_);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    Counter& c_;
    double bytes_;
    double t0_;
};

#define ELSERV_DIAG_CAT2(a, b) a##b
#define ELSERV_DIAG_CAT(a, b) ELSERV_DIAG_CAT2(a, b)
#define ELSERV_TIMED(name, bytes)                                                                         \
    static ::elserv::diag::Counter& ELSERV_DIAG_CAT(diag_c_, __LINE__) = ::elserv::diag::counter(name);   \
    ::elserv::diag::Scope ELSERV_DIAG_CAT(diag_s_, __LINE__)(ELSERV_DIAG_CAT(diag_c_, __LINE__), (double)(bytes))

// Thread pool: filled by ThreadPool::run from the driving thread.
struct PoolStats {
    uint64_t jobs[NPHASE] = {0, 0}, tasks[NPHASE] = {0, 0};
    double seconds[NPHASE] = {0, 0};
    // After the driving thread runs out of tasks, how long it waits for the others: the cost
    // of the slowest thread (efficiency cores, a preempted worker, uneven tasks).
    double straggler_s[NPHASE] = {0, 0};
};
PoolStats& pool();

// Component logging: ELSERV_LOG=load,plan,store (or "all"), or --log.
void enable_log(const std::string& components);
bool log_on(const char* component);
void log(const char* component, const char* fmt, ...) ELSERV_PRINTF(2, 3);

// Memory snapshots. A GPU backend registers a VRAM reader (bytes in use by this process,
// or on the device if per-process figures are unavailable).
void set_vram_reader(std::function<double()> f);
void snapshot(const char* label);

// Named numbers (cache hit rate, bytes read from disk, chosen plan...). Last write wins.
void gauge(const std::string& name, double v);
void note(const std::string& name, const std::string& v);

std::string report_text();
std::string report_json();
void reset();  // counters, tokens, pool stats (not snapshots, gauges or notes)

}  // namespace diag
}  // namespace elserv
