// gpu_cache.h - routed experts in VRAM as an adaptive cache.
//
// VRAM holds a fixed number of expert slots, shared by all layers. Which experts sit there
// follows what the router actually picks: every use adds to an expert's score, scores halve
// every 4 uses per key (so the cache follows the current prompt), and an expert the CPU had to run
// replaces the lowest-scoring resident one when it scores higher. Measured on MiniCPM5 routing
// traces: with 69% of experts in VRAM, a fixed set serves 69% of expert work and this policy
// 97%; with 25%, 25% vs 73%.
//
// Uploads run on a second GPU stream (a copy engine) fed by one helper thread, so neither the
// host's forward pass nor the GPU's compute waits for them. An evicted expert stops being
// used at once; a promoted one is used once its copy has finished. A bounded number of
// copies is in flight at a time, which caps the PCIe traffic the cache can cause.
//
// The cache is model-agnostic: keys are 0..nkeys-1 (an adapter numbers its experts, e.g.
// moe_layer * n_experts + expert), and each key's bytes live at a fixed stride in the model
// file (mapped, or read from the file in stream mode).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#include "gpu.h"
#include "platform.h"

namespace elserv {

class GpuExpertCache {
public:
    struct Source {
        const uint8_t* map = nullptr;  // the mapped file, or nullptr to read from `file`
        const File* file = nullptr;
        uint64_t off0 = 0;   // file offset of key 0
        uint64_t stride = 0; // bytes between keys
        size_t bytes = 0;    // bytes to upload per key
    };
    struct Stats {
        uint64_t uses = 0, hits = 0;     // routed (token, expert) pairs; of those, served from VRAM
        uint64_t admitted = 0, rejected = 0, completed = 0, busy = 0;
    };

    GpuExpertCache(int nkeys, const Source& src);
    ~GpuExpertCache();

    // Allocate up to max_slots slots (fewer if VRAM runs out; keep `reserve` bytes free) and
    // fill them with `initial` keys in order, synchronously. Returns the slot count.
    int fill(int max_slots, const std::vector<int>& initial, double reserve);

    // Device address of key's weights, or nullptr if it is not (yet) resident.
    const uint8_t* get(int key) const { return ptr_[key]; }
    int slots() const { return (int)slot_key_.size(); }
    int resident() const { return resident_; }

    // Record uses (one per routed token-expert pair). served = how many of them ran in VRAM.
    void use(const int* keys, int n, int served);
    // Offer keys that just ran on the CPU for promotion. Call after the GPU work that may read
    // the current residents has been queued: an eviction waits for that work.
    void admit(const int* keys, int n);
    // Once per step: uploads admitted two steps ago become visible (waiting if still copying).
    void poll();

    const Stats& stats() const { return st_; }
    double hit_rate() const { return st_.uses ? (double)st_.hits / st_.uses : 0; }

private:
    struct Job {
        int key = -1, slot = -1;
        int64_t round = 0;  // poll() count when admitted
        uint8_t* staging = nullptr;  // pinned
        gpu::Event *after = nullptr, *done = nullptr;
        std::atomic<int> state{0};  // 0 free, 1 queued, 2 copying
    };
    void worker();

    int nkeys_;
    Source src_;
    std::vector<const uint8_t*> ptr_;   // per key
    std::vector<float> score_;          // per key
    std::vector<int> slot_key_;         // per slot: key, or -1 (free or being filled)
    std::vector<uint8_t*> slot_ptr_;    // per slot
    std::vector<int> key_slot_;         // per key: slot, or -1
    std::vector<void*> blocks_;
    int resident_ = 0;
    uint64_t since_decay_ = 0, decay_every_ = 4096;
    int64_t round_ = 0;

    std::vector<Job> jobs_;
    std::deque<int> queue_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::thread thread_;
    Stats st_;
};

}  // namespace elserv
