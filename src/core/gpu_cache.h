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

    // uploads_in_flight: admissions copying at once (pinned staging of one expert each); see
    // cache_uploads_in_flight().
    GpuExpertCache(int nkeys, const Source& src, int uploads_in_flight);
    ~GpuExpertCache();

    // Allocate up to max_slots slots (fewer if VRAM runs out; keep `reserve` bytes free) and
    // fill them with `initial` keys in order, synchronously. Returns the slot count. Slots are
    // allocated in blocks of unit_slots (the unit lend() works in).
    int fill(int max_slots, const std::vector<int>& initial, double reserve, int unit_slots = 64);

    // Lending: a step with many tokens (prefill) needs scratch that one token does not, at a
    // time when VRAM is full of cached experts. lend() evicts the blocks of slots whose experts
    // score lowest, just enough to place every requested size (first fit, 256-byte aligned),
    // and returns one device pointer per size; empty if even all blocks would not do. The
    // evicted experts become misses (a large step streams them anyway). give_back() returns
    // the slots as free; the cache refills them by use, as it always does. Call both between
    // steps, with no GPU work queued: uploads still in flight are completed first.
    std::vector<uint8_t*> lend(const std::vector<size_t>& sizes);
    void give_back();
    bool lending() const { return !lent_.empty(); }
    size_t unit_bytes() const { return (size_t)unit_ * src_.stride; }

    // Device address of key's weights, or nullptr if it is not (yet) resident.
    const uint8_t* get(int key) const { return ptr_[key]; }
    int slots() const { return (int)slot_key_.size(); }
    int resident() const { return resident_; }

    // Record uses (one per routed token-expert pair). served = how many of them ran in VRAM.
    void use(const int* keys, int n, int served);
    // Offer keys that just ran on the CPU for promotion. Call after the GPU work that may read
    // the current residents has been queued: an eviction waits for that work.
    void admit(const int* keys, int n);
    // Once per step: uploads admitted two steps ago become visible (waiting if still copying),
    // and free slots are offered to the best-scoring experts not in VRAM.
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
    void finish_jobs();
    void refill();
    std::vector<void*> blocks_;
    std::vector<int> block_first_, block_slots_;  // per block: first slot, slot count
    std::vector<int> lent_;                       // blocks lent out
    int unit_ = 64;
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

// ---- streaming the experts the cache does not hold (prefill)
//
// With many tokens in a step almost every expert of a layer is routed to, and computing the
// ones not in VRAM on the CPU (as decode does) costs far more than copying them to the GPU,
// where the tiled kernels reuse each weight for all of the expert's tokens. GpuExpertStream
// copies, layer by layer, every expert the cache lacks through a small VRAM ring while the GPU
// computes, so the CPU's only work in such a step is the copying.
//
// The ring has `parts` parts of `slots` experts each. A layer's missing experts are split into
// groups of at most `slots`; group g goes to part g % parts. The host stages a group into
// pinned memory (in parallel on the thread pool), queues its copy on the copy stream, and the
// main stream waits for that copy before the group's experts run. A part is reused once the
// GPU has finished the group that used it, so up to `parts` groups are in flight: copy, compute
// and the host's staging overlap. Nothing here depends on timing: which expert runs in which
// group is fixed by the step's keys, and every (token, expert) product is formed by the same
// arithmetic whichever group or tile it lands in.
//
// The cache itself is untouched: streamed experts are used for the step and dropped.
class ThreadPool;

// Uploads the cache keeps in flight for a link of h2d_bps (0: not measured) and experts of
// expert_bytes: about 10 ms of the link, from 16 to 256.
int cache_uploads_in_flight(double h2d_bps, double expert_bytes);

class GpuExpertStream {
public:
    // Ring of parts x slots experts, src.stride bytes each. Pinned host memory for it is
    // allocated here; the VRAM side is passed to each step (it is usually lent by the cache).
    // E: experts per layer (the tables passed to moe_experts are E entries wide).
    GpuExpertStream(const GpuExpertCache::Source& src, int E, int max_layers, int parts, int slots);
    ~GpuExpertStream();
    bool ok() const { return ok_; }
    int parts() const { return parts_; }
    size_t part_bytes() const { return (size_t)slots_ * src_.stride; }

    // A new step, with the ring's parts at ring[0..parts): for each layer m < n_layers, the
    // keys m*key_stride .. +E-1 with missing(key) true are streamed. Uploads the per-group tables
    // (queued on the main stream).
    template <class Missing>
    void begin_step(const std::vector<uint8_t*>& ring, int n_layers, int key_stride, Missing missing) {
        ring_ = ring;
        std::vector<int> keys;
        for (int m = 0; m < n_layers; m++) {
            keys.clear();
            for (int e = 0; e < E_; e++)
                if (missing(m * key_stride + e)) keys.push_back(e);
            add_layer(m, m * key_stride, keys);
        }
        finish_plan();
    }
    // Groups of layer m: first_group(m) .. first_group(m+1)-1.
    int first_group(int m) const { return layer_first_[m]; }
    int groups() const { return (int)groups_.size(); }
    // Device table of E entries (use with base 0) holding only group g's experts, at their
    // ring slots; every other entry is null.
    const void* const* group_table(int g) const { return d_tables_ + (size_t)g * E_; }
    // Device table of E non-null entries: "every expert present", for moe_combine.
    const void* const* all_table() const { return d_all_; }

    // One MoE layer's routed experts in a streamed step, as gpu::moe_experts takes them.
    struct Moe {
        DType t;
        const int* ids;
        const float* w;
        int T, K;
        const float* X;
        int Hd, MI;
        size_t gu_bytes;
        float *eg, *eh, *ey;
    };
    // Queue layer m's experts: the resident ones (table[base + e], skipped if table is null),
    // then each streamed group once its copy has landed, then out += the weighted sum over all
    // of them. Stages the groups' copies as it goes (pump).
    void queue_layer(int m, const void* const* table, int base, const Moe& a, float* out, ThreadPool& pool);

    // Host: make sure groups up to g are staged and their copies queued (waiting for a part
    // to come free if needed), and stage further ones while parts are free without waiting.
    void pump(int g, ThreadPool& pool);
    // Main stream: wait for group g's copy / mark group g's compute done (frees its part).
    void gpu_wait(int g);
    void gpu_done(int g);
    // End of step: waits for nothing; the next begin_step reuses the ring safely.
    struct Stats { uint64_t steps = 0, experts = 0; double bytes = 0, stage_s = 0, wait_s = 0; };
    const Stats& stats() const { return st_; }

private:
    void add_layer(int m, int key0, const std::vector<int>& experts);
    void finish_plan();
    void stage(int g, ThreadPool& pool);

    struct Group { int layer, key0, first, n, part; };
    GpuExpertCache::Source src_;
    int E_, parts_, slots_;
    bool ok_ = false;
    std::vector<uint8_t*> ring_;        // VRAM, per part: slots x stride (this step's)
    uint8_t* pinned_ = nullptr;         // host, parts x slots x stride
    std::vector<gpu::Event*> copied_;   // per part: the part's last copy (side stream)
    std::vector<gpu::Event*> used_;     // per part: the last group's compute on it (main stream)
    std::vector<int> part_group_;       // per part: the group that last used it, or -1
    std::vector<Group> groups_;
    std::vector<int> experts_;          // groups' experts (per layer ids), back to back
    std::vector<int> layer_first_;
    int staged_ = 0;                    // groups staged so far this step
    int done_queued_ = 0;               // groups whose gpu_done has been queued
    size_t max_groups_ = 0;
    const void** h_tables_ = nullptr;   // pinned host copy of the group tables
    const void** d_tables_ = nullptr;   // device
    const void** d_all_ = nullptr;
    Stats st_;
};

// Device buffers whose size grows with the tokens in a step (activations, the experts'
// intermediate results). Small steps (decode, short prompts) use memory owned here; a large
// step places them in memory obtained for it (lent by the expert cache, or free VRAM), so
// prefill's big scratch does not cost decode any cached experts.
class GpuArena {
public:
    template <class T>
    void add(T*& p, size_t per_token, size_t fixed = 0) {
        bufs_.push_back(Buf{(void**)&p, per_token * sizeof(T), fixed * sizeof(T)});
    }
    void add_raw(void*& p, size_t per_token_bytes, size_t fixed_bytes = 0) {
        bufs_.push_back(Buf{&p, per_token_bytes, fixed_bytes});
    }
    std::vector<size_t> sizes(int T) const;  // bytes per buffer for T tokens
    double bytes(int T) const;
    // Allocate own buffers for T tokens and point every member at them. false: out of VRAM.
    bool own(int T);
    int own_tokens() const { return own_T_; }
    // Point the members at p[0..n) (from sizes(T)), or back at the own buffers.
    void place(const uint8_t* const* p);
    void use_own();
    ~GpuArena();

private:
    struct Buf {
        void** p;
        size_t per_token, fixed;
    };
    std::vector<Buf> bufs_;
    std::vector<void*> own_;
    int own_T_ = 0;
};

// Memory for one large step: free VRAM if there is enough (keeping `reserve`), else lent by
// the cache. release() gives it back. Call both with no GPU work queued.
class GpuStepMemory {
public:
    std::vector<uint8_t*> acquire(const std::vector<size_t>& sizes, GpuExpertCache* cache, double reserve);
    void release();
    ~GpuStepMemory() { release(); }

private:
    std::vector<void*> own_;
    GpuExpertCache* lender_ = nullptr;
};

// After a streamed step: every routed expert ran on the GPU, so the host saw no routing during
// the step. From the routing the GPU published (ids: T*K per MoE layer, lid_stride apart), give
// the cache its usual information: uses (scores), and as offers the experts it lacked, most
// used first, as a step with misses on the CPU would. table: the step's residency snapshot.
// Returns the (token, expert) pairs counted.
uint64_t account_streamed_step(GpuExpertCache* cache, bool adaptive, const int* ids, size_t lid_stride, int n_moe,
                               int E, int T, int K, const void* const* table, std::vector<int>& offers);

// Whether a step of T tokens should stream the missing experts (true) or run them on the CPU.
// Per missing expert: streaming copies it (bytes / h2d) whatever the routing; the CPU reads
// the ones some token routed to (a share 1 - (1 - K/E)^T of them, bytes / ram) and computes
// T*K/E items each (macs per item / cpu_macs). Rates of 0 (not measured) fall back to
// "stream once an expert has a token on average" (T*K >= E).
struct StreamRates {
    double h2d_bps = 0;   // pinned host -> VRAM copy
    double ram_bps = 0;   // CPU reading weights from RAM
    double cpu_macs = 0;  // CPU multiply-adds per second on expert matrices
};
bool prefer_streaming(int T, int K, int E, double expert_bytes, double macs_per_item, const StreamRates& r);

// Ring shape for a link: groups big enough that one group's copy takes ~2 ms (so the fixed
// cost of a group, a handful of kernel launches, stays a few percent), 4 parts so that copy,
// compute and staging of different groups overlap. h2d_bps 0 (not measured): 12 GB/s assumed.
struct StreamRing {
    int parts, slots;
};
StreamRing stream_ring(double h2d_bps, double expert_bytes, int E);

// Tokens per large (streamed) prefill step: enough that each expert gets about one tile of
// work (32 tokens) on average, T = 32 E / K, as a power of two from 256 to 2048. Fewer and the
// tensor-core tiles run part-empty; more only raises the scratch the step borrows.
int stream_chunk(int E, int K);

}  // namespace elserv
