// experts.h - where routed experts come from.
//
// An expert is one contiguous block in the .mc5 file: [gate rows | up rows | down rows].
// Two stores implement the same interface:
//
//   MmapStore   the whole file is mapped; the OS page cache decides what stays resident.
//               Fastest when RAM is plentiful. Prefetch is an OS read-ahead hint.
//
//   CacheStore  a fixed arena of expert slots, filled by I/O threads with positional reads
//               (uncached when the filesystem allows, so the budget is honest and the page
//               cache does not quietly double it). LRU with pinning; demand loads jump the
//               queue, prefetches wait behind them.
//
// Neither store changes a single bit of the model's output: they only change *when*
// bytes arrive. tests/run_tests.sh checks that.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "platform.h"

namespace elserv {

struct ExpertStats {
    uint64_t requests = 0;      // acquire() calls
    uint64_t hits = 0;          // resident and not brought in by a prefetch
    uint64_t prefetch_hits = 0; // resident because a prefetch loaded it in time
    uint64_t late = 0;          // prefetch issued but still in flight at acquire()
    uint64_t misses = 0;        // not resident, loaded on demand
    uint64_t loads = 0, prefetch_loads = 0, wasted_prefetch = 0;
    uint64_t bytes_read = 0;
    double wait_s = 0;          // time compute threads spent blocked on I/O
};

class ExpertStore {
   public:
    virtual ~ExpertStore() = default;
    // Start loading these (demand priority) without blocking.
    virtual void request(const int* keys, int n) = 0;
    // Low-priority speculative load; may be dropped if no slot is evictable.
    virtual void prefetch(const int* keys, int n) = 0;
    // Block until resident, pin, return pointer to the expert block.
    virtual const uint8_t* acquire(int key) = 0;
    virtual void release(int key) = 0;
    // How many experts may be pinned at once (INT32_MAX = unlimited).
    virtual int capacity() const = 0;
    virtual const char* name() const = 0;
    virtual double resident_bytes() const = 0;
    // False once a prefetch can no longer help (every expert already resident). The caller
    // then skips predicting altogether: on a warm machine the predictor is pure overhead.
    virtual bool prefetch_useful() const { return true; }
    ExpertStats stats;
};

class MmapStore : public ExpertStore {
   public:
    MmapStore(const uint8_t* base, uint64_t offset, uint64_t stride, uint64_t bytes, int nkeys, bool advise);
    ~MmapStore() override;
    // Read the whole expert region into the page cache in the background (big sequential
    // hints at disk speed). Once done, nothing is left to predict and prefetch_useful()
    // turns false. Only call when the file fits in RAM (that is when mmap mode is picked).
    void warm_all();
    void request(const int*, int) override {}
    void prefetch(const int* keys, int n) override;
    const uint8_t* acquire(int key) override;
    void release(int) override {}
    int capacity() const override { return INT32_MAX; }
    const char* name() const override { return "mmap"; }
    double resident_bytes() const override { return 0; }
    bool prefetch_useful() const override { return advise_ && unseen_ > 0 && !warm_done_.load(std::memory_order_relaxed); }

   private:
    const uint8_t* base_;
    uint64_t off_, stride_, bytes_;
    bool advise_;
    // mmap mode is chosen only when the file fits in RAM, so an expert read once stays in
    // the page cache. Hinting it again is a wasted syscall: on Windows each
    // PrefetchVirtualMemory walks the 1.8 MB range, ~540 calls/token = half of decode time.
    std::vector<uint8_t> seen_;
    int unseen_;
    std::thread warm_;
    std::atomic<bool> warm_stop_{false}, warm_done_{false};
};

class CacheStore : public ExpertStore {
   public:
    CacheStore(const std::string& path, uint64_t offset, uint64_t stride, uint64_t bytes,
               int nkeys, int nslots, int io_threads, bool direct);
    ~CacheStore() override;
    void request(const int* keys, int n) override;
    void prefetch(const int* keys, int n) override;
    const uint8_t* acquire(int key) override;
    void release(int key) override;
    int capacity() const override { return nslots_; }
    const char* name() const override { return direct_ ? "stream(direct)" : "stream"; }
    double resident_bytes() const override { return (double)nslots_ * stride_; }
    // Pin a set of experts permanently (e.g. a measured hot set). Returns how many fit.
    int pin_permanent(const std::vector<int>& keys);

   private:
    enum : uint8_t { EMPTY, LOADING, READY };
    int slot_for_locked(int key, bool speculative);  // -1 if none evictable
    void io_loop();

    File file_;
    bool direct_ = false;
    uint64_t off_, stride_, bytes_;
    int nkeys_, nslots_;
    uint8_t* arena_ = nullptr;
    std::vector<int32_t> key_slot_, slot_key_;
    std::vector<uint8_t> state_, from_prefetch_, permanent_, fresh_;  // fresh: loaded, never acquired
    std::vector<int32_t> ref_;
    std::vector<uint64_t> stamp_;
    uint64_t clock_ = 0;

    std::mutex mu_;
    std::condition_variable ready_cv_, io_cv_;
    std::deque<std::pair<int, int>> queue_;  // (key, slot)
    std::vector<std::thread> io_;
    bool stop_ = false;
};

}  // namespace elserv
