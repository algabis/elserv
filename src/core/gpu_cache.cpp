// gpu_cache.cpp - see gpu_cache.h.
#include "gpu_cache.h"
#include <algorithm>
#include <cstring>
#include "common.h"
#include "diag.h"

namespace elserv {

// Uploads in flight at most (~230 MB of pinned staging for 1.8 MB experts). Qwen3.6 misses
// ~190 experts a token at first: with 32 the cache took hundreds of tokens to fill and served
// 41% of expert work on a short prompt where 128 serves 68%. MiniCPM5 is unchanged.
static constexpr int kJobs = 128;

GpuExpertCache::GpuExpertCache(int nkeys, const Source& src)
    : nkeys_(nkeys), src_(src), ptr_(nkeys, nullptr), score_(nkeys, 0.f), key_slot_(nkeys, -1), jobs_(kJobs) {
    const size_t sb = (src_.bytes + 4095) & ~(size_t)4095;
    for (Job& j : jobs_) {
        j.staging = (uint8_t*)gpu::host_alloc(sb);
        j.after = gpu::event_create();
        j.done = gpu::event_create();
    }
    // Halve the scores every 4 uses per key: often enough to follow the prompt, rarely enough
    // that with many experts (10,240 in Qwen3.6) a score is a count and not noise.
    decay_every_ = std::max<uint64_t>(4096, 4ull * (uint64_t)nkeys);
    thread_ = std::thread([this] { worker(); });
}

GpuExpertCache::~GpuExpertCache() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    gpu::sync_side();
    for (Job& j : jobs_) {
        gpu::host_free(j.staging);
        gpu::event_destroy(j.after);
        gpu::event_destroy(j.done);
    }
    for (void* b : blocks_) gpu::free(b);
}

int GpuExpertCache::fill(int max_slots, const std::vector<int>& initial, double reserve) {
    const int chunk = 64;
    std::vector<uint8_t> buf(src_.map ? 0 : ((src_.bytes + 4095) & ~(size_t)4095));
    while ((int)slot_key_.size() < max_slots) {
        const int n = std::min(chunk, max_slots - (int)slot_key_.size());
        if (gpu::vram_free() - (double)n * src_.stride < reserve) break;
        uint8_t* b = (uint8_t*)gpu::alloc((size_t)n * src_.stride);
        if (!b) break;
        blocks_.push_back(b);
        for (int i = 0; i < n; i++) {
            slot_key_.push_back(-1);
            slot_ptr_.push_back(b + (size_t)i * src_.stride);
        }
    }
    int s = 0;
    for (int key : initial) {
        if (s >= (int)slot_key_.size()) break;
        if (key < 0 || key >= nkeys_ || key_slot_[key] >= 0) continue;
        const uint64_t off = src_.off0 + (uint64_t)key * src_.stride;
        const uint8_t* p = src_.map + off;
        if (!src_.map) {
            src_.file->read_at(buf.data(), src_.file->direct() ? buf.size() : src_.bytes, off);
            p = buf.data();
        }
        gpu::upload(slot_ptr_[s], p, src_.bytes);
        slot_key_[s] = key;
        key_slot_[key] = s;
        ptr_[key] = slot_ptr_[s];
        resident_++;
        s++;
    }
    diag::log("gpucache", "%d slots (%s), %d filled", (int)slot_key_.size(),
              human_bytes((double)slot_key_.size() * src_.stride).c_str(), resident_);
    return (int)slot_key_.size();
}

void GpuExpertCache::use(const int* keys, int n, int served) {
    for (int i = 0; i < n; i++) score_[keys[i]] += 1.f;
    st_.uses += n;
    st_.hits += served;
    since_decay_ += n;
    if (since_decay_ >= decay_every_) {  // halve every score: recent use counts most
        since_decay_ = 0;
        for (float& s : score_) s *= 0.5f;
    }
}

void GpuExpertCache::admit(const int* keys, int n) {
    if (slot_key_.empty()) return;
    for (int i = 0; i < n; i++) {
        const int key = keys[i];
        if (key_slot_[key] >= 0) continue;  // resident or already on its way
        int jb = -1;
        for (int j = 0; j < kJobs; j++)
            if (jobs_[j].state.load(std::memory_order_acquire) == 0) { jb = j; break; }
        if (jb < 0) { st_.busy++; return; }
        // victim: the lowest-scoring resident (a free slot first)
        int victim = -1;
        float best = 0;
        for (int s = 0; s < (int)slot_key_.size(); s++) {
            const int k = slot_key_[s];
            if (k == -1) { victim = s; best = -1; break; }  // free
            if (k < 0) continue;  // being filled
            if (victim < 0 || score_[k] < best) { victim = s; best = score_[k]; }
        }
        if (victim < 0) return;
        if (best >= 0 && score_[key] <= best) { st_.rejected++; continue; }
        const int old = slot_key_[victim];
        if (old >= 0) {  // stops being used now; the copy waits for work already queued
            ptr_[old] = nullptr;
            key_slot_[old] = -1;
            resident_--;
        }
        slot_key_[victim] = -2;  // being filled
        key_slot_[key] = victim;
        Job& j = jobs_[jb];
        j.key = key;
        j.slot = victim;
        j.round = round_;
        gpu::record(j.after);
        j.state.store(1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(jb);
        }
        cv_.notify_one();
        st_.admitted++;
    }
}

void GpuExpertCache::poll() {
    // Uploads admitted two or more polls ago become visible now (waiting if one is somehow
    // still copying: it has had a whole step), the newer ones next time. Which experts run
    // where then depends only on the routing history, never on timing: runs repeat exactly.
    for (Job& j : jobs_) {
        if (j.state.load(std::memory_order_acquire) == 0 || j.round > round_ - 2) continue;
        while (j.state.load(std::memory_order_acquire) != 2) std::this_thread::yield();
        if (!gpu::query(j.done)) {
            ELSERV_TIMED("op.gpu.cache_wait", 0);
            gpu::wait(j.done);
        }
        slot_key_[j.slot] = j.key;
        ptr_[j.key] = slot_ptr_[j.slot];
        resident_++;
        st_.completed++;
        j.state.store(0, std::memory_order_release);
    }
    round_++;
}

void GpuExpertCache::worker() {
    prefer_performance_thread();
    for (;;) {
        int jb;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            jb = queue_.front();
            queue_.pop_front();
        }
        Job& j = jobs_[jb];
        const uint64_t off = src_.off0 + (uint64_t)j.key * src_.stride;
        if (src_.map) memcpy(j.staging, src_.map + off, src_.bytes);
        else src_.file->read_at(j.staging, src_.file->direct() ? ((src_.bytes + 4095) & ~(size_t)4095) : src_.bytes, off);
        gpu::upload_side(slot_ptr_[j.slot], j.staging, src_.bytes, j.after, j.done);
        j.state.store(2, std::memory_order_release);
    }
}

}  // namespace elserv
