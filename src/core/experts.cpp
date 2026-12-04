// experts.cpp - mmap and streaming expert stores.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "experts.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include "common.h"

namespace elserv {

// ------------------------------------------------------------------ mmap

MmapStore::MmapStore(const uint8_t* base, uint64_t offset, uint64_t stride, uint64_t bytes, bool advise)
    : base_(base), off_(offset), stride_(stride), bytes_(bytes), advise_(advise) {}

void MmapStore::prefetch(const int* keys, int n) {
    if (!advise_) return;
    for (int i = 0; i < n; i++) {
        uintptr_t p = (uintptr_t)(base_ + off_ + (uint64_t)keys[i] * stride_);
        uintptr_t pg = p & ~(uintptr_t)4095;
        madvise((void*)pg, bytes_ + (p - pg), MADV_WILLNEED);
    }
}

const uint8_t* MmapStore::acquire(int key) {
    stats.requests++;
    stats.hits++;  // the page cache does not tell us; report as resident
    return base_ + off_ + (uint64_t)key * stride_;
}

// ------------------------------------------------------------------ streaming cache

CacheStore::CacheStore(const std::string& path, uint64_t offset, uint64_t stride, uint64_t bytes,
                       int nkeys, int nslots, int io_threads, bool direct)
    : off_(offset), stride_(stride), bytes_(bytes), nkeys_(nkeys), nslots_(nslots) {
    if (nslots_ < 1) die("expert cache needs at least one slot");
#ifdef O_DIRECT
    if (direct) {
        fd_ = open(path.c_str(), O_RDONLY | O_DIRECT);
        direct_ = fd_ >= 0 && (offset % 4096 == 0) && (stride % 4096 == 0);
        if (fd_ >= 0 && !direct_) { close(fd_); fd_ = -1; }
    }
#else
    (void)direct;
#endif
    if (fd_ < 0) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) die("cannot open %s", path.c_str());
#if defined(POSIX_FADV_RANDOM)
        posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#elif defined(__APPLE__)
        fcntl(fd_, F_NOCACHE, 1);  // macOS: closest thing to O_DIRECT
#endif
    }
    size_t want = (size_t)nslots_ * stride_;
    arena_ = (uint8_t*)aligned_alloc(4096, (want + 4095) / 4096 * 4096);
    if (!arena_) die("cannot allocate %s for the expert cache", human_bytes(want).c_str());
#ifdef MADV_HUGEPAGE
    madvise(arena_, want, MADV_HUGEPAGE);
#endif
    key_slot_.assign(nkeys_, -1);
    slot_key_.assign(nslots_, -1);
    state_.assign(nslots_, EMPTY);
    from_prefetch_.assign(nslots_, 0);
    permanent_.assign(nslots_, 0);
    fresh_.assign(nslots_, 0);
    ref_.assign(nslots_, 0);
    stamp_.assign(nslots_, 0);
    for (int i = 0; i < std::max(1, io_threads); i++) io_.emplace_back([this] { io_loop(); });
}

CacheStore::~CacheStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    io_cv_.notify_all();
    for (auto& t : io_) t.join();
    free(arena_);
    if (fd_ >= 0) close(fd_);
}

int CacheStore::slot_for_locked(int key, bool speculative) {
    int best = -1;
    uint64_t best_stamp = UINT64_MAX;
    for (int s = 0; s < nslots_; s++) {
        if (state_[s] == EMPTY) { best = s; break; }
        if (ref_[s] > 0 || state_[s] == LOADING || permanent_[s]) continue;
        // A speculative load never evicts an expert that a prefetch brought in and nobody
        // has used yet: prefetches must not cannibalise each other.
        if (speculative && from_prefetch_[s]) continue;
        if (stamp_[s] < best_stamp) { best_stamp = stamp_[s]; best = s; }
    }
    if (best < 0) return -1;
    if (slot_key_[best] >= 0) {
        if (from_prefetch_[best]) stats.wasted_prefetch++;
        key_slot_[slot_key_[best]] = -1;
    }
    slot_key_[best] = key;
    key_slot_[key] = best;
    state_[best] = LOADING;
    from_prefetch_[best] = speculative;
    fresh_[best] = 1;
    stamp_[best] = ++clock_;
    return best;
}

void CacheStore::request(const int* keys, int n) {
    std::unique_lock<std::mutex> lk(mu_);
    bool queued = false;
    for (int i = 0; i < n; i++) {
        int k = keys[i];
        int s = key_slot_[k];
        if (s >= 0) {
            // Already resident or in flight. If its read is still queued behind
            // prefetches, promote it to the front.
            if (state_[s] == LOADING) {
                for (auto it = queue_.begin(); it != queue_.end(); ++it)
                    if (it->first == k) { auto j = *it; queue_.erase(it); queue_.push_front(j); break; }
            }
            continue;
        }
        while ((s = slot_for_locked(k, false)) < 0) ready_cv_.wait(lk);  // all slots pinned
        queue_.push_front({k, s});
        stats.loads++;
        queued = true;
    }
    if (queued) io_cv_.notify_all();
}

void CacheStore::prefetch(const int* keys, int n) {
    std::lock_guard<std::mutex> lk(mu_);
    bool queued = false;
    for (int i = 0; i < n; i++) {
        int k = keys[i];
        if (key_slot_[k] >= 0) { stamp_[key_slot_[k]] = ++clock_; continue; }
        int s = slot_for_locked(k, true);
        if (s < 0) break;
        queue_.push_back({k, s});
        stats.prefetch_loads++;
        queued = true;
    }
    if (queued) io_cv_.notify_all();
}

const uint8_t* CacheStore::acquire(int key) {
    std::unique_lock<std::mutex> lk(mu_);
    stats.requests++;
    int s = key_slot_[key];
    if (s < 0) {
        lk.unlock();
        request(&key, 1);
        lk.lock();
        s = key_slot_[key];
    }
    // Classify by how the bytes got here, not by whether they are here now: an expert
    // that request() fetched a moment ago is a miss even if its read already landed.
    if (!fresh_[s]) stats.hits++;
    else if (!from_prefetch_[s]) stats.misses++;
    else if (state_[s] == READY) stats.prefetch_hits++;
    else stats.late++;
    fresh_[s] = 0;
    if (state_[s] != READY) {
        double t0 = now_s();
        ready_cv_.wait(lk, [&] { s = key_slot_[key]; return s >= 0 && state_[s] == READY; });
        stats.wait_s += now_s() - t0;
    }
    from_prefetch_[s] = 0;
    ref_[s]++;
    stamp_[s] = ++clock_;
    return arena_ + (size_t)s * stride_;
}

void CacheStore::release(int key) {
    std::lock_guard<std::mutex> lk(mu_);
    int s = key_slot_[key];
    if (s >= 0 && ref_[s] > 0 && --ref_[s] == 0) ready_cv_.notify_all();
}

int CacheStore::pin_permanent(const std::vector<int>& keys) {
    int pinned = 0;
    for (int k : keys) {
        if (pinned >= nslots_ / 2) break;  // always leave room to stream
        request(&k, 1);
        acquire(k);
        std::lock_guard<std::mutex> lk(mu_);
        int s = key_slot_[k];
        permanent_[s] = 1;
        ref_[s]--;
        pinned++;
    }
    return pinned;
}

void CacheStore::io_loop() {
    while (true) {
        std::pair<int, int> job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            io_cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            job = queue_.front();
            queue_.pop_front();
        }
        const uint64_t off = off_ + (uint64_t)job.first * stride_;
        uint8_t* dst = arena_ + (size_t)job.second * stride_;
        const size_t len = direct_ ? stride_ : bytes_;
        size_t done = 0;
        while (done < len) {
            ssize_t r = pread(fd_, dst + done, len - done, off + done);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) die("expert read failed at offset %llu", (unsigned long long)(off + done));
            done += (size_t)r;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            state_[job.second] = READY;
            stats.bytes_read += len;
        }
        ready_cv_.notify_all();
    }
}

}  // namespace elserv
