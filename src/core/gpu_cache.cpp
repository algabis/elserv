// gpu_cache.cpp - see gpu_cache.h.
#include "gpu_cache.h"
#include <algorithm>
#include <cstring>
#include "common.h"
#include "diag.h"

namespace elserv {

int cache_uploads_in_flight(double h2d_bps, double expert_bytes) {
    // About 10 ms of the link's bandwidth (a decode step takes 10-30 ms): enough that a burst
    // of misses (a new topic, the start of a prompt) is admitted within a step or two, and
    // pinned staging stays bounded (one expert each). Measured on Qwen3.6 (10,240 experts, an
    // 8 GB GPU, 27 GB/s): 32 in flight served 41% of expert work on a short prompt, 128 served 68%.
    const double bps = h2d_bps > 0 ? h2d_bps : 12e9;
    const int n = (int)std::lround(bps * 0.010 / std::max(1.0, expert_bytes));
    return std::max(16, std::min(n, 256));
}


GpuExpertCache::GpuExpertCache(int nkeys, const Source& src, int uploads_in_flight)
    : nkeys_(nkeys), src_(src), ptr_(nkeys, nullptr), score_(nkeys, 0.f), key_slot_(nkeys, -1),
      jobs_(std::max(1, uploads_in_flight)) {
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

int GpuExpertCache::fill(int max_slots, const std::vector<int>& initial, double reserve, int unit_slots) {
    const int chunk = unit_ = std::max(1, unit_slots);
    std::vector<uint8_t> buf(src_.map ? 0 : ((src_.bytes + 4095) & ~(size_t)4095));
    while ((int)slot_key_.size() < max_slots) {
        const int n = std::min(chunk, max_slots - (int)slot_key_.size());
        if (gpu::vram_free() - (double)n * src_.stride < reserve) break;
        uint8_t* b = (uint8_t*)gpu::alloc((size_t)n * src_.stride);
        if (!b) break;
        blocks_.push_back(b);
        block_first_.push_back((int)slot_key_.size());
        block_slots_.push_back(n);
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
        for (int j = 0; j < (int)jobs_.size(); j++)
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
    refill();
}

void GpuExpertCache::refill() {
    // Free slots (after give_back, or never filled) take the best-scoring experts not in VRAM,
    // through the same bounded uploads as any admission, instead of waiting for misses.
    if (!lent_.empty()) return;
    int free_slots = 0, idle = 0;
    for (int k : slot_key_) free_slots += k == -1;
    if (free_slots == 0) return;
    for (const Job& j : jobs_) idle += j.state.load(std::memory_order_acquire) == 0;
    const int n = std::min(free_slots, idle);
    if (n == 0) return;
    std::vector<int> cand;
    for (int k = 0; k < nkeys_; k++)
        if (key_slot_[k] < 0 && score_[k] > 0) cand.push_back(k);
    auto better = [&](int a, int b) { return score_[a] != score_[b] ? score_[a] > score_[b] : a < b; };
    if ((int)cand.size() > n) {
        std::partial_sort(cand.begin(), cand.begin() + n, cand.end(), better);
        cand.resize(n);
    } else {
        std::sort(cand.begin(), cand.end(), better);
    }
    if (!cand.empty()) admit(cand.data(), (int)cand.size());
}

void GpuExpertCache::finish_jobs() {
    // every upload in flight lands and becomes visible now (deterministic: lend() is called at
    // fixed points of a run, never depending on timing)
    for (Job& j : jobs_) {
        if (j.state.load(std::memory_order_acquire) == 0) continue;
        while (j.state.load(std::memory_order_acquire) != 2) std::this_thread::yield();
        gpu::wait(j.done);
        slot_key_[j.slot] = j.key;
        ptr_[j.key] = slot_ptr_[j.slot];
        resident_++;
        st_.completed++;
        j.state.store(0, std::memory_order_release);
    }
}

std::vector<uint8_t*> GpuExpertCache::lend(const std::vector<size_t>& sizes) {
    std::vector<uint8_t*> out;
    if (!lent_.empty() || blocks_.empty()) return out;
    finish_jobs();
    // blocks by the use their experts get, least first
    const int nb = (int)blocks_.size();
    std::vector<double> score(nb, 0);
    for (int b = 0; b < nb; b++)
        for (int s = block_first_[b]; s < block_first_[b] + block_slots_[b]; s++)
            if (slot_key_[s] >= 0) score[b] += score_[slot_key_[s]];
    std::vector<int> order(nb);
    for (int b = 0; b < nb; b++) order[b] = b;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] < score[b]; });
    // largest sizes first, first fit into the blocks taken so far; take one more block until all fit
    std::vector<int> by_size(sizes.size());
    for (size_t i = 0; i < sizes.size(); i++) by_size[i] = (int)i;
    std::stable_sort(by_size.begin(), by_size.end(), [&](int a, int b) { return sizes[a] > sizes[b]; });
    auto al = [](size_t x) { return (x + 255) & ~(size_t)255; };
    std::vector<uint8_t*> ptr(sizes.size());
    for (int taken = 1; taken <= nb; taken++) {
        std::vector<size_t> used(taken, 0);
        bool fits = true;
        for (int i : by_size) {
            int at = -1;
            for (int k = 0; k < taken && at < 0; k++)
                if (used[k] + al(sizes[i]) <= (size_t)block_slots_[order[k]] * src_.stride) at = k;
            if (at < 0) { fits = false; break; }
            ptr[i] = (uint8_t*)blocks_[order[at]] + used[at];
            used[at] += al(sizes[i]);
        }
        if (!fits) continue;
        for (int k = 0; k < taken; k++) {
            const int b = order[k];
            for (int s = block_first_[b]; s < block_first_[b] + block_slots_[b]; s++) {
                const int key = slot_key_[s];
                if (key >= 0) {
                    ptr_[key] = nullptr;
                    key_slot_[key] = -1;
                    resident_--;
                }
                slot_key_[s] = -3;  // lent: neither free nor a victim
            }
            lent_.push_back(b);
        }
        diag::log("gpucache", "lent %d of %d blocks (%s) for a large step", taken, nb,
                  human_bytes((double)taken * unit_bytes()).c_str());
        return ptr;
    }
    return out;
}

void GpuExpertCache::give_back() {
    for (int b : lent_)
        for (int s = block_first_[b]; s < block_first_[b] + block_slots_[b]; s++) slot_key_[s] = -1;
    lent_.clear();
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

// ---------------------------------------------------------------- GpuExpertStream

#include <cmath>
#include "threadpool.h"

namespace elserv {

GpuExpertStream::GpuExpertStream(const GpuExpertCache::Source& src, int E, int max_layers, int parts, int slots)
    : src_(src), E_(E), parts_(parts), slots_(slots) {
    const size_t part_bytes = (size_t)slots_ * src_.stride;
    pinned_ = (uint8_t*)gpu::host_alloc(part_bytes * parts_ + 4096);  // +4096: direct reads round up
    max_groups_ = (size_t)max_layers * ((E_ + slots_ - 1) / slots_);
    d_tables_ = (const void**)gpu::alloc(max_groups_ * E_ * sizeof(void*));
    d_all_ = (const void**)gpu::alloc((size_t)E_ * sizeof(void*));
    h_tables_ = (const void**)gpu::host_alloc(max_groups_ * E_ * sizeof(void*));
    if (!pinned_ || !d_tables_ || !d_all_ || !h_tables_) return;
    for (int p = 0; p < parts_; p++) {
        copied_.push_back(gpu::event_create());
        used_.push_back(gpu::event_create());
    }
    std::vector<const void*> all(E_, d_all_);  // only tested for non-null
    gpu::upload(d_all_, all.data(), all.size() * sizeof(void*));
    ok_ = true;
    diag::log("gpustream", "ring %d x %d experts (%s per step), up to %zu groups a step", parts_, slots_,
              human_bytes((double)part_bytes * parts_).c_str(), max_groups_);
}

GpuExpertStream::~GpuExpertStream() {
    gpu::sync_side();
    gpu::sync();
    for (gpu::Event* e : copied_) gpu::event_destroy(e);
    for (gpu::Event* e : used_) gpu::event_destroy(e);
    gpu::free(d_tables_);
    gpu::free(d_all_);
    gpu::host_free(pinned_);
    gpu::host_free(h_tables_);
}

void GpuExpertStream::add_layer(int m, int key0, const std::vector<int>& experts) {
    if (m == 0) {
        groups_.clear();
        experts_.clear();
        layer_first_.clear();
    }
    layer_first_.push_back((int)groups_.size());
    for (size_t i = 0; i < experts.size(); i += slots_) {
        Group g;
        g.layer = m;
        g.key0 = key0;
        g.first = (int)experts_.size();
        g.n = (int)std::min(experts.size() - i, (size_t)slots_);
        g.part = (int)(groups_.size() % parts_);
        experts_.insert(experts_.end(), experts.begin() + i, experts.begin() + i + g.n);
        groups_.push_back(g);
    }
}

void GpuExpertStream::finish_plan() {
    layer_first_.push_back((int)groups_.size());
    if (groups_.size() > max_groups_) die("gpu stream: %zu groups > %zu", groups_.size(), max_groups_);
    memset(h_tables_, 0, groups_.size() * E_ * sizeof(void*));
    for (size_t g = 0; g < groups_.size(); g++) {
        const Group& G = groups_[g];
        for (int i = 0; i < G.n; i++)
            h_tables_[g * E_ + experts_[G.first + i]] = ring_[G.part] + (size_t)i * src_.stride;
    }
    if (!groups_.empty()) gpu::h2d(d_tables_, h_tables_, groups_.size() * E_ * sizeof(void*));
    staged_ = 0;
    done_queued_ = 0;
    st_.steps++;
}

void GpuExpertStream::stage(int g, ThreadPool& pool) {
    const Group& G = groups_[g];
    const size_t part_off = (size_t)G.part * slots_ * src_.stride;
    {
        // The part's previous copy must be out of the pinned buffer before it is overwritten.
        ELSERV_TIMED("op.gpu.stream_wait", 0);
        const double t0 = now_s();
        if (!gpu::query(copied_[G.part])) gpu::wait(copied_[G.part]);
        st_.wait_s += now_s() - t0;
    }
    {
        ELSERV_TIMED("op.gpu.stream_stage", (double)G.n * src_.bytes);
        const double t0 = now_s();
        const size_t rd = src_.map || !src_.file->direct() ? src_.bytes : ((src_.bytes + 4095) & ~(size_t)4095);
        if (rd > src_.stride) die("gpu stream: direct reads of %zu bytes overlap the %llu-byte slots", rd,
                                  (unsigned long long)src_.stride);
        pool.run(G.n, [&](int i, int) {
            const uint64_t off = src_.off0 + (uint64_t)(G.key0 + experts_[G.first + i]) * src_.stride;
            uint8_t* dst = pinned_ + part_off + (size_t)i * src_.stride;
            if (src_.map) memcpy(dst, src_.map + off, src_.bytes);
            else src_.file->read_at(dst, rd, off);
        });
        st_.stage_s += now_s() - t0;
    }
    // The ring part may still be read by the group that used it before: the copy waits for it.
    gpu::upload_side(ring_[G.part], pinned_ + part_off, (size_t)(G.n - 1) * src_.stride + src_.bytes,
                     used_[G.part], copied_[G.part]);
    st_.experts += G.n;
    st_.bytes += (double)G.n * src_.bytes;
}

void GpuExpertStream::pump(int g, ThreadPool& pool) {
    const int n = (int)groups_.size();
    // A group may be staged once the group before it on the same part has had its compute
    // queued (so the copy can be ordered after it).
    while (staged_ < n && (staged_ <= g || staged_ - parts_ < done_queued_)) {
        if (staged_ >= parts_ && staged_ - parts_ >= done_queued_) die("gpu stream: group %d staged out of order", staged_);
        stage(staged_++, pool);
    }
}

void GpuExpertStream::queue_layer(int m, const void* const* table, int base, const Moe& a, float* out,
                                  ThreadPool& pool) {
    if (table)
        gpu::moe_experts(a.t, table, base, a.ids, a.w, a.T, a.K, a.X, nullptr, a.Hd, a.MI, a.gu_bytes, a.eg, a.eh, a.ey,
                         nullptr);
    gpu::label("streamed");
    for (int g = first_group(m); g < first_group(m + 1); g++) {
        pump(g, pool);
        gpu_wait(g);
        gpu::moe_experts(a.t, group_table(g), 0, a.ids, a.w, a.T, a.K, a.X, nullptr, a.Hd, a.MI, a.gu_bytes, a.eg, a.eh,
                         a.ey, nullptr);
        gpu_done(g);
        gpu::flush();
    }
    gpu::label("experts");
    gpu::moe_combine(a.ey, a.w, a.ids, all_table(), 0, a.T, a.K, a.Hd, out);
    gpu::flush();
}

uint64_t account_streamed_step(GpuExpertCache* cache, bool adaptive, const int* ids, size_t lid_stride, int n_moe,
                               int E, int T, int K, const void* const* table, std::vector<int>& offers) {
    std::vector<int> keys((size_t)T * K), count(E);
    for (int m = 0; m < n_moe; m++) {
        const int base = m * E;
        const int* li = ids + (size_t)m * lid_stride;
        std::fill(count.begin(), count.end(), 0);
        int served = 0;
        for (int i = 0; i < T * K; i++) {
            keys[i] = base + li[i];
            count[li[i]]++;
            if (table[keys[i]]) served++;
        }
        if (!cache) continue;
        cache->use(keys.data(), T * K, served);
        if (!adaptive) continue;
        std::vector<int> miss;
        for (int e = 0; e < E; e++)
            if (count[e] && !table[base + e]) miss.push_back(base + e);
        std::stable_sort(miss.begin(), miss.end(), [&](int a, int b) { return count[a - base] > count[b - base]; });
        offers.insert(offers.end(), miss.begin(), miss.end());
    }
    return (uint64_t)n_moe * T * K;
}

void GpuExpertStream::gpu_wait(int g) { gpu::stream_wait(copied_[groups_[g].part]); }

void GpuExpertStream::gpu_done(int g) {
    gpu::record(used_[groups_[g].part]);
    done_queued_ = g + 1;
}

bool prefer_streaming(int T, int K, int E, double expert_bytes, double macs_per_item, const StreamRates& r) {
    if (r.h2d_bps <= 0 || r.ram_bps <= 0 || r.cpu_macs <= 0) return (int64_t)T * K >= E;
    const double p = (double)K / E;
    const double touched = 1.0 - std::pow(1.0 - p, T);
    const double stream = expert_bytes / r.h2d_bps;
    const double cpu = touched * expert_bytes / r.ram_bps + (double)T * p * macs_per_item / r.cpu_macs;
    return stream < cpu;
}

int stream_chunk(int E, int K) {
    const int want = 32 * E / std::max(1, K);
    int T = 256;
    while (T < want && T < 2048) T *= 2;
    return T;
}

// ---------------------------------------------------------------- GpuArena, GpuStepMemory

static size_t al256(size_t x) { return (x + 255) & ~(size_t)255; }

std::vector<size_t> GpuArena::sizes(int T) const {
    std::vector<size_t> v;
    for (const Buf& b : bufs_) v.push_back(al256(b.per_token * (size_t)T + b.fixed));
    return v;
}

double GpuArena::bytes(int T) const {
    double s = 0;
    for (size_t x : sizes(T)) s += (double)x;
    return s;
}

bool GpuArena::own(int T) {
    for (void* p : own_) gpu::free(p);
    own_.clear();
    for (size_t sz : sizes(T)) {
        void* p = gpu::alloc(sz);
        if (!p) return false;
        own_.push_back(p);
    }
    own_T_ = T;
    use_own();
    return true;
}

void GpuArena::place(const uint8_t* const* p) {
    for (size_t i = 0; i < bufs_.size(); i++) *bufs_[i].p = (void*)p[i];
}

void GpuArena::use_own() {
    for (size_t i = 0; i < bufs_.size() && i < own_.size(); i++) *bufs_[i].p = own_[i];
}

GpuArena::~GpuArena() {
    for (void* p : own_) gpu::free(p);
}

std::vector<uint8_t*> GpuStepMemory::acquire(const std::vector<size_t>& sizes, GpuExpertCache* cache, double reserve) {
    release();
    double total = 0;
    for (size_t x : sizes) total += (double)al256(x);
    std::vector<uint8_t*> out;
    static const bool borrow_only = getenv("ELSERV_GPU_BORROW_ONLY") != nullptr;  // tests: always lend
    if (!borrow_only && gpu::vram_free() - total >= reserve) {
        for (size_t x : sizes) {
            void* p = gpu::alloc(al256(x));
            if (!p) {
                release();
                out.clear();
                break;
            }
            own_.push_back(p);
            out.push_back((uint8_t*)p);
        }
        if (!out.empty()) return out;
    }
    if (cache) {
        out = cache->lend(sizes);
        if (!out.empty()) lender_ = cache;
    }
    return out;
}

void GpuStepMemory::release() {
    for (void* p : own_) gpu::free(p);
    own_.clear();
    if (lender_) lender_->give_back();
    lender_ = nullptr;
}

StreamRing stream_ring(double h2d_bps, double expert_bytes, int E) {
    static const int env = getenv("ELSERV_GPU_STREAM_SLOTS") ? atoi(getenv("ELSERV_GPU_STREAM_SLOTS")) : 0;
    const double bps = h2d_bps > 0 ? h2d_bps : 12e9;
    int slots = env > 0 ? env : (int)std::lround(bps * 2e-3 / expert_bytes);
    slots = std::max(4, std::min(slots, E));
    return StreamRing{4, slots};
}

}  // namespace elserv
