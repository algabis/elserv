// threadpool.h - persistent workers with dynamic task claiming.
//
// run(n, fn) calls fn(task, thread) for task in [0, n) across all threads (the caller
// participates) and returns when every task is done. Which thread runs a task is not
// deterministic; that is fine because a task always writes the same outputs with the
// same arithmetic.
//
// set_active(k) runs later jobs on the first k threads only; the rest sleep. Decode on a
// hybrid CPU is fastest on the performance cores alone (every job waits for its slowest
// thread), while prefill has enough work per job to use every core.
#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "diag.h"
#include "platform.h"

namespace elserv {

class ThreadPool {
   public:
    explicit ThreadPool(int nthreads) : n_(nthreads < 1 ? 1 : nthreads), active_(n_) {
        for (int i = 1; i < n_; i++) workers_.emplace_back([this, i] { loop(i); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_++;
        }
        cv_.notify_all();
        idle_cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    int size() const { return n_; }
    int active() const { return active_; }
    // Call between jobs, from the thread that calls run(). Threads outside the active set
    // park on their own condition variable, so jobs do not keep waking them.
    void set_active(int k) {
        k = k < 1 ? 1 : (k > n_ ? n_ : k);
        if (k == active_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            active_ = k;
        }
        idle_cv_.notify_all();
    }

    template <class F>
    void run(int ntasks, F&& fn) {
        if (ntasks <= 0) return;
        const int na = active_;
        diag::PoolStats& st = diag::pool();
        const int ph = diag::phase();
        const double t0 = now_s();
        st.jobs[ph]++;
        st.tasks[ph] += (uint64_t)ntasks;
        if (na == 1 || ntasks == 1) {
            for (int t = 0; t < ntasks; t++) fn(t, 0);
            st.seconds[ph] += now_s() - t0;
            return;
        }
        std::function<void(int, int)> f = fn;
        job_ = &f;
        ntasks_ = ntasks;
        job_active_.store(na, std::memory_order_relaxed);
        next_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_++;
        }
        cv_.notify_all();
        work(0);
        const double t_mine = now_s();
        // Spin briefly, then sleep: tasks here last microseconds to milliseconds.
        int spins = 0;
        while (done_.load(std::memory_order_acquire) < na - 1) {
            if (++spins > 2000) std::this_thread::yield();
        }
        job_ = nullptr;
        const double t_end = now_s();
        st.seconds[ph] += t_end - t0;
        st.straggler_s[ph] += t_end - t_mine;
    }

   private:
    void work(int tid) {
        while (true) {
            int t = next_.fetch_add(1, std::memory_order_relaxed);
            if (t >= ntasks_) break;
            (*job_)(t, tid);
        }
    }
    void loop(int tid) {
        prefer_performance_thread();
        uint64_t seen = 0;
        while (true) {
            // Spin on the generation counter first (cheap wake-up between back-to-back
            // jobs), then fall back to the condition variable.
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen && spins < 20000) spins++;
            if (gen_.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_.load() != seen; });
            }
            seen = gen_.load(std::memory_order_acquire);
            if (stop_) return;
            if (tid >= job_active_.load(std::memory_order_relaxed)) {
                // Not in the active set: park until set_active() includes this thread.
                std::unique_lock<std::mutex> lk(mu_);
                idle_cv_.wait(lk, [&] { return stop_ || active_ > tid; });
                if (stop_) return;
                // `seen` stays at the job sat out: a job published since then is new to us
                // and the caller counts on us for it.
                continue;
            }
            work(tid);
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    int n_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, idle_cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> next_{0}, done_{0}, job_active_{0};
    int active_;
    int ntasks_ = 0;
    std::function<void(int, int)>* job_ = nullptr;
    bool stop_ = false;
};

}  // namespace elserv
