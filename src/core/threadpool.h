// threadpool.h - persistent workers with dynamic task claiming.
//
// run(n, fn) calls fn(task, thread) for task in [0, n) across all threads (the caller
// participates) and returns when every task is done. Which thread runs a task is not
// deterministic; that is fine because a task always writes the same outputs with the
// same arithmetic.
#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace elserv {

class ThreadPool {
   public:
    explicit ThreadPool(int nthreads) : n_(nthreads < 1 ? 1 : nthreads) {
        for (int i = 1; i < n_; i++) workers_.emplace_back([this, i] { loop(i); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_++;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
    }
    int size() const { return n_; }

    template <class F>
    void run(int ntasks, F&& fn) {
        if (ntasks <= 0) return;
        if (n_ == 1 || ntasks == 1) {
            for (int t = 0; t < ntasks; t++) fn(t, 0);
            return;
        }
        std::function<void(int, int)> f = fn;
        job_ = &f;
        ntasks_ = ntasks;
        next_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_++;
        }
        cv_.notify_all();
        work(0);
        // Spin briefly, then sleep: tasks here last microseconds to milliseconds.
        int spins = 0;
        while (done_.load(std::memory_order_acquire) < n_ - 1) {
            if (++spins > 2000) std::this_thread::yield();
        }
        job_ = nullptr;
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
            work(tid);
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    int n_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> next_{0}, done_{0};
    int ntasks_ = 0;
    std::function<void(int, int)>* job_ = nullptr;
    bool stop_ = false;
};

}  // namespace elserv
