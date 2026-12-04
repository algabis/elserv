// plan.h - turn a machine profile and a model's footprint into run settings.
//
// Three steps, so the user never passes a flag:
//   detect   probe.h: what the hardware is (live: free RAM and VRAM change between runs)
//   measure  probe.h: how fast its memory, kernels and disk really are (cached per machine)
//   plan     here: where each part of the model lives, how many threads, what context,
//            with a predicted speed and the reason for every choice. The thread counts are
//            then confirmed by timing the real model for a few seconds (tune), because a
//            kernel micro-benchmark misses what a real token costs: hundreds of small
//            parallel jobs, each waiting for its slowest thread.
// The result is saved per (machine, model file) and reused until either changes.
//
// Nothing here knows a model. The adapter describes its model as a Footprint.
#pragma once
#include <string>
#include <vector>
#include "probe.h"

namespace elserv {

struct Footprint {
    std::string model;            // e.g. "MiniCPM5-15B-A2.5B"
    std::string id;               // stable id of the converted file (size + header hash)
    std::string expert_dtype;     // e.g. "q4_0"
    double file_bytes = 0;
    double dense_bytes_per_token = 0;  // weights every token reads: attention, shared experts,
                                       // dense layers, output head
    double expert_bytes = 0;      // one routed expert block on disk
    int experts_total = 0;        // routed experts over all layers (cache keys)
    int experts_per_token = 0;    // routed experts one token touches over all layers
    int moe_layers = 0;           // layers with routed experts (one CPU/GPU handoff each)
    double kv_bytes_per_token = 0;
    int max_ctx = 0;
};

struct TunePoint {
    int threads = 0;
    double tps = 0;
};

struct Plan {
    std::string fingerprint, model_id;
    std::string backend = "cpu";  // what runs the model now
    std::string mode = "mmap";    // mmap: whole file in RAM | stream: expert cache + disk
    double mem_budget = 0;        // bytes, stream mode
    int ctx = 4096;
    int threads_decode = 0, threads_prefill = 0;
    int prefetch_depth = 1;
    double predicted_decode_tps = 0;
    bool tuned = false;
    std::vector<TunePoint> tune_decode, tune_prefill;
    std::vector<int> cand_decode, cand_prefill;  // thread counts worth timing
    std::vector<std::string> reasons;  // one line per decision
    std::vector<std::string> notes;    // what a missing backend would add, warnings

    std::string to_json() const;
    bool from_json(const std::string& js);
    std::string summary() const;
};

Plan make_plan(const MachineProfile& m, const Footprint& f);

// Copy the measured parts of a saved profile (bandwidths, kernels, disk, PCIe) into a live
// detection of the same machine. Returns false if the saved one is unusable.
bool merge_measurements(MachineProfile& live, const std::string& saved_json);

std::string plan_path(const std::string& fingerprint, const std::string& model_id);
std::string profile_path(const std::string& fingerprint);

}  // namespace elserv
