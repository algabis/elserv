// probe.h - what this machine is and how fast it really is, for the planner.
//
// detect_machine() reads what the hardware reports (instruction sets, performance vs
// efficiency cores, caches, RAM, GPUs through their drivers, PCIe links, power source).
// measure_machine() then times the engine's own kernels on the model's real shapes,
// because specs mislead: a CPU can be compute-bound at 4 bits and faster at 8.
// Nothing here is model-specific except the Workload an adapter passes in.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "kernels.h"

namespace elserv {

struct CpuInfo {
    std::string arch, vendor, brand;
    // x86
    bool sse42 = false, avx = false, avx2 = false, fma = false, f16c = false, avxvnni = false;
    bool avx512f = false, avx512bw = false, avx512vl = false, avx512vnni = false, avx512bf16 = false;
    bool amx_tile = false, amx_int8 = false, amx_bf16 = false, hybrid = false;
    // ARM
    bool neon = false, dotprod = false, i8mm = false, sve = false;
    int logical = 0, physical = 0, perf_cores = 0, eff_cores = 0;
    uint64_t l2_bytes = 0, l3_bytes = 0;  // l2 per performance core, l3 total
    std::string features() const;     // e.g. "avx2 fma f16c avx-vnni"
};

struct MemInfo {
    uint64_t total = 0, available = 0;
};

struct GpuInfo {
    std::string api;      // "cuda" | "vulkan" | "metal"
    std::string name, vendor, driver, pci_bus;
    bool integrated = false;
    uint64_t vram_total = 0, vram_free = 0;  // device-local memory
    int cc_major = 0, cc_minor = 0, sm_count = 0;  // CUDA
    double vram_gbs_spec = 0;                 // from memory clock x bus width, if reported
    int pcie_gen = 0, pcie_width = 0, pcie_gen_max = 0, pcie_width_max = 0;
    double h2d_gbs = 0;                       // measured pinned host -> device copy
};

struct PowerInfo {
    bool known = false, on_ac = true;
    int battery_pct = -1;
};

// One timed point: dtype x threads -> sustained weight throughput on expert-shaped matvecs.
struct KernelPoint {
    DType dtype;
    int threads;
    double gbs;     // weight bytes per second
    double gmacs;   // multiply-adds per second (1e9)
};

struct MachineProfile {
    CpuInfo cpu;
    MemInfo mem;
    PowerInfo power;
    std::vector<GpuInfo> gpus;
    int primary_gpu = -1;  // index into gpus: CUDA first, then Vulkan (discrete > integrated), then Metal
    std::string backend;   // "cuda" | "vulkan" | "metal" | "cpu"
    std::string os;

    // measurements
    std::vector<double> ram_gbs;          // read bandwidth, one entry per thread count tried
    std::vector<int> ram_threads;
    std::vector<KernelPoint> kernels;
    std::string disk_path;
    uint64_t disk_free = 0;
    double disk_gbs = 0;                  // uncached random reads of expert-sized blocks
    double probe_seconds = 0;

    std::string fingerprint() const;      // stable id of the hardware; changes trigger a re-plan
    std::string to_json() const;
    std::string summary() const;          // human-readable report
    // Best measured kernel point for a dtype (highest throughput over thread counts).
    const KernelPoint* best_kernel(DType t) const;
};

// The shapes an adapter wants timed: one expert (or block) as a list of matrices.
struct Workload {
    std::string name;
    std::vector<std::pair<int, int>> matrices;  // (rows, cols) per weight matrix of one expert
    std::vector<DType> dtypes;                  // formats to time
    uint64_t block_bytes = 0;                   // size of one expert on disk, for the disk test
};

MachineProfile detect_machine();
// model_path, if non-empty, is used for the disk test (and its drive for free space).
void measure_machine(MachineProfile& m, const Workload& w, const std::string& model_path, bool quick);

}  // namespace elserv
