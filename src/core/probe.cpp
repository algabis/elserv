// probe.cpp - machine detection and measurement. See probe.h.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "probe.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include "common.h"
#include "platform.h"
#include "threadpool.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#else
#include <unistd.h>
#if defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace elserv {

// ============================================================== small helpers

static std::string trim(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\0')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && s[i] == ' ') i++;
    return s.substr(i);
}

[[maybe_unused]] static std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}

static std::string gb(double b) {
    char buf[32];
    snprintf(buf, sizeof buf, "%.1f GB", b / 1e9);
    return buf;
}

std::string CpuInfo::features() const {
    std::string f;
    auto add = [&](bool on, const char* n) { if (on) { if (!f.empty()) f += ' '; f += n; } };
    add(sse42, "sse4.2"); add(avx, "avx"); add(avx2, "avx2"); add(fma, "fma"); add(f16c, "f16c");
    add(avxvnni, "avx-vnni"); add(avx512f, "avx512f"); add(avx512bw, "avx512bw"); add(avx512vl, "avx512vl");
    add(avx512vnni, "avx512-vnni"); add(avx512bf16, "avx512-bf16"); add(amx_tile, "amx-tile");
    add(amx_int8, "amx-int8"); add(amx_bf16, "amx-bf16");
    add(neon, "neon"); add(dotprod, "dotprod"); add(i8mm, "i8mm"); add(sve, "sve");
    return f;
}

// ============================================================== CPU

#if defined(ELSERV_X86)
static void cpuid(int leaf, int sub, unsigned r[4]) {
#ifdef _MSC_VER
    int x[4];
    __cpuidex(x, leaf, sub);
    for (int i = 0; i < 4; i++) r[i] = (unsigned)x[i];
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}
static uint64_t xgetbv0() {
#ifdef _MSC_VER
    return _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
#endif
}

static void detect_x86(CpuInfo& c) {
    c.arch = "x86_64";
    unsigned r[4];
    cpuid(0, 0, r);
    const unsigned max_leaf = r[0];
    char vendor[13] = {};
    memcpy(vendor, &r[1], 4); memcpy(vendor + 4, &r[3], 4); memcpy(vendor + 8, &r[2], 4);
    c.vendor = vendor;
    cpuid(0x80000000, 0, r);
    if (r[0] >= 0x80000004) {
        char brand[49] = {};
        for (int i = 0; i < 3; i++) { cpuid(0x80000002 + i, 0, r); memcpy(brand + 16 * i, r, 16); }
        c.brand = trim(brand);
    }
    cpuid(1, 0, r);
    const bool osxsave = (r[2] >> 27) & 1;
    const uint64_t xcr0 = osxsave ? xgetbv0() : 0;
    const bool ymm_os = (xcr0 & 0x6) == 0x6;           // SSE + AVX state saved by the OS
    const bool zmm_os = ymm_os && (xcr0 & 0xe0) == 0xe0;  // opmask + ZMM state
    const bool amx_os = (xcr0 & 0x60000) == 0x60000;   // XTILECFG + XTILEDATA
    c.sse42 = (r[2] >> 20) & 1;
    c.avx = ((r[2] >> 28) & 1) && ymm_os;
    c.fma = ((r[2] >> 12) & 1) && ymm_os;
    c.f16c = ((r[2] >> 29) & 1) && ymm_os;
    if (max_leaf >= 7) {
        cpuid(7, 0, r);
        c.avx2 = ((r[1] >> 5) & 1) && ymm_os;
        c.avx512f = ((r[1] >> 16) & 1) && zmm_os;
        c.avx512bw = ((r[1] >> 30) & 1) && zmm_os;
        c.avx512vl = ((r[1] >> 31) & 1) && zmm_os;
        c.avx512vnni = ((r[2] >> 11) & 1) && zmm_os;
        c.hybrid = (r[3] >> 15) & 1;
        c.amx_bf16 = ((r[3] >> 22) & 1) && amx_os;
        c.amx_tile = ((r[3] >> 24) & 1) && amx_os;
        c.amx_int8 = ((r[3] >> 25) & 1) && amx_os;
        const unsigned subleaves = r[0];
        if (subleaves >= 1) {
            cpuid(7, 1, r);
            c.avxvnni = ((r[0] >> 4) & 1) && ymm_os;
            c.avx512bf16 = ((r[0] >> 5) & 1) && zmm_os;
        }
    }
}
#endif

#if defined(ELSERV_NEON)
static void detect_arm(CpuInfo& c) {
    c.arch = "arm64";
    c.neon = true;
#if defined(__linux__)
    unsigned long hw = getauxval(AT_HWCAP), hw2 = getauxval(AT_HWCAP2);
    c.dotprod = (hw >> 20) & 1;  // HWCAP_ASIMDDP
    c.sve = (hw >> 22) & 1;      // HWCAP_SVE
    c.i8mm = (hw2 >> 13) & 1;    // HWCAP2_I8MM
#elif defined(__APPLE__)
    int v = 0;
    size_t n = sizeof v;
    if (!sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &n, nullptr, 0)) c.dotprod = v;
    n = sizeof v;
    if (!sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &n, nullptr, 0)) c.i8mm = v;
    char brand[128] = {};
    n = sizeof brand;
    if (!sysctlbyname("machdep.cpu.brand_string", brand, &n, nullptr, 0)) c.brand = brand;
    c.vendor = "Apple";
#elif defined(_WIN32)
    c.dotprod = IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE);
#endif
}
#endif

static void detect_topology(CpuInfo& c) {
    c.logical = (int)std::max(1u, std::thread::hardware_concurrency());
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
    std::vector<uint8_t> buf(len);
    auto* base = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)buf.data();
    if (!GetLogicalProcessorInformationEx(RelationAll, base, &len)) return;
    std::vector<int> eff;  // efficiency class per physical core
    uint64_t l3 = 0;
    for (DWORD off = 0; off < len;) {
        auto* e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(buf.data() + off);
        if (e->Relationship == RelationProcessorCore) eff.push_back(e->Processor.EfficiencyClass);
        else if (e->Relationship == RelationCache) {
            if (e->Cache.Level == 3) l3 += e->Cache.CacheSize;
            if (e->Cache.Level == 2) c.l2_bytes = std::max<uint64_t>(c.l2_bytes, e->Cache.CacheSize);
        }
        off += e->Size;
    }
    c.physical = (int)eff.size();
    c.l3_bytes = l3;
    if (!eff.empty()) {
        const int top = *std::max_element(eff.begin(), eff.end());
        const int bottom = *std::min_element(eff.begin(), eff.end());
        for (int e : eff) (e == top ? c.perf_cores : c.eff_cores)++;
        if (top == bottom) { c.perf_cores = c.physical; c.eff_cores = 0; }
    }
#elif defined(__linux__)
    // physical cores: unique core_cpus_list / thread_siblings_list entries
    std::vector<std::string> seen;
    for (int i = 0; i < c.logical; i++) {
        std::string d = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/";
        std::string s = trim(read_text(d + "core_cpus_list"));
        if (s.empty()) s = trim(read_text(d + "thread_siblings_list"));
        if (!s.empty() && std::find(seen.begin(), seen.end(), s) == seen.end()) seen.push_back(s);
    }
    c.physical = seen.empty() ? c.logical : (int)seen.size();
    // Intel hybrid exposes two PMUs; count physical cores listed under each
    auto count_cores = [&](const std::string& list) {
        int n = 0;
        for (auto& s : seen) {
            int first = atoi(s.c_str());
            // parse ranges like "0-5,12-15"
            std::stringstream ls(list);
            std::string part;
            while (std::getline(ls, part, ',')) {
                int a = atoi(part.c_str()), b = a;
                size_t dash = part.find('-');
                if (dash != std::string::npos) b = atoi(part.c_str() + dash + 1);
                if (first >= a && first <= b) { n++; break; }
            }
        }
        return n;
    };
    std::string pc = trim(read_text("/sys/devices/cpu_core/cpus")), ec = trim(read_text("/sys/devices/cpu_atom/cpus"));
    if (!pc.empty() && !ec.empty()) { c.perf_cores = count_cores(pc); c.eff_cores = count_cores(ec); }
    else { c.perf_cores = c.physical; }
    for (int idx = 0; idx < 8; idx++) {
        std::string d = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx) + "/";
        std::string lv = trim(read_text(d + "level")), sz = trim(read_text(d + "size"));
        if (lv.empty() || sz.empty()) continue;
        uint64_t b = strtoull(sz.c_str(), nullptr, 10) * (sz.back() == 'M' ? 1048576ull : 1024ull);
        if (lv == "2") c.l2_bytes = b;
        if (lv == "3") c.l3_bytes = b;
    }
    if (c.brand.empty()) {
        std::string ci = read_text("/proc/cpuinfo");
        size_t p = ci.find("model name");
        if (p != std::string::npos) c.brand = trim(ci.substr(ci.find(':', p) + 1, ci.find('\n', p) - ci.find(':', p) - 1));
    }
#elif defined(__APPLE__)
    int v = 0;
    size_t n = sizeof v;
    if (!sysctlbyname("hw.physicalcpu", &v, &n, nullptr, 0)) c.physical = v;
    n = sizeof v;
    if (!sysctlbyname("hw.perflevel0.physicalcpu", &v, &n, nullptr, 0)) c.perf_cores = v;
    n = sizeof v;
    if (!sysctlbyname("hw.perflevel1.physicalcpu", &v, &n, nullptr, 0)) c.eff_cores = v;
    if (!c.perf_cores) c.perf_cores = c.physical;
    int64_t l = 0;
    n = sizeof l;
    if (!sysctlbyname("hw.perflevel0.l2cachesize", &l, &n, nullptr, 0)) c.l2_bytes = (uint64_t)l;
#endif
    if (!c.physical) c.physical = c.logical;
    if (!c.perf_cores) c.perf_cores = c.physical;
}

// ============================================================== memory, power

static void detect_memory(MemInfo& m) {
#ifdef _WIN32
    MEMORYSTATUSEX s;
    s.dwLength = sizeof s;
    if (GlobalMemoryStatusEx(&s)) { m.total = s.ullTotalPhys; m.available = s.ullAvailPhys; }
#elif defined(__linux__)
    std::string t = read_text("/proc/meminfo");
    auto field = [&](const char* k) -> uint64_t {
        size_t p = t.find(k);
        return p == std::string::npos ? 0 : strtoull(t.c_str() + p + strlen(k), nullptr, 10) * 1024ull;
    };
    m.total = field("MemTotal:");
    m.available = field("MemAvailable:");
    // containers (Kaggle, Docker): a cgroup limit below physical RAM is the real ceiling
    std::string lim = trim(read_text("/sys/fs/cgroup/memory.max"));
    if (lim.empty()) lim = trim(read_text("/sys/fs/cgroup/memory/memory.limit_in_bytes"));
    if (!lim.empty() && lim != "max") {
        uint64_t l = strtoull(lim.c_str(), nullptr, 10);
        if (l > 0 && l < m.total) { m.total = l; m.available = std::min(m.available, l); }
    }
#elif defined(__APPLE__)
    int64_t v = 0;
    size_t n = sizeof v;
    if (!sysctlbyname("hw.memsize", &v, &n, nullptr, 0)) m.total = (uint64_t)v;
    m.available = m.total / 2;  // macOS reclaims file cache aggressively; refined by the planner
#endif
}

static void detect_power(PowerInfo& p) {
#ifdef _WIN32
    SYSTEM_POWER_STATUS s;
    if (GetSystemPowerStatus(&s)) {
        p.known = s.ACLineStatus != 255;
        p.on_ac = s.ACLineStatus != 0;
        p.battery_pct = s.BatteryLifePercent == 255 ? -1 : s.BatteryLifePercent;
    }
#elif defined(__linux__)
    std::error_code ec;
    for (auto& d : std::filesystem::directory_iterator("/sys/class/power_supply", ec)) {
        std::string type = trim(read_text(d.path().string() + "/type"));
        if (type == "Mains") { p.known = true; p.on_ac = trim(read_text(d.path().string() + "/online")) == "1"; }
        if (type == "Battery") {
            std::string cap = trim(read_text(d.path().string() + "/capacity"));
            if (!cap.empty()) p.battery_pct = atoi(cap.c_str());
        }
    }
#endif
}

// ============================================================== GPUs: CUDA (driver API) + NVML

namespace cu {
typedef int (*Init)(unsigned);
typedef int (*DriverGetVersion)(int*);
typedef int (*DeviceGetCount)(int*);
typedef int (*DeviceGet)(int*, int);
typedef int (*DeviceGetName)(char*, int, int);
typedef int (*DeviceTotalMem)(size_t*, int);
typedef int (*DeviceGetAttribute)(int*, int, int);
typedef int (*DeviceGetPCIBusId)(char*, int, int);
typedef int (*PrimaryCtxRetain)(void**, int);
typedef int (*PrimaryCtxRelease)(int);
typedef int (*CtxSetCurrent)(void*);
typedef int (*MemGetInfo)(size_t*, size_t*);
typedef int (*MemAlloc)(unsigned long long*, size_t);
typedef int (*MemFree)(unsigned long long);
typedef int (*MemAllocHost)(void**, size_t);
typedef int (*MemFreeHost)(void*);
typedef int (*MemcpyHtoD)(unsigned long long, const void*, size_t);
typedef int (*CtxSynchronize)();
enum { ATTR_SM_COUNT = 16, ATTR_INTEGRATED = 18, ATTR_MEM_CLOCK_KHZ = 36, ATTR_BUS_WIDTH = 37,
       ATTR_CC_MAJOR = 75, ATTR_CC_MINOR = 76 };
}  // namespace cu

namespace nv {
typedef int (*Init)();
typedef int (*Shutdown)();
typedef int (*SysDriverVersion)(char*, unsigned);
typedef int (*HandleByBus)(const char*, void**);
typedef int (*UIntQuery)(void*, unsigned*);
}  // namespace nv

static void detect_cuda(std::vector<GpuInfo>& out, bool measure_h2d, double h2d_seconds) {
#ifdef _WIN32
    const char* libs[] = {"nvcuda.dll"};
    const char* nvml_libs[] = {"nvml.dll", "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll"};
#else
    const char* libs[] = {"libcuda.so.1", "libcuda.so"};
    const char* nvml_libs[] = {"libnvidia-ml.so.1", "libnvidia-ml.so"};
#endif
    void* lib = dl_open(libs, sizeof libs / sizeof *libs);
    if (!lib) return;
#define LOAD(ns, T, var, sym) auto var = (ns::T)dl_sym(lib, sym)
    LOAD(cu, Init, cuInit, "cuInit");
    LOAD(cu, DriverGetVersion, cuDriverGetVersion, "cuDriverGetVersion");
    LOAD(cu, DeviceGetCount, cuDeviceGetCount, "cuDeviceGetCount");
    LOAD(cu, DeviceGet, cuDeviceGet, "cuDeviceGet");
    LOAD(cu, DeviceGetName, cuDeviceGetName, "cuDeviceGetName");
    LOAD(cu, DeviceTotalMem, cuDeviceTotalMem, "cuDeviceTotalMem_v2");
    LOAD(cu, DeviceGetAttribute, cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LOAD(cu, DeviceGetPCIBusId, cuDeviceGetPCIBusId, "cuDeviceGetPCIBusId");
    LOAD(cu, PrimaryCtxRetain, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    LOAD(cu, PrimaryCtxRelease, cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2");
    LOAD(cu, CtxSetCurrent, cuCtxSetCurrent, "cuCtxSetCurrent");
    LOAD(cu, MemGetInfo, cuMemGetInfo, "cuMemGetInfo_v2");
    LOAD(cu, MemAlloc, cuMemAlloc, "cuMemAlloc_v2");
    LOAD(cu, MemFree, cuMemFree, "cuMemFree_v2");
    LOAD(cu, MemAllocHost, cuMemAllocHost, "cuMemAllocHost_v2");
    LOAD(cu, MemFreeHost, cuMemFreeHost, "cuMemFreeHost");
    LOAD(cu, MemcpyHtoD, cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LOAD(cu, CtxSynchronize, cuCtxSynchronize, "cuCtxSynchronize");
#undef LOAD
    int n = 0, drv = 0;
    if (!cuInit || cuInit(0) != 0 || !cuDeviceGetCount || cuDeviceGetCount(&n) != 0 || n == 0) { dl_close(lib); return; }
    if (cuDriverGetVersion) cuDriverGetVersion(&drv);

    void* nvml = dl_open(nvml_libs, sizeof nvml_libs / sizeof *nvml_libs);
    auto nvInit = (nv::Init)dl_sym(nvml, "nvmlInit_v2");
    auto nvShutdown = (nv::Shutdown)dl_sym(nvml, "nvmlShutdown");
    auto nvDrv = (nv::SysDriverVersion)dl_sym(nvml, "nvmlSystemGetDriverVersion");
    auto nvByBus = (nv::HandleByBus)dl_sym(nvml, "nvmlDeviceGetHandleByPciBusId_v2");
    auto nvGenMax = (nv::UIntQuery)dl_sym(nvml, "nvmlDeviceGetMaxPcieLinkGeneration");
    auto nvWidthMax = (nv::UIntQuery)dl_sym(nvml, "nvmlDeviceGetMaxPcieLinkWidth");
    auto nvGen = (nv::UIntQuery)dl_sym(nvml, "nvmlDeviceGetCurrPcieLinkGeneration");
    auto nvWidth = (nv::UIntQuery)dl_sym(nvml, "nvmlDeviceGetCurrPcieLinkWidth");
    const bool have_nvml = nvInit && nvInit() == 0;
    std::string driver_str;
    if (have_nvml && nvDrv) { char b[96] = {}; if (nvDrv(b, sizeof b) == 0) driver_str = b; }
    if (driver_str.empty()) driver_str = "CUDA " + std::to_string(drv / 1000) + "." + std::to_string(drv % 1000 / 10);

    for (int i = 0; i < n; i++) {
        int dev = 0;
        if (cuDeviceGet(&dev, i) != 0) continue;
        GpuInfo g;
        g.api = "cuda";
        g.vendor = "NVIDIA";
        g.driver = driver_str;
        char name[256] = {};
        if (cuDeviceGetName) cuDeviceGetName(name, sizeof name, dev);
        g.name = name;
        size_t total = 0;
        if (cuDeviceTotalMem) cuDeviceTotalMem(&total, dev);
        g.vram_total = total;
        auto attr = [&](int a) { int v = 0; if (cuDeviceGetAttribute) cuDeviceGetAttribute(&v, a, dev); return v; };
        g.cc_major = attr(cu::ATTR_CC_MAJOR);
        g.cc_minor = attr(cu::ATTR_CC_MINOR);
        g.sm_count = attr(cu::ATTR_SM_COUNT);
        g.integrated = attr(cu::ATTR_INTEGRATED) != 0;
        const int clk = attr(cu::ATTR_MEM_CLOCK_KHZ), bus = attr(cu::ATTR_BUS_WIDTH);
        if (clk > 0 && bus > 0) g.vram_gbs_spec = 2.0 * clk * 1e3 * bus / 8 / 1e9;  // DDR
        char pci[64] = {};
        if (cuDeviceGetPCIBusId) cuDeviceGetPCIBusId(pci, sizeof pci, dev);
        g.pci_bus = pci;
        void* nvdev = nullptr;
        auto read_link = [&](bool maxes) {
            unsigned v = 0;
            if (!nvdev) return;
            if (maxes) {
                if (nvGenMax && nvGenMax(nvdev, &v) == 0) g.pcie_gen_max = (int)v;
                if (nvWidthMax && nvWidthMax(nvdev, &v) == 0) g.pcie_width_max = (int)v;
            } else {
                if (nvGen && nvGen(nvdev, &v) == 0) g.pcie_gen = (int)v;
                if (nvWidth && nvWidth(nvdev, &v) == 0) g.pcie_width = (int)v;
            }
        };
        if (have_nvml && nvByBus && pci[0]) nvByBus(pci, &nvdev);
        read_link(true);

        void* ctx = nullptr;
        if (cuDevicePrimaryCtxRetain && cuDevicePrimaryCtxRetain(&ctx, dev) == 0 && cuCtxSetCurrent && cuCtxSetCurrent(ctx) == 0) {
            size_t fr = 0, tot = 0;
            if (cuMemGetInfo && cuMemGetInfo(&fr, &tot) == 0) g.vram_free = fr;
            // Pinned host -> device bandwidth: what streaming experts to the GPU will see.
            if (measure_h2d && cuMemAllocHost && cuMemAlloc && cuMemcpyHtoD && cuCtxSynchronize) {
                const size_t sz = (size_t)256 << 20;
                void* host = nullptr;
                unsigned long long d = 0;
                if (cuMemAllocHost(&host, sz) == 0 && cuMemAlloc(&d, sz) == 0) {
                    memset(host, 1, sz);
                    cuMemcpyHtoD(d, host, sz);  // warm up: wakes the link to full speed
                    cuCtxSynchronize();
                    int reps = 0;
                    double t0 = now_s(), t1 = t0;
                    while (t1 - t0 < h2d_seconds || reps < 2) {
                        cuMemcpyHtoD(d, host, sz);
                        cuCtxSynchronize();
                        reps++;
                        t1 = now_s();
                    }
                    g.h2d_gbs = (double)sz * reps / (t1 - t0) / 1e9;
                    read_link(false);  // link state while busy, not idle-downclocked
                }
                if (d) cuMemFree(d);
                if (host) cuMemFreeHost(host);
            }
            if (cuDevicePrimaryCtxRelease) cuDevicePrimaryCtxRelease(dev);
        }
        if (!g.pcie_gen) read_link(false);
        out.push_back(g);
    }
    if (have_nvml && nvShutdown) nvShutdown();
    dl_close(nvml);
    // The CUDA driver stays loaded: unloading it while its threads run is not safe.
}

// ============================================================== GPUs: Vulkan (loader only, no SDK)

namespace vk {
struct AppInfo { int sType; const void* pNext; const char* app; uint32_t appv; const char* eng; uint32_t engv; uint32_t api; };
struct InstanceInfo { int sType; const void* pNext; uint32_t flags; const AppInfo* app; uint32_t nl; const char* const* l;
                      uint32_t ne; const char* const* e; };
typedef void* (*GetInstanceProcAddr)(void*, const char*);
typedef int (*CreateInstance)(const InstanceInfo*, const void*, void**);
typedef void (*DestroyInstance)(void*, const void*);
typedef int (*EnumeratePhysicalDevices)(void*, uint32_t*, void**);
typedef void (*GetProps)(void*, void*);
}  // namespace vk

static void detect_vulkan(std::vector<GpuInfo>& out) {
#ifdef _WIN32
    const char* libs[] = {"vulkan-1.dll"};
#elif defined(__APPLE__)
    const char* libs[] = {"libvulkan.1.dylib", "libMoltenVK.dylib"};
#else
    const char* libs[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
    void* lib = dl_open(libs, sizeof libs / sizeof *libs);
    if (!lib) return;
    auto gipa = (vk::GetInstanceProcAddr)dl_sym(lib, "vkGetInstanceProcAddr");
    auto create = gipa ? (vk::CreateInstance)gipa(nullptr, "vkCreateInstance") : nullptr;
    if (!create) { dl_close(lib); return; }
    vk::AppInfo app = {0, nullptr, "elserv-probe", 1, "elserv", 1, (1u << 22) | (1u << 12)};  // Vulkan 1.1
    vk::InstanceInfo ci = {1, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    void* inst = nullptr;
    if (create(&ci, nullptr, &inst) != 0 || !inst) { dl_close(lib); return; }
    auto destroy = (vk::DestroyInstance)gipa(inst, "vkDestroyInstance");
    auto enumerate = (vk::EnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
    auto props = (vk::GetProps)gipa(inst, "vkGetPhysicalDeviceProperties");
    auto memprops = (vk::GetProps)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    uint32_t n = 0;
    if (enumerate && props && memprops && enumerate(inst, &n, nullptr) == 0 && n) {
        std::vector<void*> devs(n);
        enumerate(inst, &n, devs.data());
        for (uint32_t i = 0; i < n; i++) {
            // Only the leading fields of these structs are read; the buffers are larger
            // than any Vulkan version's struct.
            alignas(8) uint8_t p[4096] = {}, mp[4096] = {};
            props(devs[i], p);
            memprops(devs[i], mp);
            uint32_t vendor_id, dtype, driver_version;
            memcpy(&driver_version, p + 4, 4);
            memcpy(&vendor_id, p + 8, 4);
            memcpy(&dtype, p + 16, 4);
            if (dtype == 4) continue;  // CPU implementation (e.g. llvmpipe)
            uint32_t device_id;
            memcpy(&device_id, p + 12, 4);
            // Several installed drivers (ICDs) can report the same device; keep one.
            bool dup = false;
            for (uint32_t j = 0; j < i && !dup; j++) {
                alignas(8) uint8_t q[4096] = {};
                props(devs[j], q);
                dup = !memcmp(q + 8, p + 8, 8) && !strcmp((const char*)(q + 20), (const char*)(p + 20));
            }
            for (auto& o : out)
                if (o.api == "vulkan" && o.name == (const char*)(p + 20)) dup = true;
            if (dup) continue;
            GpuInfo g;
            g.api = "vulkan";
            g.name = (const char*)(p + 20);
            g.integrated = dtype == 1;
            switch (vendor_id) {
                case 0x10DE: g.vendor = "NVIDIA"; break;
                case 0x1002: g.vendor = "AMD"; break;
                case 0x8086: g.vendor = "Intel"; break;
                case 0x106B: g.vendor = "Apple"; break;
                case 0x5143: g.vendor = "Qualcomm"; break;
                case 0x13B5: g.vendor = "ARM"; break;
                default: { char b[16]; snprintf(b, sizeof b, "0x%04x", vendor_id); g.vendor = b; }
            }
            uint32_t heaps;
            memcpy(&heaps, mp + 260, 4);
            for (uint32_t h = 0; h < heaps && h < 16; h++) {
                uint64_t size;
                uint32_t flags;
                memcpy(&size, mp + 264 + 16 * h, 8);
                memcpy(&flags, mp + 264 + 16 * h + 8, 4);
                if (flags & 1) g.vram_total = std::max(g.vram_total, size);  // DEVICE_LOCAL
            }
            out.push_back(g);
        }
    }
    if (destroy) destroy(inst, nullptr);
    dl_close(lib);
}

// ============================================================== detect

MachineProfile detect_machine() {
    MachineProfile m;
#if defined(_WIN32)
    m.os = "windows";
#elif defined(__APPLE__)
    m.os = "macos";
#elif defined(__linux__)
    m.os = "linux";
#else
    m.os = "unknown";
#endif
#if defined(ELSERV_X86)
    detect_x86(m.cpu);
#elif defined(ELSERV_NEON)
    detect_arm(m.cpu);
#endif
    detect_topology(m.cpu);
    detect_memory(m.mem);
    detect_power(m.power);
    detect_cuda(m.gpus, false, 0);
    detect_vulkan(m.gpus);
#if defined(__APPLE__) && defined(__aarch64__)
    // Apple silicon: Metal on unified memory. The GPU shares RAM, so it adds compute, not capacity.
    GpuInfo g;
    g.api = "metal";
    g.vendor = "Apple";
    g.name = m.cpu.brand + " GPU";
    g.integrated = true;
    g.vram_total = m.mem.total * 3 / 4;  // macOS lets the GPU wire ~75% of RAM by default
    m.gpus.push_back(g);
#endif
    // Backend priority: CUDA on NVIDIA, else Vulkan (discrete before integrated), else Metal, else CPU.
    auto pick = [&](const char* api, bool want_discrete) {
        for (size_t i = 0; i < m.gpus.size(); i++)
            if (m.gpus[i].api == api && (!want_discrete || !m.gpus[i].integrated)) return (int)i;
        return -1;
    };
    int g = pick("cuda", false);
    if (g < 0) g = pick("vulkan", true);
    if (g < 0) g = pick("vulkan", false);
    if (g < 0) g = pick("metal", false);
    m.primary_gpu = g;
    m.backend = g < 0 ? "cpu" : m.gpus[g].api;
    return m;
}

// ============================================================== measure

static std::vector<int> thread_candidates(const CpuInfo& c) {
    std::vector<int> t = {1};
    for (int x = 2; x < c.perf_cores; x *= 2) t.push_back(x);
    t.push_back(c.perf_cores);                       // performance cores, one thread each
    if (c.eff_cores) t.push_back(c.perf_cores + c.eff_cores);  // every physical core
    t.push_back(c.logical);                          // every hardware thread
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    t.erase(std::remove_if(t.begin(), t.end(), [&](int x) { return x < 1 || x > c.logical; }), t.end());
    return t;
}

// Fills weight blocks with valid scales (1.0 in f16) and random quants.
static void fill_weights(uint8_t* w, size_t bytes, DType t, std::mt19937_64& rng) {
    for (size_t i = 0; i + 8 <= bytes; i += 8) { uint64_t r = rng(); memcpy(w + i, &r, 8); }
    if (t == DType::Q4_0 || t == DType::Q8_0) {
        const size_t bs = t == DType::Q4_0 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
        const uint16_t one = 0x3C00;
        for (size_t i = 0; i + bs <= bytes; i += bs) memcpy(w + i, &one, 2);
    } else if (t == DType::BF16) {
        for (size_t i = 0; i + 2 <= bytes; i += 2) { uint16_t v = (uint16_t)(0x3F00 | (w[i] & 0x7F)); memcpy(w + i, &v, 2); }
    }
}

// Sustained matvec throughput over a working set much larger than the last-level cache,
// split into (matrix, 64-row chunk) tasks like the engine does.
static KernelPoint time_kernel(ThreadPool& pool, DType t, const Workload& w, size_t set_bytes, double seconds,
                               std::vector<uint8_t*>& mats, std::vector<std::pair<int, int>>& shapes) {
    KernelPoint kp{t, pool.size(), 0, 0};
    int maxcols = 0;
    for (auto& s : shapes) maxcols = std::max(maxcols, s.second);
    std::vector<float> x(maxcols);
    for (int i = 0; i < maxcols; i++) x[i] = std::sin(0.37f * i);
    std::vector<BlockQ8a> xq(maxcols / QK + 1);
    quantize_q8a(x.data(), xq.data(), maxcols);
    const int chunk = 64;
    std::vector<int> task_mat, task_row;
    for (size_t m = 0; m < mats.size(); m++)
        for (int r = 0; r < shapes[m].first; r += chunk) { task_mat.push_back((int)m); task_row.push_back(r); }
    std::vector<float> sink(pool.size() * 16, 0.0f);
    auto pass = [&] {
        pool.run((int)task_mat.size(), [&](int task, int thr) {
            const int m = task_mat[task], r0 = task_row[task];
            const int rows = shapes[m].first, cols = shapes[m].second;
            const size_t rb = row_bytes(t, cols);
            float acc = 0;
            for (int r = r0; r < std::min(rows, r0 + chunk); r++) {
                const uint8_t* row = mats[m] + (size_t)r * rb;
                if (r + kPrefetchRows < rows) prefetch_row(row + kPrefetchRows * rb, rb);
                acc += vec_dot(t, row, x.data(), xq.data(), cols);
            }
            sink[thr * 16] += acc;
        });
    };
    pass();  // warm up threads and TLBs
    int reps = 0;
    double t0 = now_s(), t1 = t0;
    while (t1 - t0 < seconds || reps < 2) { pass(); reps++; t1 = now_s(); }
    double macs = 0;
    for (auto& s : shapes) macs += (double)s.first * s.second;
    kp.gbs = (double)set_bytes * reps / (t1 - t0) / 1e9;
    kp.gmacs = macs * reps / (t1 - t0) / 1e9;
    (void)w;
    return kp;
}

static double time_ram(ThreadPool& pool, const uint8_t* buf, size_t bytes, double seconds) {
    const size_t chunk = (size_t)1 << 20;
    const int tasks = (int)(bytes / chunk);
    std::vector<uint64_t> sink(pool.size() * 8, 0);
    auto pass = [&] {
        pool.run(tasks, [&](int task, int thr) {
            const uint8_t* p = buf + (size_t)task * chunk;
#if defined(ELSERV_X86) && defined(__AVX2__)
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
            for (size_t i = 0; i < chunk; i += 128) {
                a0 = _mm256_xor_si256(a0, _mm256_load_si256((const __m256i*)(p + i)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256((const __m256i*)(p + i + 32)));
                a2 = _mm256_xor_si256(a2, _mm256_load_si256((const __m256i*)(p + i + 64)));
                a3 = _mm256_xor_si256(a3, _mm256_load_si256((const __m256i*)(p + i + 96)));
            }
            a0 = _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3));
            sink[thr * 8] += (uint64_t)_mm256_extract_epi64(a0, 0);
#else
            uint64_t s = 0;
            const uint64_t* q = (const uint64_t*)p;
            for (size_t i = 0; i < chunk / 8; i += 4) s ^= q[i] ^ q[i + 1] ^ q[i + 2] ^ q[i + 3];
            sink[thr * 8] += s;
#endif
        });
    };
    pass();
    int reps = 0;
    double t0 = now_s(), t1 = t0;
    while (t1 - t0 < seconds || reps < 2) { pass(); reps++; t1 = now_s(); }
    return (double)tasks * chunk * reps / (t1 - t0) / 1e9;
}

static double time_disk(const std::string& path, uint64_t block, double seconds) {
    File f;
    if (!f.open(path, true)) return 0;
    block = (block + 4095) / 4096 * 4096;
    if (f.size() < block * 16) return 0;
    const uint64_t nblocks = f.size() / block - 1;
    const int qd = 4;  // engine default: 4 I/O threads
    std::atomic<uint64_t> bytes{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> th;
    const double t0 = now_s();
    for (int i = 0; i < qd; i++)
        th.emplace_back([&, i] {
            std::mt19937_64 rng(1234 + i);
            uint8_t* buf = (uint8_t*)aligned_malloc(4096, block);
            while (!stop.load(std::memory_order_relaxed)) {
                f.read_at(buf, block, (rng() % nblocks) * block);
                bytes += block;
            }
            aligned_free(buf);
        });
    while (now_s() - t0 < seconds) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    stop = true;
    for (auto& t : th) t.join();
    return (double)bytes.load() / (now_s() - t0) / 1e9;
}

void measure_machine(MachineProfile& m, const Workload& w, const std::string& model_path, bool quick) {
    const double t_start = now_s();
    const double per = quick ? 0.15 : 0.4;  // seconds per timed point
    const std::vector<int> threads = thread_candidates(m.cpu);

    // Working set: well past the last-level cache, small enough to be polite.
    const uint64_t llc = std::max<uint64_t>(m.cpu.l3_bytes, 8ull << 20);
    size_t set = (size_t)std::min<uint64_t>(std::max<uint64_t>(16 * llc, 384ull << 20), m.mem.available / 6);
    set = std::max<size_t>(set, 64ull << 20);

    // RAM read bandwidth
    {
        size_t bytes = set / ((size_t)1 << 20) * ((size_t)1 << 20);
        uint8_t* buf = (uint8_t*)aligned_malloc(4096, bytes);
        if (buf) {
            memset(buf, 7, bytes);
            for (int t : threads) {
                ThreadPool pool(t);
                m.ram_threads.push_back(t);
                m.ram_gbs.push_back(time_ram(pool, buf, bytes, per));
            }
            aligned_free(buf);
        }
    }

    // Kernels on the adapter's expert shapes, one copy of the expert per slice of the set.
    std::mt19937_64 rng(42);
    for (DType t : w.dtypes) {
        size_t expert_bytes = 0;
        for (auto& s : w.matrices) expert_bytes += row_bytes(t, s.second) * s.first;
        const int copies = (int)std::max<size_t>(1, set / expert_bytes);
        std::vector<uint8_t*> mats;
        std::vector<std::pair<int, int>> shapes;
        uint8_t* arena = (uint8_t*)aligned_malloc(64, expert_bytes * copies + 64);
        if (!arena) continue;
        size_t off = 0;
        for (int c = 0; c < copies; c++)
            for (auto& s : w.matrices) {
                mats.push_back(arena + off);
                shapes.push_back(s);
                off += row_bytes(t, s.second) * s.first;
            }
        fill_weights(arena, off, t, rng);
        for (int th : threads) {
            ThreadPool pool(th);
            m.kernels.push_back(time_kernel(pool, t, w, off, per, mats, shapes));
        }
        aligned_free(arena);
    }

    // GPU: re-detect CUDA with a transfer test (the plain detect skips it to stay instant).
    if (m.backend == "cuda") {
        std::vector<GpuInfo> cuda;
        detect_cuda(cuda, true, quick ? 0.2 : 0.5);
        for (auto& c : cuda)
            for (auto& g : m.gpus)
                if (g.api == "cuda" && g.pci_bus == c.pci_bus) g = c;
    }

    // Disk: where the model lives (or the current directory).
    namespace fs = std::filesystem;
    std::error_code ec;
    m.disk_path = model_path.empty() ? fs::current_path(ec).string() : fs::absolute(model_path, ec).string();
    auto sp = fs::space(model_path.empty() ? fs::current_path(ec) : fs::absolute(model_path, ec).parent_path(), ec);
    if (!ec) m.disk_free = sp.available;
    if (!model_path.empty() && w.block_bytes) m.disk_gbs = time_disk(model_path, w.block_bytes, quick ? 0.5 : 1.5);

    m.probe_seconds = now_s() - t_start;
}

// ============================================================== reporting

const KernelPoint* MachineProfile::best_kernel(DType t) const {
    const KernelPoint* b = nullptr;
    for (auto& k : kernels)
        if (k.dtype == t && (!b || k.gbs > b->gbs)) b = &k;
    return b;
}

std::string MachineProfile::fingerprint() const {
    // FNV-1a over what should trigger a re-plan if it changes.
    std::string key = os + "|" + cpu.brand + "|" + cpu.features() + "|" + std::to_string(cpu.logical) + "|" +
                      std::to_string(cpu.perf_cores) + "|" + std::to_string(mem.total >> 30);
    // A sorted set: some systems list a device twice through different Vulkan drivers, and
    // an integrated GPU's "VRAM" is a slice of RAM whose reported size can vary.
    std::set<std::string> gs;
    for (auto& g : gpus)
        gs.insert(g.api + ":" + g.name + ":" + (g.integrated ? std::string("shared") : std::to_string(g.vram_total >> 30)) + ":" + g.driver);
    for (auto& s : gs) key += "|" + s;
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : key) { h ^= c; h *= 1099511628211ull; }
    char b[20];
    snprintf(b, sizeof b, "%016llx", (unsigned long long)h);
    return b;
}

std::string MachineProfile::to_json() const {
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(3);
    o << "{\n  \"fingerprint\": " << json_str(fingerprint()) << ",\n  \"os\": " << json_str(os)
      << ",\n  \"backend\": " << json_str(backend) << ",\n  \"primary_gpu\": " << primary_gpu << ",\n";
    o << "  \"cpu\": {\"arch\": " << json_str(cpu.arch) << ", \"vendor\": " << json_str(cpu.vendor)
      << ", \"brand\": " << json_str(cpu.brand) << ", \"features\": " << json_str(cpu.features())
      << ", \"logical\": " << cpu.logical << ", \"physical\": " << cpu.physical << ", \"perf_cores\": " << cpu.perf_cores
      << ", \"eff_cores\": " << cpu.eff_cores << ", \"l2_bytes\": " << cpu.l2_bytes << ", \"l3_bytes\": " << cpu.l3_bytes
      << "},\n";
    o << "  \"memory\": {\"total\": " << mem.total << ", \"available\": " << mem.available << "},\n";
    o << "  \"power\": {\"known\": " << (power.known ? "true" : "false") << ", \"on_ac\": " << (power.on_ac ? "true" : "false")
      << ", \"battery_pct\": " << power.battery_pct << "},\n";
    o << "  \"gpus\": [";
    for (size_t i = 0; i < gpus.size(); i++) {
        const GpuInfo& g = gpus[i];
        o << (i ? ",\n" : "\n") << "    {\"api\": " << json_str(g.api) << ", \"name\": " << json_str(g.name)
          << ", \"vendor\": " << json_str(g.vendor) << ", \"driver\": " << json_str(g.driver)
          << ", \"pci_bus\": " << json_str(g.pci_bus) << ", \"integrated\": " << (g.integrated ? "true" : "false")
          << ", \"vram_total\": " << g.vram_total << ", \"vram_free\": " << g.vram_free << ", \"compute_capability\": \""
          << g.cc_major << "." << g.cc_minor << "\", \"sm_count\": " << g.sm_count << ", \"vram_gbs_spec\": " << g.vram_gbs_spec
          << ", \"pcie_gen\": " << g.pcie_gen << ", \"pcie_width\": " << g.pcie_width << ", \"pcie_gen_max\": " << g.pcie_gen_max
          << ", \"pcie_width_max\": " << g.pcie_width_max << ", \"h2d_gbs\": " << g.h2d_gbs << "}";
    }
    o << (gpus.empty() ? "],\n" : "\n  ],\n");
    o << "  \"ram_read_gbs\": [";
    for (size_t i = 0; i < ram_gbs.size(); i++)
        o << (i ? ", " : "") << "{\"threads\": " << ram_threads[i] << ", \"gbs\": " << ram_gbs[i] << "}";
    o << "],\n  \"kernels\": [";
    for (size_t i = 0; i < kernels.size(); i++)
        o << (i ? ",\n    " : "\n    ") << "{\"dtype\": " << json_str(dtype_name(kernels[i].dtype)) << ", \"threads\": "
          << kernels[i].threads << ", \"weight_gbs\": " << kernels[i].gbs << ", \"gmacs\": " << kernels[i].gmacs << "}";
    o << (kernels.empty() ? "],\n" : "\n  ],\n");
    o << "  \"disk\": {\"path\": " << json_str(disk_path) << ", \"free\": " << disk_free << ", \"read_gbs\": " << disk_gbs
      << "},\n  \"kernel_isa\": " << json_str(kernel_isa()) << ",\n  \"probe_seconds\": " << probe_seconds << "\n}\n";
    return o.str();
}

std::string MachineProfile::summary() const {
    std::ostringstream o;
    char b[512];
    o << "machine   " << fingerprint() << " (" << os << ")\n";
    snprintf(b, sizeof b, "cpu       %s\n          %d threads, %d cores (%d performance + %d efficiency), L3 %.0f MB\n          %s\n",
             cpu.brand.c_str(), cpu.logical, cpu.physical, cpu.perf_cores, cpu.eff_cores, cpu.l3_bytes / 1048576.0,
             cpu.features().c_str());
    o << b;
    snprintf(b, sizeof b, "memory    %s total, %s available\n", gb((double)mem.total).c_str(), gb((double)mem.available).c_str());
    o << b;
    if (power.known) {
        snprintf(b, sizeof b, "power     %s%s\n", power.on_ac ? "plugged in" : "on battery",
                 power.battery_pct >= 0 ? (", battery " + std::to_string(power.battery_pct) + "%").c_str() : "");
        o << b;
    }
    if (gpus.empty()) o << "gpu       none found\n";
    for (size_t i = 0; i < gpus.size(); i++) {
        const GpuInfo& g = gpus[i];
        std::string extra;
        if (g.api == "cuda") {
            snprintf(b, sizeof b, ", compute %d.%d, %d SMs", g.cc_major, g.cc_minor, g.sm_count);
            extra += b;
            if (g.vram_free) { snprintf(b, sizeof b, ", %s free", gb((double)g.vram_free).c_str()); extra += b; }
            if (g.pcie_gen_max) {
                snprintf(b, sizeof b, "\n          PCIe gen %d x%d (max gen %d x%d)", g.pcie_gen, g.pcie_width, g.pcie_gen_max, g.pcie_width_max);
                extra += b;
            }
            if (g.h2d_gbs > 0) { snprintf(b, sizeof b, ", host->GPU %.1f GB/s measured", g.h2d_gbs); extra += b; }
            if (g.vram_gbs_spec > 0) { snprintf(b, sizeof b, ", VRAM %.0f GB/s spec", g.vram_gbs_spec); extra += b; }
        }
        snprintf(b, sizeof b, "gpu %s     %-6s %s, %s %s%s%s\n", (int)i == primary_gpu ? "*" : " ", g.api.c_str(),
                 g.name.c_str(), gb((double)g.vram_total).c_str(), g.integrated ? "shared" : "VRAM", extra.c_str(),
                 g.driver.empty() ? "" : ("\n          driver " + g.driver).c_str());
        o << b;
    }
    o << "backend   " << backend << "\n";
    if (!ram_gbs.empty()) {
        o << "ram read ";
        for (size_t i = 0; i < ram_gbs.size(); i++) { snprintf(b, sizeof b, " %dt %.1f", ram_threads[i], ram_gbs[i]); o << b; }
        o << "  GB/s\n";
    }
    DType last = DType::F32;
    bool first = true;
    for (auto& k : kernels) {
        if (first || k.dtype != last) { o << (first ? "" : "  GB/s weights\n") << "kernel " << dtype_name(k.dtype); first = false; }
        snprintf(b, sizeof b, " %dt %.1f", k.threads, k.gbs);
        o << b;
        last = k.dtype;
    }
    if (!kernels.empty()) o << "  GB/s weights\n";
    if (disk_gbs > 0 || disk_free) {
        snprintf(b, sizeof b, "disk      %s free", gb((double)disk_free).c_str());
        o << b;
        if (disk_gbs > 0) { snprintf(b, sizeof b, ", uncached random reads %.2f GB/s", disk_gbs); o << b; }
        o << "\n";
    }
    snprintf(b, sizeof b, "probe     %.1f s\n", probe_seconds);
    o << b;
    return o.str();
}

}  // namespace elserv
