// platform.cpp - files, mappings and memory for Linux, macOS and Windows.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "platform.h"
#include <algorithm>
#include <filesystem>
#include "common.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <malloc.h>
#else
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace elserv {

#ifdef _WIN32
// ============================================================== Windows

static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], n);
    return w;
}

static HANDLE open_handle(const std::string& path, DWORD flags) {
    return CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                       flags, nullptr);
}

bool File::open(const std::string& path, bool direct) {
    close();
    // Overlapped handles let several I/O threads read at different offsets truly in
    // parallel; a synchronous handle serializes them.
    const DWORD base = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    HANDLE h = INVALID_HANDLE_VALUE;
    if (direct) h = open_handle(path, base | FILE_FLAG_NO_BUFFERING);
    direct_ = h != INVALID_HANDLE_VALUE;
    if (h == INVALID_HANDLE_VALUE) h = open_handle(path, base);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz;
    GetFileSizeEx(h, &sz);
    size_ = (uint64_t)sz.QuadPart;
    h_ = h;
    return true;
}

void File::close() {
    if (h_) CloseHandle((HANDLE)h_);
    h_ = nullptr;
    direct_ = false;
    size_ = 0;
}

bool File::is_open() const { return h_ != nullptr; }

void File::read_at(void* dst, size_t len, uint64_t off) const {
    // One event per thread, reused for every read that thread issues.
    thread_local struct Ev {
        HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Ev() { CloseHandle(h); }
    } ev;
    size_t done = 0;
    while (done < len) {
        const DWORD want = (DWORD)std::min<size_t>(len - done, (size_t)1 << 30);
        const uint64_t o = off + done;
        OVERLAPPED ov = {};
        ov.Offset = (DWORD)o;
        ov.OffsetHigh = (DWORD)(o >> 32);
        ov.hEvent = ev.h;
        DWORD got = 0;
        if (!ReadFile((HANDLE)h_, (uint8_t*)dst + done, want, nullptr, &ov) &&
            GetLastError() != ERROR_IO_PENDING)
            die("read failed at offset %llu (error %lu)", (unsigned long long)o, GetLastError());
        if (!GetOverlappedResult((HANDLE)h_, &ov, &got, TRUE) || got == 0)
            die("read failed at offset %llu (error %lu)", (unsigned long long)o, GetLastError());
        done += got;
    }
}

void File::advise_random() const {}  // FILE_FLAG_RANDOM_ACCESS is set at open

const uint8_t* Mapping::map(const std::string& path) {
    unmap();
    HANDLE f = open_handle(path, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s", path.c_str());
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) die("cannot map %s (error %lu)", path.c_str(), GetLastError());
    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) die("cannot map %s (error %lu)", path.c_str(), GetLastError());
    file_ = f;
    mapping_ = m;
    data_ = (const uint8_t*)p;
    size_ = (uint64_t)sz.QuadPart;
    return data_;
}

void Mapping::unmap() {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle((HANDLE)mapping_);
    if (file_) CloseHandle((HANDLE)file_);
    data_ = nullptr;
    mapping_ = file_ = nullptr;
    size_ = 0;
}

void advise_willneed(const void* p, size_t len) {
    WIN32_MEMORY_RANGE_ENTRY r;
    r.VirtualAddress = (PVOID)p;
    r.NumberOfBytes = len;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
}

void advise_hugepage(void*, size_t) {}

void* aligned_malloc(size_t alignment, size_t size) { return _aligned_malloc(size, alignment); }
void aligned_free(void* p) { _aligned_free(p); }

double peak_rss_bytes() {
    PROCESS_MEMORY_COUNTERS pmc;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return 0;
    return (double)pmc.PeakWorkingSetSize;
}

bool prefer_performance_process() {
    PROCESS_POWER_THROTTLING_STATE s = {};
    s.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    s.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;  // take control of this policy...
    s.StateMask = 0;                                           // ...and turn throttling off
    return SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof s) != 0;
}

bool prefer_performance_thread() {
    THREAD_POWER_THROTTLING_STATE s = {};
    s.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    s.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    s.StateMask = 0;
    return SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &s, sizeof s) != 0;
}

ProcMem proc_mem() {
    ProcMem r;
    PROCESS_MEMORY_COUNTERS_EX pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof pmc)) {
        r.rss = (double)pmc.WorkingSetSize;
        r.peak_rss = (double)pmc.PeakWorkingSetSize;
        r.private_bytes = (double)pmc.PrivateUsage;
        r.page_faults = pmc.PageFaultCount;  // Windows does not split soft and hard faults here
    }
    return r;
}

void* dl_open(const char* const* names, int n) {
    for (int i = 0; i < n; i++)
        if (HMODULE h = LoadLibraryA(names[i])) return (void*)h;
    return nullptr;
}
void* dl_sym(void* lib, const char* name) { return lib ? (void*)GetProcAddress((HMODULE)lib, name) : nullptr; }
void dl_close(void* lib) { if (lib) FreeLibrary((HMODULE)lib); }

std::string cache_dir() {
    const char* base = getenv("LOCALAPPDATA");
    std::filesystem::path p = std::filesystem::path(base ? base : ".") / "elserv";
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    return p.string();
}

#else
// ============================================================== Linux / macOS

bool File::open(const std::string& path, bool direct) {
    close();
#ifdef O_DIRECT
    if (direct) fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    direct_ = fd_ >= 0;
#endif
    if (fd_ < 0) fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
#if defined(__APPLE__)
    if (direct) { fcntl(fd_, F_NOCACHE, 1); direct_ = true; }
#endif
    struct stat st;
    fstat(fd_, &st);
    size_ = (uint64_t)st.st_size;
    return true;
}

void File::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    direct_ = false;
    size_ = 0;
}

bool File::is_open() const { return fd_ >= 0; }

void File::read_at(void* dst, size_t len, uint64_t off) const {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd_, (uint8_t*)dst + done, len - done, (off_t)(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) die("read failed at offset %llu", (unsigned long long)(off + done));
        done += (size_t)r;
    }
}

void File::advise_random() const {
#if defined(POSIX_FADV_RANDOM)
    posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
}

const uint8_t* Mapping::map(const std::string& path) {
    unmap();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open %s", path.c_str());
    struct stat st;
    fstat(fd, &st);
    void* p = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);  // the mapping keeps the file alive
    if (p == MAP_FAILED) die("cannot map %s", path.c_str());
    madvise(p, (size_t)st.st_size, MADV_RANDOM);
    data_ = (const uint8_t*)p;
    size_ = (uint64_t)st.st_size;
    return data_;
}

void Mapping::unmap() {
    if (data_) munmap((void*)data_, (size_t)size_);
    data_ = nullptr;
    size_ = 0;
}

void advise_willneed(const void* p, size_t len) {
    uintptr_t a = (uintptr_t)p, pg = a & ~(uintptr_t)4095;
    madvise((void*)pg, len + (a - pg), MADV_WILLNEED);
}

void advise_hugepage(void* p, size_t len) {
#ifdef MADV_HUGEPAGE
    madvise(p, len, MADV_HUGEPAGE);
#else
    (void)p; (void)len;
#endif
}

void* aligned_malloc(size_t alignment, size_t size) {
    return aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
}
void aligned_free(void* p) { free(p); }

void* dl_open(const char* const* names, int n) {
    for (int i = 0; i < n; i++)
        if (void* h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL)) return h;
    return nullptr;
}
void* dl_sym(void* lib, const char* name) { return lib ? dlsym(lib, name) : nullptr; }
void dl_close(void* lib) { if (lib) dlclose(lib); }

std::string cache_dir() {
    std::filesystem::path p;
#if defined(__APPLE__)
    const char* home = getenv("HOME");
    p = std::filesystem::path(home ? home : ".") / "Library" / "Caches" / "elserv";
#else
    const char* xdg = getenv("XDG_CACHE_HOME");
    const char* home = getenv("HOME");
    p = xdg && *xdg ? std::filesystem::path(xdg) / "elserv"
                    : std::filesystem::path(home ? home : ".") / ".cache" / "elserv";
#endif
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    return p.string();
}

double peak_rss_bytes() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
    return (double)ru.ru_maxrss;  // bytes on macOS
#else
    return (double)ru.ru_maxrss * 1024.0;  // KB on Linux
#endif
}

bool prefer_performance_process() { return true; }
bool prefer_performance_thread() { return true; }

ProcMem proc_mem() {
    ProcMem r;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    r.page_faults = (uint64_t)ru.ru_minflt + (uint64_t)ru.ru_majflt;
    r.major_faults = (uint64_t)ru.ru_majflt;
    r.peak_rss = peak_rss_bytes();
#if defined(__linux__)
    // statm: size resident shared text lib data dt (pages); private ~ resident - shared
    if (FILE* f = fopen("/proc/self/statm", "r")) {
        unsigned long size = 0, res = 0, shared = 0;
        if (fscanf(f, "%lu %lu %lu", &size, &res, &shared) == 3) {
            const double pg = (double)sysconf(_SC_PAGESIZE);
            r.rss = res * pg;
            r.private_bytes = (res - shared) * pg;
        }
        fclose(f);
    }
#else
    r.rss = r.peak_rss;
#endif
    return r;
}

#endif

}  // namespace elserv
