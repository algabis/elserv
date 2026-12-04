// platform.h - the only place that talks to the operating system for files and memory.
// Linux, macOS and Windows. Adapters use these and never include OS headers themselves.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace elserv {

// A read-only file with positional reads that are safe to issue from several threads at once.
// direct = bypass the OS page cache (O_DIRECT on Linux, F_NOCACHE on macOS,
// FILE_FLAG_NO_BUFFERING on Windows). Direct reads need 4 KB-aligned buffers, offsets and
// lengths; open() falls back to buffered I/O if direct is unavailable.
class File {
public:
    File() = default;
    ~File() { close(); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    bool open(const std::string& path, bool direct = false);
    void close();
    bool is_open() const;
    bool direct() const { return direct_; }
    uint64_t size() const { return size_; }
    // Reads exactly len bytes at off, or dies.
    void read_at(void* dst, size_t len, uint64_t off) const;
    // Hint that access will be random (disables read-ahead where the OS allows it).
    void advise_random() const;

private:
#ifdef _WIN32
    void* h_ = nullptr;
#else
    int fd_ = -1;
#endif
    bool direct_ = false;
    uint64_t size_ = 0;
};

// A read-only memory map of a whole file.
class Mapping {
public:
    Mapping() = default;
    ~Mapping() { unmap(); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;

    // Maps the file at path; dies on failure.
    const uint8_t* map(const std::string& path);
    void unmap();
    const uint8_t* data() const { return data_; }
    uint64_t size() const { return size_; }

private:
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;
    void* mapping_ = nullptr;
#endif
};

// Asks the OS to start reading these mapped pages in the background.
void advise_willneed(const void* p, size_t len);
// Asks for transparent huge pages on a large allocation (Linux only; no-op elsewhere).
void advise_hugepage(void* p, size_t len);

void* aligned_malloc(size_t alignment, size_t size);
void aligned_free(void* p);

// Peak resident memory of this process, in bytes.
double peak_rss_bytes();

// Dynamic libraries (GPU drivers are loaded at runtime, so a machine without them still runs).
// Returns nullptr if none of the names load.
void* dl_open(const char* const* names, int n);
void* dl_sym(void* lib, const char* name);
void dl_close(void* lib);

// Per-user cache directory for elserv (created if missing): %LOCALAPPDATA%\elserv,
// ~/Library/Caches/elserv, or $XDG_CACHE_HOME/elserv (default ~/.cache/elserv).
std::string cache_dir();

}  // namespace elserv
