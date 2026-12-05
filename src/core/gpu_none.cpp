// gpu_none.cpp - linked when no GPU backend is compiled in: nothing is available and
// nothing is ever called (callers check available() first).
#include "gpu.h"
#include "common.h"

namespace elserv {
namespace gpu {

Info init(int) {
    Info i;
    i.api = "none";
    i.error = "this build has no GPU backend";
    return i;
}
bool available() { return false; }
const char* api() { return "none"; }
double vram_free() { return 0; }
double vram_used_by_us() { return 0; }

[[noreturn]] static void none() { die("internal: GPU operation called in a build without a GPU backend"); }

void* alloc(size_t) { return nullptr; }
void free(void*) {}
void* host_alloc(size_t) { return nullptr; }
void host_free(void*) {}
void* host_alloc_mapped(size_t) { return nullptr; }
void upload(void*, const void*, size_t) { none(); }
void h2d(void*, const void*, size_t) { none(); }
void d2h(void*, const void*, size_t) { none(); }
void memset0(void*, size_t) { none(); }
struct Event {};
Event* event_create() { return nullptr; }
void event_destroy(Event*) {}
void record(Event*) { none(); }
void wait(Event*) { none(); }
void sync() {}
void flush() {}
void upload_side(void*, const void*, size_t, Event*, Event*) { none(); }
bool query(Event*) { return true; }
void sync_side() {}
void stream_wait(Event*) { none(); }
void moe_combine(const float*, const float*, const int*, const void* const*, int, int, int, int, float*) { none(); }
void profile(bool) {}
void reserve_scratch(size_t, int, int) {}
void reserve_moe_scratch(int, int) {}
struct Graph {};
void set_step(int, uint32_t) { none(); }
void capture_begin() { none(); }
Graph* capture_end() { none(); }
void graph_launch(Graph*) { none(); }
void graph_destroy(Graph*) {}
bool profiling() { return false; }
void label(const char*) {}
void rmsnorm(const float*, const float*, float*, int, int, float, void*) { none(); }
void matvec_q(DType, const void*, int, int, const void*, float*, bool) { none(); }
size_t q8_bytes(int, int) { return 0; }
void matvec(DType, const void*, int, int, const float*, int, int, float*, int, bool) { none(); }
void matvec_batched(DType, const void* const*, int, int, const float*, int, int, const int*, int, float*, int) { none(); }
void silu_mul(const float*, const float*, int, float*, int, int, void*) { none(); }
void add(float*, const float*, const float*, size_t) { none(); }
void rope_kv(float*, int, int, int, float*, const float*, int, int, int, int, const float*, const float*, uint16_t*,
             uint16_t*, int, int) { none(); }
void attention(const float*, int, int, int, const uint16_t*, const uint16_t*, int, int, int, int, int, int, int,
               float*, void*) { none(); }
void weighted_sum(const float*, int, const float*, const int*, int, int, float*, bool) { none(); }
void moe_route(const float*, const float*, int, int, int, int, int, bool, float, int*, float*, const RoutePublish*) { none(); }
void moe_route_softmax(const float*, int, int, int, int, int*, float*, const RoutePublish*) { none(); }
void norm_rope_kv(float*, int, int, int, float*, const float*, int, int, int, int, const float*, const float*, float, int,
                  int, const float*, const float*, uint16_t*, uint16_t*, int, int) { none(); }
void conv_silu(const float*, int, int, int, int, const float*, float*, float*) { none(); }
void gated_delta(const float*, int, int, int, int, int, const float*, int, const float*, const float*, const float*, float,
                 float*, int, float*, void*) { none(); }
void add_gated(float*, const float*, const float*, int, int, int) { none(); }
void wait_combine_add(const uint32_t*, uint32_t, const uint32_t*, const float*, float*, int, int, const float*,
                      const float*, const int*, int, const void* const*, int) { none(); }
void moe_experts(DType, const void* const*, int, const int*, const float*, int, int, const float*, const void*, int,
                 int, size_t, float*, float*, float*, float*) { none(); }
void signal(uint32_t*, uint32_t) { none(); }
void wait_add(const uint32_t*, uint32_t, const uint32_t*, const float*, float*, size_t) { none(); }

}  // namespace gpu
}  // namespace elserv
