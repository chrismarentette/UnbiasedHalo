// The elastic K/V's tier boundaries (id:1f7784, the --kv-grow fix).  A K/V pool chunk counts as cells only once
// it is mapped AND zeroed: a chunk handed over by the expert cache carries an expert's bytes, a chunk a shrink
// gave away comes back as a stranger's bytes again, and a grow that fails part-way leaves chunks mapped but
// never zeroed (map_range keeps what it mapped and returns false before the memsets, vmm.cpp).  A chunk that was
// never zeroed must not read as K/V (a new session would see the last owner's bytes), cells below a growth
// boundary must keep their bytes across every grow and shrink (continuity is what lets a captured graph and a
// live conversation run over both sides), and the bookkeeping (cells/need/coverage) must follow the zeroed set,
// not the mapped set, so a retry after a failed grow still owes and re-clears those chunks.  The driver faults
// rather than returns an error when asked to map an invalid handle (measured on gfx1151), so a part-way grow
// failure cannot be triggered from a test without exhausting the card; the retry path is carried by the
// mapped-AND-zeroed accounting itself, proven here through every step that CAN run.  tests/core/vmm_test.cpp
// proves the range mechanics; this one proves the pool's accounting of them through strata::core::qsa_kv_elastic_*
// - the exact API kvg_ensure drives.  The geometry asks for 1 MiB chunks (STRATA_VMM_CHUNK_MIB below any driver
// minimum) and derives every cell count from the granularity it gets: a few MiB of memory whatever the driver
// rounds to, safe to run next to a resident model.
#include "strata/core/layer.hpp"
#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::core::VmmChunk;
using strata::core::VmmRange;
using strata::core::ModelGeometry;
using strata::core::QsaState;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

bool region_is(const void* p, size_t n, uint8_t byte) {
    std::vector<uint8_t> h(n);
    if (cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (size_t i = 0; i < n; ++i)
        if (h[i] != byte) return false;
    return true;
}
void write_pattern(void* p, size_t n, uint8_t seed) {
    std::vector<uint8_t> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = (uint8_t) ((i * 2654435761u >> 13) ^ seed);
    CHECK(cudaMemcpy(p, h.data(), n, cudaMemcpyHostToDevice) == cudaSuccess);
}
bool pattern_is(const void* p, size_t n, uint8_t seed) {
    std::vector<uint8_t> h(n), w(n);
    if (cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (size_t i = 0; i < n; ++i) w[i] = (uint8_t) ((i * 2654435761u >> 13) ^ seed);
    return h == w;
}

}  // namespace

int main() {
    // small chunks so the whole test is a few chunks of physical memory (id:1f7784: safe beside a resident model)
#if !defined(_WIN32)
    setenv("STRATA_VMM_CHUNK_MIB", "1", 1);
#endif
    if (cudaFree(nullptr) != cudaSuccess || !strata::core::vmm_available()) {
        std::printf("kv_grow_test: no device with virtual memory - skipped\n");
        return 0;
    }
    const uint64_t G = strata::core::vmm_granularity();

    ModelGeometry g;
    g.n_head = 4; g.n_head_kv = 1; g.head_dim = 128; g.n_rot = 64;
    g.idx_q_heads = 4; g.idx_key_dim = 128; g.idx_block = 4; g.idx_top_k = 2048;
    // fp16 K/V, one kv head, head_dim 128, page 4: 256 bytes per cell, so one chunk is G/256 cells
    const int64_t cells_per_chunk = (int64_t) (G / 256);
    const int64_t grow_cells = 3 * cells_per_chunk;   // 3 chunks per array: two more than the init window
    const int64_t max_cells = 4 * cells_per_chunk;    // 4 chunks per array reserved

    strata::core::qsa_set_kv_elastic(true, cells_per_chunk);   // the pool starts at one chunk per array
    void* base = nullptr;
    CHECK(cudaMalloc(&base, (size_t) strata::core::qsa_state_bytes(g, max_cells)) == cudaSuccess);
    QsaState st;
    CHECK(strata::core::qsa_state_init(g, max_cells, base, st, nullptr, 0) != 0);
    CHECK(st.kv_mode == 0 && st.kv_elastic >= 0);
    CHECK(st.k_pool != nullptr && st.v_pool != nullptr);
    CHECK(strata::core::qsa_kv_elastic_cells() == cells_per_chunk);

    // the expert cache, mimicked: a range of its own, pre-filled with an expert's bytes
    VmmRange cache;
    CHECK(cache.reserve(4 * G));
    CHECK(cache.map_range(0, 3, [] { return (VmmChunk) 0; }));
    CHECK(cudaMemset(cache.base(), 0xA5, (size_t) 3 * G) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    // live cells below the boundary: the prompt already wrote here
    write_pattern(st.k_pool, (size_t) G, 0x11);
    write_pattern(st.v_pool, (size_t) G, 0x22);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    // the growth the deep prompt triggers (id:1f7784): array 0 takes a chunk the expert cache gives up - the
    // bytes under the new cells are an expert's 0xA5 until the pool zeroes them
    CHECK(strata::core::qsa_kv_elastic_need(grow_cells) == 4);
    int ntake = 0;
    auto cache_take = [&]() -> VmmChunk {
        return ++ntake == 1 ? cache.unmap(2) : (VmmChunk) 0;   // one chunk from the cache, the rest new
    };
    CHECK(strata::core::qsa_kv_elastic_grow(grow_cells, cache_take));
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(strata::core::qsa_kv_elastic_need(grow_cells) == 0);
    CHECK(strata::core::qsa_kv_elastic_cells() == grow_cells);
    // the chunk the expert cache gave up reads as zeroed K/V, not as the expert it carried, and the grown span
    // counts exactly once per array
    CHECK(region_is((uint8_t*) st.k_pool + G, (size_t) 2 * G, 0x00));
    CHECK(region_is((uint8_t*) st.v_pool + G, (size_t) 2 * G, 0x00));
    // and the cells below the boundary survived the grow untouched
    CHECK(pattern_is(st.k_pool, (size_t) G, 0x11));
    CHECK(pattern_is(st.v_pool, (size_t) G, 0x22));

    // a conversation lives past the boundary now: write, then shrink back to the init window
    write_pattern((uint8_t*) st.k_pool + G, (size_t) G, 0x33);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<VmmChunk> given;
    CHECK(strata::core::qsa_kv_elastic_shrink(cells_per_chunk, [&](VmmChunk h) { given.push_back(h); }) == 4);
    CHECK(strata::core::qsa_kv_elastic_cells() == cells_per_chunk);
    // the first chunk given back is array 0's chunk 1 - map it where the expert cache keeps its slots and the
    // conversation's bytes must still be there (the same physical memory, the same aliasing kvg_trim does)
    CHECK(given.size() == 4);
    CHECK(cache.map_range(2, 3, [&] { const VmmChunk h = given[0]; given[0] = 0; return h; }));
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(pattern_is((uint8_t*) cache.base() + 2 * G, (size_t) G, 0x33));

    // grown again, the pool re-zeroes what a stranger has been looking at: the boundary moves again over new
    // (zeroed) memory, and the old cells are still the conversation's own
    CHECK(strata::core::qsa_kv_elastic_grow(2 * cells_per_chunk, [] { return (VmmChunk) 0; }));
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(strata::core::qsa_kv_elastic_cells() == 2 * cells_per_chunk);
    CHECK(region_is((uint8_t*) st.k_pool + G, (size_t) G, 0x00));
    CHECK(pattern_is(st.k_pool, (size_t) G, 0x11));
    CHECK(pattern_is(st.v_pool, (size_t) G, 0x22));

    // coverage follows the zeroed set, never the mapped set: every cell the pool claims now is zeroed memory
    CHECK(strata::core::qsa_kv_elastic_need(2 * cells_per_chunk) == 0);
    CHECK(strata::core::qsa_kv_elastic_need(grow_cells) == 2);

    for (const VmmChunk h : given)
        if (h != 0) strata::core::vmm_chunk_free(h);
    std::printf("kv_grow_test: %s\n", fails == 0 ? "OK" : "FAILED");
    return fails == 0 ? 0 : 1;
}
