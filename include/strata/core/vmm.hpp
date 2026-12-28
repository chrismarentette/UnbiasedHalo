#pragma once
// Virtual memory for the elastic K/V (--kv-grow): an address range reserved once, whose physical memory is mapped and
// unmapped in chunks (CUDA: the driver's 2 MiB granularity; HIP: 16 MiB by default - the driver minimum is 4 KiB but
// it caps a process at ~1018 live mappings, so the chunk size is the elastic budget, and STRATA_VMM_CHUNK_MIB sets
// it).  The K/V pools grow with the context by taking chunks the
// expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  Under CUDA the
// driver calls are reached through the runtime's entry-point query, so nothing links the driver library; under HIP
// (STRATA_USE_HIP) the runtime exposes them directly and a startup probe gates them.  Not under the gfx906 layer.

#include <cstdint>
#include <vector>

namespace strata::core {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);

/// Calls `fn(addr, size)` over chunk range `[lo, hi)` — either once per granule (required on
/// Linux ROCm 7.x HIP where spanning `hipMemSetAccess` across separate `hipMemMap` granules leaves
/// stale page-table permissions) or as a single spanning call (CUDA).  Stops on the first false
/// return from `fn` and returns false.
template <class AccessFn>
inline bool vmm_set_access_range(uint64_t base, uint64_t gran, int64_t lo, int64_t hi, bool per_granule,
                                 AccessFn&& fn) {
    if (lo < 0 || gran == 0) return false;
    if (hi <= lo) return true;
    if (!per_granule) {
        return fn(base + (uint64_t) lo * gran, (size_t) ((uint64_t) (hi - lo) * gran));
    }
    for (int64_t i = lo; i < hi; ++i) {
        if (!fn(base + (uint64_t) i * gran, (size_t) gran)) return false;
    }
    return true;
}

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}  // namespace strata::core
