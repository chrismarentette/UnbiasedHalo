#include "strata/core/vmm.hpp"

// CUDA (the NVIDIA driver's virtual memory) and HIP (hipMemAddressReserve, hipMemCreate,
// hipMemGetAllocationGranularity, hipMemMap, hipMemSetAccess, hipMemUnmap, hipMemRelease, hipMemAddressFree) are the
// same design with the same shapes.  Under STRATA_USE_HIP the hip_compat header maps every CUDA symbol used here
// onto the HIP runtime's own entry points, so ONE body serves both vendors; what differs is only how the entry
// points are found and what the startup probe does.  The gfx906 compat layer (the stub at the end) has no VMM.
#if !defined(STRATA_HIP_GFX906)
#include <cuda.h>
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <mutex>

namespace strata::core {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

#if !defined(STRATA_USE_HIP)
template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}
#endif

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
#if defined(STRATA_USE_HIP)
        // HIP exposes the VMM entry points directly (hip_compat/cuda.h): nothing to query, nothing to dlopen.
        if (hipGetDevice(&a.dev) != hipSuccess) return;
        attr = &cuDeviceGetAttribute;
        granularity = &cuMemGetAllocationGranularity;
        a.reserve = &cuMemAddressReserve;
        a.free_va = &cuMemAddressFree;
        a.create = &cuMemCreate;
        a.release = &cuMemRelease;
        a.map = &cuMemMap;
        a.unmap = &cuMemUnmap;
        a.access = &cuMemSetAccess;
#else
        if (cudaGetDevice(&a.dev) != cudaSuccess) return;
        if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity) ||
            !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
            !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) ||
            !resolve("cuMemMap", a.map) || !resolve("cuMemUnmap", a.unmap) ||
            !resolve("cuMemSetAccess", a.access))
            return;
#endif
        int vmm = 0;
        if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev) != CUDA_SUCCESS ||
            !vmm)
            return;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = a.dev;
        size_t g = 0;
        if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return;
#if defined(STRATA_USE_HIP)
        // HIP (measured on gfx1151, ROCm 7.14.1, halo-opt-5a) has two facts CUDA does not: its minimum
        // granularity is 4 KiB, and the driver accepts only ~1018 SIMULTANEOUS VMM mappings per process - 4 KiB
        // chunks die at the 1019th map, 4 MiB chunks at the same COUNT (3.98 GiB), while 64 MiB and 2 GiB chunks
        // map 8 GiB with no trouble (the cap counts live mappings, not bytes), and map/unmap CHURN does not
        // count (1.28 M create+map cycles over 256 live slots run clean, one cycle ~50 us).  The chunk size is
        // therefore the elastic VRAM budget: chunk x ~1018.  16 MiB keeps --kv-grow's init honest (each of a
        // state's four pool arrays rounds up to a whole chunk at the 16384-cell start; CUDA's 2 MiB rounding is
        // what the ~0.2 GiB idle figure was designed around) and carries a ~13 GiB elastic engine with 4x the
        // mapping headroom - the scale --kv-grow exists for.  A box that wants more elastic VRAM raises
        // STRATA_VMM_CHUNK_MIB; the FULL expert cache on 121 GiB of UMA (71.7 GiB + a 262k K/V) needs >= 76 MiB
        // chunks and belongs to --vram-elastic's segmented cache anyway (halo-opt-5 plan, phase 5b).
        uint64_t chunk = 16ull << 20;
        if (const char* v = std::getenv("STRATA_VMM_CHUNK_MIB"); v != nullptr && v[0] != '\0') {
            errno = 0;
            char* end = nullptr;
            const long long parsed = std::strtoll(v, &end, 10);
            if (errno == 0 && end != v && *end == '\0' && parsed > 0) {
                // Clamp to [1 MiB, 4096 MiB] to avoid << 20 overflow and pathological mapping sizes.
                constexpr long long kMinChunkMiB = 1;
                constexpr long long kMaxChunkMiB = 4096;
                const long long clamped = parsed < kMinChunkMiB ? kMinChunkMiB
                                        : (parsed > kMaxChunkMiB ? kMaxChunkMiB : parsed);
                chunk = (uint64_t) clamped << 20;
            } else {
                std::fprintf(stderr, "strata: vmm: ignoring invalid STRATA_VMM_CHUNK_MIB='%s' (using 16 MiB)\n", v);
            }
        }
        g = (chunk + g - 1) / g * g;   // hipMemCreate takes any multiple of the minimum; keep it one
#else
        if (g < (2u << 20)) g = 2u << 20;   // CUDA keeps its usual 2 MiB: no mapping-count cap there
#endif
        a.gran = g;
#if defined(STRATA_USE_HIP)
        // The startup probe (halo-opt-5 plan): attribute + granularity + a dry reserve/create/map/setAccess/
        // unmap/release/free cycle of one chunk.  A driver that regresses degrades to vmm_available() == false -
        // the --kv-grow wiring then says so and the pools stay plain cudaMalloc - instead of misbehaving later,
        // mid-request.  HIP backs a chunk with physical memory at hipMemCreate (plan §3), so the probe costs one
        // chunk (16 MiB) of RAM for a moment.
        CUdeviceptr va = 0;
        if (a.reserve(&va, (size_t) a.gran, (size_t) a.gran, 0, 0) != CUDA_SUCCESS) return;
        CUmemGenericAllocationHandle h = 0;
        if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) {
            (void) a.free_va(va, (size_t) a.gran);
            return;
        }
        CUmemAccessDesc d{};
        d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        d.location.id = a.dev;
        d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        bool probe_ok = a.map(va, (size_t) a.gran, 0, h, 0) == CUDA_SUCCESS &&
                        a.access(va, (size_t) a.gran, &d, 1) == CUDA_SUCCESS &&
                        hipMemsetD8((void*) (uintptr_t) va, 0xa5, (size_t) a.gran) == hipSuccess &&
                        hipDeviceSynchronize() == hipSuccess;
        if (a.unmap(va, (size_t) a.gran) != CUDA_SUCCESS) {
            std::fprintf(stderr, "strata: vmm: startup probe unmap failed\n");
            probe_ok = false;
        }
        if (a.release(h) != CUDA_SUCCESS) {
            std::fprintf(stderr, "strata: vmm: startup probe release failed\n");
            probe_ok = false;
        }
        if (a.free_va(va, (size_t) a.gran) != CUDA_SUCCESS) {
            std::fprintf(stderr, "strata: vmm: startup probe free_va failed\n");
            probe_ok = false;
        }
        if (!probe_ok) return;
#endif
        a.ok = true;
    });
    return a;
}

}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) api().release((CUmemGenericAllocationHandle) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    CUdeviceptr p = 0;
#if defined(STRATA_USE_HIP)
    // ask for the chunk alignment explicitly: HIP's own minimum (4 KiB here) is finer than our chunk size, and
    // every map_one lands a whole chunk on base_ + i * gran - the reservation must be chunk-aligned for that to hold
    if (a.reserve(&p, (size_t) (n * a.gran), (size_t) a.gran, 0, 0) != CUDA_SUCCESS) return false;
#else
    if (a.reserve(&p, (size_t) (n * a.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
#endif
    base_ = (unsigned long long) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    bool any_unmap_fail = false;
    for (int64_t i = 0; i < chunks(); ++i) {
        if (!mapped(i)) continue;
        const VmmChunk saved = h_[(size_t) i];
        const VmmChunk h = unmap(i);
        if (h != 0) {
            vmm_chunk_free(h);
        } else if (saved != 0) {
            // unmap failed: log and still release the handle so physical memory is not leaked by h_.clear()
            any_unmap_fail = true;
            std::fprintf(stderr, "strata: vmm: VmmRange::release unmap(%lld) failed; forcing handle release\n",
                         (long long) i);
            vmm_chunk_free(saved);
            h_[(size_t) i] = 0;
        }
    }
    if (a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * a.gran)) != CUDA_SUCCESS || any_unmap_fail) {
        std::fprintf(stderr, "strata: vmm: VmmRange::release completed with driver error(s)\n");
    }
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    // ROCm 7.x leaves stale UTCL2 page-table permissions on subsequent chunks when
    // hipMemSetAccess spans separately hipMemMap'd granules (Strata@eea30acc / #10938).
    constexpr bool kPerGranule = true;
#else
    constexpr bool kPerGranule = false;
#endif
    return vmm_set_access_range((uint64_t) base_, a.gran, lo, hi, kPerGranule, [&](uint64_t addr, size_t len) {
        return a.access((CUdeviceptr) addr, len, &d, 1) == CUDA_SUCCESS;
    });
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS) {
        std::fprintf(stderr, "strata: vmm: VmmRange::unmap(%lld) failed\n", (long long) i);
        return 0;
    }
    h_[(size_t) i] = 0;
    return h;
}

}  // namespace strata::core

#else  // gfx906 (the wave64 HIP compat layer): no virtual memory here; the elastic K/V stays off

namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
