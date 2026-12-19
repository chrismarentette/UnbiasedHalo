// The segmented expert cache of --vram-elastic (expert_cache.hpp, #533) on the driver virtual memory that
// halo-opt-5a shipped for HIP: a shrink gives the tail's segments back, the machine notices (the device's own
// UMA-aware free figure rises), and a grow maps them again at the SAME addresses the graphs and the loan hold,
// so a full-arena write still reads back after the round trip.  The accounting proof follows vmm_test's lesson:
// no absolute byte-exact assertions under memory pressure - poll the relative delta and keep the slack.
#include "strata/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using strata::core::ExpertCache;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static const int64_t MiB = 1 << 20;

// up to ms milliseconds: cond() - the give-back is the driver's, and under pressure it is not instant
static bool poll_until(bool (*cond)(void*), void* ctx, int ms) {
    for (int t = 0; t < ms; t += 100) {
        if (cond(ctx)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return cond(ctx);
}
struct Rise { size_t from; int64_t need; };
static bool risen(void* p) {
    Rise* r = (Rise*) p;
    return strata::core::device_free_bytes() >= r->from + (size_t) r->need;
}

int main() {
    if (cudaFree(nullptr) != cudaSuccess || !strata::core::vmm_available()) {
        std::printf("vram_segment_test: no device with virtual memory - skipped\n");
        return 0;
    }
    std::string err;
    // a modest arena: 24 slots of 8 MiB in 64 MiB segments, 3 segments, 192 MiB at rest. Small enough to run
    // beside a loaded machine, big enough that the driver's free figure cannot mistake it for noise.
    const int64_t blob = 8 * MiB, seg = 64 * MiB;
    const int64_t slots_n = 24, n_layers = 2, n_expert = 12;
    ExpertCache ec;
    ec.set_segment_bytes(seg);
    CHECK(ec.open_sized(std::vector<int64_t>((size_t) slots_n, blob), n_layers, n_expert, err));
    CHECK(ec.segmented());
    CHECK(ec.segment_bytes() == seg);
    CHECK(ec.slots() == slots_n && ec.full_slots() == slots_n);
    CHECK(ec.full_bytes() == slots_n * blob);
    CHECK(ec.mapped_bytes() == ec.full_bytes());   // every segment mapped at open
    // the arena through a slot: slot 0 sits at offset 0, and its address is what the graphs hold onto
    uint8_t* a0 = ec.device_slot(0);
    uint8_t* a20 = ec.device_slot(20);
    CHECK(a0 != nullptr && a20 != nullptr && a20 == a0 + 20 * blob);

    // the arena is writable through the segments
    CHECK(cudaMemset(a0, 0x9e, (size_t) ec.mapped_bytes()) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    const size_t free0 = strata::core::device_free_bytes();
    // shrink to the first segment: the slots wholly inside it stay, the two tail segments go back to the driver
    CHECK(ec.shrink(ec.bytes_of(8), err));
    CHECK(ec.slots() == 8 && ec.mapped_bytes() == seg);
    CHECK(ec.device_slot(0) == a0 && ec.device_slot(20) == a20);   // the addresses the graphs hold do not move
    Rise r = { free0, seg / 2 };   // 128 MiB freed; slack for the driver's pace, no exact figures (vmm_test)
    CHECK(poll_until(risen, &r, 6000));
    // the shrunk slots still work
    std::vector<uint8_t> back((size_t) blob);
    CHECK(cudaMemcpy(back.data(), a0, (size_t) blob, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(back[0] == 0x9e && back[blob - 1] == 0x9e);

    // grow back over the whole arena: new physical behind the same addresses, and the engine refills it
    CHECK(ec.grow(ec.full_bytes(), err));
    CHECK(ec.slots() == slots_n && ec.mapped_bytes() == ec.full_bytes());
    CHECK(cudaMemset(a0, 0x5a, (size_t) ec.mapped_bytes()) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaMemcpy(back.data(), a20, (size_t) blob, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(back[0] == 0x5a && back[blob - 1] == 0x5a);

    ec.close();
    Rise r2 = { free0, seg };   // all 192 MiB released
    CHECK(poll_until(risen, &r2, 6000));
    if (fails == 0) std::printf("vram_segment_test: all checks passed\n");
    return fails ? 1 : 0;
}
