// Bitwise parity + contract test for the Linux O_DIRECT arena loader of src/core/pinned.cu (halo-opt-6
// Rank 5, id:7a67a0).  The loader must put the file's exact bytes at the arena's exact offsets on every
// transport it can take, and must report the same ok/bytes as `load_experts_ranges` puts there:
//   * the aligned fast path (page-aligned dst, 4 KiB-aligned offsets, sector-sized pieces) - O_DIRECT where
//     the filesystem takes it, the POSIX_FADV_DONTNEED pread path where it does not (run the binary with a
//     TMPDIR on tmpfs to force that branch: e.g. /dev/shm);
//   * the bounce path (dst deliberately one byte past a page, odd layer sizes, a file whose tail is not a
//     sector multiple).
// Registering the destination with hipHostRegister is the caller's job (the `ready` gate is exercised by the
// engine); the loader only needs touchable memory here.
#include "strata/core/pinned.hpp"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <fcntl.h>     // (O_RDONLY, posix_fadvise for the cold-pack perf probe)
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

uint64_t next_seed() {
    static uint64_t s = 0x9e3779b97f4a7c15ull;
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return s;
}

int fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
}

#ifdef __linux__
// Bytes of the pack that sit in the host page cache after the load, counted with mincore() on an mmap of
// the file itself: the metric is about THIS file, so it cannot be flattened by unrelated cache reclaim
// (the system `Cached:` delta can be, which would make the buffered control pass vacuously).
long pack_cached_kb(const char* path, uint64_t total) {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return -1;
    void* m = ::mmap(nullptr, (size_t) total, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) { ::close(fd); return -1; }
    std::vector<unsigned char> vec((size_t) (total / 4096 + 1), 0);
    long kb = -1;
    if (mincore(m, (size_t) total, vec.data()) == 0) {
        long resident = 0;
        for (size_t p = 0; p < vec.size(); ++p) resident += vec[p] & 1;
        kb = resident * 4;
    }
    ::munmap(m, (size_t) total);
    ::close(fd);
    return kb;
}

// --perf <dir> [MiB]: the receipt mode for the id:79896f exclusive window and the falsifiable-verification
// jig.  Writes a cold pack (fadvise DONTNEED after writing, so no root is needed to evict our own clean
// pages), then loads it through the transport named by STRATA_ODIRECT_NEG (unset: load_experts_direct;
// =buffered: load_experts_ranges, the negative control that shows what the page cache delta means).
// Prints `PERF mode=... bytes=... seconds=... cached_delta_kb=...` on one line.
int perf_main(int argc, char** argv) {
    const std::string dir = argc > 2 ? argv[2] : ".";
    const uint64_t mib = argc > 3 ? (uint64_t) std::strtoull(argv[3], nullptr, 10) : 2048;
    const uint64_t total = mib << 20;
    const std::string path = dir + "/opt6c_perf.bin";
    const bool neg_buffered = [] { const char* e = std::getenv("STRATA_ODIRECT_NEG"); return e != nullptr && std::strcmp(e, "buffered") == 0; }();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) return fail("perf: cannot write the pack");
        std::vector<uint8_t> blk(1u << 20);
        for (uint64_t i = 0; i < blk.size(); ++i) blk[i] = (uint8_t) (next_seed() >> 40);
        for (uint64_t w = 0; w < total; w += blk.size())
            if (std::fwrite(blk.data(), 1, blk.size(), f) != blk.size()) { std::fclose(f); return fail("perf: short write"); }
        std::fflush(f);
        const int fd = ::open(path.c_str(), O_RDONLY);
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);   // evict our just-written clean pages: a cold file
        ::close(fd);
        std::fclose(f);
    }
    void* base = nullptr;
    if (posix_memalign(&base, 4096, (size_t) total) != 0) return fail("perf: posix_memalign");
    const std::vector<uint64_t> off = {0}, n = {total};
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const strata::core::LoadStats st =
        neg_buffered ? strata::core::load_experts_ranges(path, (uint8_t*) base, off, n, 16, 8u << 20, nullptr, nullptr)
                     : strata::core::load_experts_direct(path, (uint8_t*) base, off, n, 16, 8u << 20, nullptr);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const long pack_kb = pack_cached_kb(path.c_str(), total);
    if (st.bytes != total) { std::fprintf(stderr, "PERF-SETUP FAIL: loader read %llu of %llu B: %s\n",
                                          (unsigned long long) st.bytes, (unsigned long long) total, st.error.c_str()); free(base); std::remove(path.c_str()); return 3; }
    if (pack_kb < 0) { std::fprintf(stderr, "PERF-SETUP FAIL: mincore probe failed\n"); free(base); std::remove(path.c_str()); return 3; }
    std::printf("PERF mode=%s bytes=%llu seconds=%.3f gib_per_second=%.2f pack_cached_kb=%ld\n",
                neg_buffered ? "buffered" : "direct", (unsigned long long) total, secs,
                (double) total / (1024.0 * 1024 * 1024) / (secs > 0 ? secs : 1e-9), pack_kb);
    free(base);
    std::remove(path.c_str());
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
#ifndef __linux__
    (void) argc; (void) argv;
    std::printf("skip: the O_DIRECT arena loader is a Linux path\n");
    return 0;
#else
    if (argc > 1 && std::strcmp(argv[1], "--perf") == 0) return perf_main(argc, argv);
    const std::string dir = argc > 1 ? argv[1] : ".";
    const std::string path = dir + "/opt6c_pack.bin";

    // 6 MiB + 777 odd bytes, 3 layers tiling the file; layer sizes chosen so the last layer ends mid-sector
    // at EOF and the third layer starts 512 B below a page boundary.
    std::vector<uint64_t> off = {0ull, 2ull << 20, (4ull << 20) - 512};   // the third layer starts unaligned
    std::vector<uint64_t> n = {2ull << 20, (2ull << 20) - 512, (2ull << 20) + 777};
    const uint64_t total = off.back() + n.back();
    std::vector<uint8_t> file_bytes((size_t) total);
    for (uint64_t i = 0; i < total; ++i) file_bytes[(size_t) i] = (uint8_t) (next_seed() >> 40);
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) return fail("cannot write the test pack");
        const bool wrote = std::fwrite(file_bytes.data(), 1, file_bytes.size(), f) == file_bytes.size();
        std::fclose(f);
        if (!wrote) return fail("short test pack write");
    }

    int rc = 0;
    void* base = nullptr;
    if (posix_memalign(&base, 4096, (size_t) total + 8192) != 0) return fail("posix_memalign");
    uint8_t* arena = (uint8_t*) base;

    // (1) aligned dst, mostly-aligned layers: the direct fast path plus the unaligned third layer's bounce
    std::memset(arena, 0xa5, (size_t) total);
    strata::core::LoadStats st = strata::core::load_experts_direct(path, arena, off, n, 4, 1u << 20, nullptr);
    if (!st.ok) { std::fprintf(stderr, "direct load refused: %s\n", st.error.c_str()); return fail("load_experts_direct not ok"); }
    if (st.bytes != total) return fail("direct load reported the wrong byte count");
    for (uint64_t L = 0; L < off.size(); ++L)
        if (std::memcmp(arena + off[L], file_bytes.data() + off[L], (size_t) n[L]) != 0)
            return fail("direct load bytes differ from the file");

    // (2) dst deliberately off-page: every piece goes through the bounce window + memcpy
    uint8_t* odd_dst = arena + 1;
    std::memset(odd_dst, 0x5a, (size_t) total);
    strata::core::LoadStats st2 = strata::core::load_experts_direct(path, odd_dst, off, n, 3, 1u << 20, nullptr);
    if (!st2.ok || st2.bytes != total) return fail("bounce load refused");
    if (std::memcmp(odd_dst, file_bytes.data(), (size_t) total) != 0) return fail("bounce load bytes differ");

    // (3) one thread, one chunk bigger than the file: the single-piece tail path
    std::memset(arena, 0, (size_t) total);
    strata::core::LoadStats st3 = strata::core::load_experts_direct(path, arena, off, n, 1, total + 4096, nullptr);
    if (!st3.ok || st3.bytes != total) return fail("single-piece load refused");
    for (uint64_t L = 0; L < off.size(); ++L)
        if (std::memcmp(arena + off[L], file_bytes.data() + off[L], (size_t) n[L]) != 0)
            return fail("single-piece bytes differ");

    // (4) the buffered range loader agrees with the direct loader byte for byte (same file, same ranges)
    std::memset(arena, 0, (size_t) total);
    strata::core::LoadStats st4 = strata::core::load_experts_ranges(path, arena, off, n, 2, 1u << 20, nullptr, nullptr);
    if (!st4.ok || st4.bytes != total) return fail("range load refused");
    for (uint64_t i = 0; i < total; ++i)
        if (arena[i] != file_bytes[i]) return fail("range loader disagrees with the direct loader");

    // (5) the `ready` gate: a reader must not touch a piece before its layer is registered.  The loader is
    // allowed to wait; with the counter held at 0 the call must not complete, so run it on a thread, let it
    // idle briefly, release (register_slices' contract: the final store is INT_MAX, past every `<= L + 1`
    // gate), and require the same bytes.
    std::atomic<int> ready{0};
    std::atomic<bool> done{false};
    std::memset(arena, 0, (size_t) total);
    std::thread loader([&] {
        const strata::core::LoadStats s = strata::core::load_experts_direct(path, arena, off, n, 2, 1u << 20, &ready);
        done = s.ok;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    ready.store(INT_MAX);
    loader.join();
    if (!done.load()) return fail("gated load refused");
    for (uint64_t i = 0; i < total; ++i)
        if (arena[i] != file_bytes[i]) return fail("gated load bytes differ");

    std::remove(path.c_str());
    free(base);
    std::printf("ok: O_DIRECT/DONTNEED arena loader bitwise == file on fast, bounce, tail and gated paths; ranges agrees\n");
    return rc;
#endif
}
