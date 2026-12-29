// tests/core/startup_unbuffered_test.cpp
//
// CPU-runnable verification of Linux O_DIRECT AIO startup fill + POSIX_FADV_DONTNEED buffered fallback
// for FileExpertSource (unbiased-halo:9b0198):
//   1. experts.bin on a real O_DIRECT filesystem (ext4/NVMe): byte-exact O_DIRECT vs buffered mmap,
//      prefetch_pairs batching, zero fd leak on end_startup_unbuffered(), clean flag restoration.
//   2. Multi-shard GGUF-in-place with deliberately non-4KiB-aligned tensor offsets AND role sizes:
//      byte-exact O_DIRECT vs buffered mmap across cross-shard layers, zero fd leak, stage_blob_
//      preserved so subsequent staged blob()/copy_blob() reads remain valid.
//   3. Graceful fallback on tmpfs (/tmp) when O_DIRECT is unsupported (zero fd leak, buffered reads exact).
//   4. STRATA_STARTUP_UNBUFFERED=0 opt-out.
//   5. Prior unbuffered() preservation: end_startup_unbuffered() leaves set_unbuffered() state intact.
//   6. release_pairs() inward page-aligned madvise(MADV_DONTNEED) + POSIX_FADV_DONTNEED safety, edge cases,
//      and empirical mincore() page-cache eviction verification on ext4/NVMe (experts.bin and GGUF).
//   7. close() resets startup_unbuffered() cleanly on reopen-after-close.
//   8. filter_profile_per_layer() pre-filter matches ExpertCache::layer_slot_range exactly.
//   9. BC-7: begin_startup_unbuffered() evicts the (0,0) probe blob again (no page-cache leak) and
//      FileExpertSource::file_position() answers the exact blob offsets / GGUF gate-role keys.
//  10. BC-7: file_read_order() sorts a scattered profile ascending by (file_idx, file_offset) as a stable
//      permutation (membership/multiplicity/input untouched), and keeps input order for (0,0)-only sources.

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include "gguf_fixture.hpp"

#include <iostream>

#if defined(__linux__)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/statfs.h>
#include <sys/vfs.h>
#include <unistd.h>
#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994
#endif

namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

// BC-7: fault a byte range in through an independent read() - models the loader reading the GGUF header.
void touch_file_pages(const fs::path& p, size_t off, size_t len) {
    std::ifstream in(p, std::ios::binary);
    require(static_cast<bool>(in), "touch open failed: " + p.string());
    in.seekg((std::streamoff) off);
    std::vector<char> buf(len);
    in.read(buf.data(), (std::streamsize) len);
    volatile char sink = 0;
    for (size_t i = 0; i < buf.size(); i += 512) sink += buf[i];
    (void) sink;
}

// BC-7: freshly written pack bytes must be CLEAN before begin() probes the cache: POSIX_FADV_DONTNEED's
// invalidate_mapping_pages() silently skips folios under writeback, so eviction assertions would race it.
void fsync_dir_files(const fs::path& dir) {
    for (const auto& e : fs::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        const int fd = ::open(e.path().c_str(), O_RDONLY);
        if (fd >= 0) {
            (void) ::fsync(fd);
            ::close(fd);
        }
    }
}

void set_env(const char* name, const char* value) {
    if (value == nullptr) unsetenv(name);
    else setenv(name, value, 1);
}

int count_open_fds() {
#if defined(__linux__)
    DIR* d = opendir("/proc/self/fd");
    require(d != nullptr, "cannot open /proc/self/fd");
    int count = 0;
    while (dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        ++count;
    }
    closedir(d);
    return count;
#else
    return 0;
#endif
}

struct TempDir {
    fs::path path;
    explicit TempDir(const fs::path& parent, const char* tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = parent / (std::string("strata-startup-ub-") + tag + "-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::vector<uint8_t> make_pattern(size_t n, uint64_t seed) {
    std::vector<uint8_t> buf(n);
    uint64_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        buf[i] = (uint8_t) ((x >> 56) ^ (i & 0xffu));
    }
    return buf;
}

bool path_is_tmpfs(const fs::path& p) {
#if defined(__linux__)
    struct statfs sf{};
    if (statfs(p.c_str(), &sf) != 0) return false;
    return (unsigned long) sf.f_type == (unsigned long) TMPFS_MAGIC;
#else
    (void) p;
    return false;
#endif
}

void fsync_file(const fs::path& p) {
    const int fd = ::open(p.c_str(), O_RDONLY);
    require(fd >= 0, "open for fsync failed: " + p.string());
    const int rc = ::fsync(fd);
    ::close(fd);
    require(rc == 0, "fsync failed: " + p.string());
}

void touch_range(const uint8_t* ptr, size_t len) {
    volatile uint8_t sink = 0;
    const long ps = ::sysconf(_SC_PAGESIZE);
    const size_t page = ps > 0 ? (size_t) ps : 4096u;
    for (size_t off = 0; off < len; off += page) sink ^= ptr[off];
    if (len > 0) sink ^= ptr[len - 1];
    (void) sink;
}

std::pair<size_t, size_t> count_resident_pages(const uint8_t* ptr, size_t len, bool interior_only) {
    const long ps = ::sysconf(_SC_PAGESIZE);
    const uintptr_t page = ps > 0 ? (uintptr_t) ps : 4096u;
    const uintptr_t start = (uintptr_t) ptr;
    const uintptr_t end = start + len;
    const uintptr_t a = interior_only ? ((start + page - 1) & ~(page - 1)) : (start & ~(page - 1));
    const uintptr_t b = interior_only ? (end & ~(page - 1)) : ((end + page - 1) & ~(page - 1));
    if (b <= a) return {0, 0};
    const size_t n_pages = (size_t) ((b - a) / page);
    std::vector<unsigned char> vec(n_pages, 0);
    const int rc = ::mincore((void*) a, (size_t) (b - a), vec.data());
    require(rc == 0, "mincore failed");
    size_t res = 0;
    for (unsigned char v : vec)
        if ((v & 1u) != 0) ++res;
    return {res, n_pages};
}

void write_experts_pack(const fs::path& dir, const std::vector<uint8_t>& data) {
    const fs::path p = dir / "experts.bin";
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write((const char*) data.data(), (std::streamsize) data.size());
    out.close();
    require((bool) out, "failed writing synthetic experts.bin");
    fsync_file(p);
}

void test_experts_bin_odirect_and_lifecycle() {
    using namespace strata::core;
    using namespace strata::kernels::cpu;
    constexpr int64_t layers = 2;
    constexpr int64_t experts = 4;
    const uint64_t blob_b = (uint64_t) BLOB;
    const uint64_t total = (uint64_t) layers * (uint64_t) experts * blob_b;
    const std::vector<uint8_t> truth = make_pattern((size_t) total, 0x9E3779B97F4A7C15ull);

    // Use cwd (ext4/NVMe in normal test runs) so O_DIRECT is actually exercised.
    TempDir dir(fs::current_path(), "bin");
    std::string err;
    bool ok_load = expert_layout_load(dir.path.string(), layers, experts, err);
    require(ok_load, "expert_layout_load: " + err);
    write_experts_pack(dir.path, truth);
    fsync_dir_files(dir.path);   // BC-7: the probe eviction assert measures a clean cache, not writeback

    FileExpertSource src;
    bool ok_open = src.open(dir.path.string(), layers, experts, err);
    require(ok_open, "open experts.bin: " + err);
    const int fd_base = count_open_fds();

    // Verify STRATA_STARTUP_UNBUFFERED=0 opt-out.
    set_env("STRATA_STARTUP_UNBUFFERED", "0");
    std::string why;
    require(!src.begin_startup_unbuffered(why), "opt-out should return false");
    require(why.find("STRATA_STARTUP_UNBUFFERED=0") != std::string::npos, "unexpected opt-out reason: " + why);
    require(!src.unbuffered() && !src.startup_unbuffered(), "opt-out left unbuffered flags set");
    require(count_open_fds() == fd_base, "opt-out leaked an fd");
    set_env("STRATA_STARTUP_UNBUFFERED", nullptr);

    // Reference buffered reads for every (layer, expert).
    std::vector<std::vector<uint8_t>> ref((size_t) (layers * experts), std::vector<uint8_t>((size_t) blob_b));
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < experts; ++e) {
            const uint8_t* p = src.blob(l, e);
            require(p != nullptr, "buffered blob() returned null");
            std::memcpy(ref[(size_t) (l * experts + e)].data(), p, (size_t) blob_b);
            require(std::memcmp(p, truth.data() + (size_t) ((l * experts + e) * (int64_t) blob_b), (size_t) blob_b) == 0,
                    "buffered blob mismatch against truth");
        }

    // Begin O_DIRECT startup fill.
    // BC-7 negative-control setup: blob (0, 0) is mapped-buffered and hot from the reference loop above.
    // Capture the MAPPED blob pointer before begin (after begin, blob() may hand out a staged direct buffer).
    const uint8_t* probe_map = src.blob_stable(0, 0);
    require(probe_map != nullptr, "blob_stable(0, 0) null before begin_startup_unbuffered");
    const auto probe_pre = count_resident_pages(probe_map, (size_t) blob_b, true);
    why.clear();
    const bool ub = src.begin_startup_unbuffered(why);
    if (!ub) {
        std::cout << "startup_unbuffered_test: experts.bin O_DIRECT skipped (" << why << ")\n";
        require(count_open_fds() == fd_base, "failed begin_startup_unbuffered leaked an fd");
        src.close();
        return;
    }
    require(src.unbuffered() && src.startup_unbuffered(), "begin_startup_unbuffered flags not set");
    // BC-7: the parity probe faulted blob (0, 0) through the mapping into the page cache; begin must have
    // dropped it again (9b0198's release_pairs path) BEFORE O_DIRECT began. PLANTED NEGATIVE CONTROL: without
    // the release_pairs(&probe_pair) call in begin_startup_unbuffered() this FAILS (interior stays resident).
    {
        const auto [res_now, pages] = count_resident_pages(probe_map, (size_t) blob_b, false);
        const auto [int_now, int_pages] = count_resident_pages(probe_map, (size_t) blob_b, true);
        std::cout << "startup_unbuffered_test: (0,0) probe blob after begin: " << probe_pre.first << "/"
                  << probe_pre.second << " -> " << res_now << "/" << pages << " (interior " << int_now << "/"
                  << int_pages << ")\n";
        require(probe_pre.second > 4 && probe_pre.first == probe_pre.second,
                "expected the probe blob fully resident before begin: " + std::to_string(probe_pre.first) + "/" +
                    std::to_string(probe_pre.second));
        require(int_pages > 2, "expected a multi-page probe blob for the leak check");
        require(int_now == 0, "the (0,0) probe blob leaked in the page cache: interior " +
                                  std::to_string(int_now) + "/" + std::to_string(int_pages) + " pages resident");
        require(res_now <= 2, "expected <= 2 boundary pages for the released probe blob, got " +
                                  std::to_string(res_now) + "/" + std::to_string(pages));
    }
    // BC-7 sort key: experts.bin is one file, so the key is the blob's exact byte offset, monotone in (layer, expert).
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < experts; ++e) {
            const auto pos = src.file_position(l, e);
            require(pos.first == 0, "experts.bin file_position must use file index 0");
            require(pos.second == (uint64_t) ((l * experts + e) * (int64_t) blob_b),
                    "experts.bin file_position offset mismatch at (" + std::to_string(l) + "," +
                        std::to_string(e) + ")");
        }
    require(src.file_position(-1, 0) == std::make_pair((int64_t) 0, (uint64_t) 0) &&
                src.file_position(layers, 0) == std::make_pair((int64_t) 0, (uint64_t) 0) &&
                src.file_position(0, experts) == std::make_pair((int64_t) 0, (uint64_t) 0),
            "out-of-range file_position must answer the default (0, 0)");
    const int fd_with_ub = count_open_fds();
    require(fd_with_ub == fd_base + 1, "expected exactly 1 O_DIRECT fd for experts.bin");

    // Batch prefetch_pairs + byte-exact verification.
    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < experts; ++e)
            pairs.emplace_back((int32_t) l, (int32_t) e);
    src.prefetch_pairs(pairs.data(), (int64_t) pairs.size());

    // release_pairs() must return false while unbuffered.
    require(!src.release_pairs(pairs.data(), (int64_t) pairs.size()), "release_pairs should be false when unbuffered");

    for (size_t i = 0; i < pairs.size(); ++i) {
        const auto [l, e] = pairs[i];
        const uint8_t* b = src.blob_stable(l, e);
        require(b != nullptr, "O_DIRECT blob_stable() returned null");
        require(std::memcmp(b, ref[(size_t) (l * experts + e)].data(), (size_t) blob_b) == 0,
                "O_DIRECT experts.bin byte mismatch vs buffered mmap at pair " + std::to_string(i));
    }
    require(src.direct_fallbacks() == 0, "O_DIRECT experts.bin fell back unexpectedly");

    // End O_DIRECT startup fill: must close fd, clear flags, restore buffered reads.
    why.clear();
    const bool end_ok = src.end_startup_unbuffered(why);
    require(end_ok, "end_startup_unbuffered failed: " + why);
    require(!src.unbuffered() && !src.startup_unbuffered(), "end_startup_unbuffered left unbuffered flags set");
    require(count_open_fds() == fd_base, "end_startup_unbuffered leaked an O_DIRECT fd");

    // Idempotent second call.
    require(src.end_startup_unbuffered(why), "second end_startup_unbuffered failed");
    require(count_open_fds() == fd_base, "second end_startup_unbuffered changed fd count");

    // Buffered release_pairs() edge cases + normal path + empirical mincore() eviction proof.
    require(!src.release_pairs(nullptr, 1), "release_pairs accepted null");
    require(!src.release_pairs(pairs.data(), 0), "release_pairs accepted n=0");
    const std::pair<int32_t, int32_t> bad_pairs[2] = {{-1, 0}, {layers, 0}};
    require(!src.release_pairs(bad_pairs, 2), "release_pairs accepted out-of-bounds pairs");
    const uint8_t* evict_ptr = src.blob(0, 0);
    require(evict_ptr != nullptr, "blob(0, 0) null before mincore test");
    touch_range(evict_ptr, (size_t) blob_b);
    const auto [res_before, total_pages] = count_resident_pages(evict_ptr, (size_t) blob_b, false);
    const auto [int_before, int_pages] = count_resident_pages(evict_ptr, (size_t) blob_b, true);
    require(total_pages > 4 && int_pages > 2, "expected multi-page expert blob for mincore test");
    require(res_before == total_pages && int_before == int_pages,
            "expected all blob pages resident after touch: " + std::to_string(res_before) + "/" +
                std::to_string(total_pages));
    require(src.release_pairs(pairs.data(), (int64_t) pairs.size()), "release_pairs failed on buffered experts.bin");
    const auto [res_after, total_after] = count_resident_pages(evict_ptr, (size_t) blob_b, false);
    const auto [int_after, int_after_total] = count_resident_pages(evict_ptr, (size_t) blob_b, true);
    require(total_after == total_pages && int_after_total == int_pages, "mincore page count changed");
    std::cout << "startup_unbuffered_test: experts.bin mincore eviction " << res_before << "->" << res_after
              << "/" << total_pages << " (interior " << int_before << "->" << int_after << "/" << int_pages << ")\n";
    require(int_after == 0, "expected 0 interior pages resident after release_pairs(), got " +
                                std::to_string(int_after) + "/" + std::to_string(int_pages));
    require(res_after <= 2, "expected <= 2 boundary pages resident after release_pairs(), got " +
                                std::to_string(res_after) + "/" + std::to_string(total_pages));

    // Verify buffered reads are still byte-exact after release_pairs() and end_startup_unbuffered().
    std::vector<uint8_t> copy((size_t) blob_b);
    require(src.copy_blob(1, 2, copy.data()) && copy == ref[(size_t) (1 * experts + 2)],
            "post-end buffered copy_blob mismatch");

    // Verify close() resets startup_ub_ cleanly on reopen-after-close without end_startup_unbuffered().
    why.clear();
    require(src.begin_startup_unbuffered(why), "second begin_startup_unbuffered failed: " + why);
    require(src.startup_unbuffered() && src.unbuffered(), "flags not set before close()");
    src.close();
    require(!src.startup_unbuffered() && !src.unbuffered(), "close() left startup_ub_/unbuffered() set");
    require(count_open_fds() == fd_base - 1, "close() leaked an fd while startup_ub_ was active");
    const bool reopen_clean_ok = src.open(dir.path.string(), layers, experts, err);
    require(reopen_clean_ok, "reopen after close() failed: " + err);
    require(!src.startup_unbuffered() && !src.unbuffered(), "reopen after close() saw stale startup_ub_");
    require(count_open_fds() == fd_base, "reopen after close() fd count mismatch");
    why.clear();
    require(src.begin_startup_unbuffered(why), "begin_startup_unbuffered after close/reopen failed: " + why);
    require(src.end_startup_unbuffered(why), "end_startup_unbuffered after close/reopen failed: " + why);
    require(count_open_fds() == fd_base, "fd leak after close/reopen startup cycle");

    // Verify prior set_unbuffered() state is preserved when begin_startup_unbuffered() is declined.
    set_env("STRATA_UNBUFFERED_LOAD", "1");
    const bool set_ub_ok = src.set_unbuffered(0, why);
    require(set_ub_ok, "set_unbuffered failed: " + why);
    set_env("STRATA_UNBUFFERED_LOAD", nullptr);
    const int fd_prior = count_open_fds();
    require(src.unbuffered(), "set_unbuffered did not enable unbuffered()");
    require(!src.begin_startup_unbuffered(why), "begin_startup_unbuffered should decline when already unbuffered");
    require(!src.startup_unbuffered(), "startup_unbuffered should stay false when declined");
    require(src.end_startup_unbuffered(why), "end_startup_unbuffered should no-op cleanly");
    require(src.unbuffered(), "end_startup_unbuffered wrongly cleared prior set_unbuffered() state");
    require(count_open_fds() == fd_prior, "prior unbuffered fd count changed");

    src.close();

    // Deterministic open_direct() failure fallback: unlink experts.bin after open() so mmap stays live
    // while O_DIRECT open() fails with ENOENT on every Linux kernel.
    const bool reopen_ok = src.open(dir.path.string(), layers, experts, err);
    require(reopen_ok, "reopen experts.bin for fallback test: " + err);
    const int fd_fb = count_open_fds();
    std::error_code ec;
    fs::remove(dir.path / "experts.bin", ec);
    why.clear();
    require(!src.begin_startup_unbuffered(why), "unlinked experts.bin must fall back from O_DIRECT");
    require(!why.empty() && !src.unbuffered() && !src.startup_unbuffered(),
            "failed open_direct fallback left bad state: " + why);
    require(count_open_fds() == fd_fb, "failed open_direct leaked an fd");
    const uint8_t* fb_blob = src.blob(0, 1);
    require(fb_blob != nullptr && std::memcmp(fb_blob, ref[1].data(), (size_t) blob_b) == 0,
            "buffered mmap read failed after open_direct fallback");
    src.close();
    std::cout << "startup_unbuffered_test: experts.bin O_DIRECT + fallback + lifecycle PASS\n";
}

#if defined(STRATA_NATIVE_EXPERTS)
void test_gguf_multishard_unaligned_odirect() {
    using namespace strata::core;
    using namespace strata::kernels::cpu;
    // Two layers, 4 experts, split across two GGUF shards so BOTH layers cross the shard boundary,
    // and IQ3_XXS / IQ2_XS role sizes + 32-byte GGUF data_start guarantee non-4KiB-aligned offsets & sizes.
    constexpr int64_t layers = 2;
    constexpr int64_t experts = 4;
    constexpr int64_t embd = 2560;
    constexpr int64_t ff = 640;
    constexpr int ggml_iq3_xxs = 18;
    constexpr int ggml_iq2_xs = 17;
    constexpr int ggml_iq4_nl = 20;

    std::string err;
    NativeFmt f0, f1;
    const bool nf0 = native_fmt(ggml_iq3_xxs, ggml_iq4_nl, embd, ff, f0, err);
    require(nf0, "native_fmt layer 0: " + err);
    const bool nf1 = native_fmt(ggml_iq2_xs, ggml_iq4_nl, embd, ff, f1, err);
    require(nf1, "native_fmt layer 1: " + err);
    require(f0.up_off % 4096 != 0 && f1.up_off % 4096 != 0, "expected non-4KiB-aligned gate/up role sizes");

    TempDir dir(fs::current_path(), "gguf");
    const fs::path s0 = dir.path / "model-00001-of-00002.gguf";
    const fs::path s1 = dir.path / "model-00002-of-00002.gguf";

    // Shard 0 holds blk.0 gate, blk.0 up, blk.1 gate. Metadata string forces data_start % 4096 != 0.
    std::vector<fixture::Tensor> t0 = {
        {"blk.0.ffn_gate_exps.weight", {(uint64_t) embd, (uint64_t) ff, (uint64_t) experts}, (uint32_t) ggml_iq3_xxs, 11},
        {"blk.0.ffn_up_exps.weight",   {(uint64_t) embd, (uint64_t) ff, (uint64_t) experts}, (uint32_t) ggml_iq3_xxs, 23},
        {"blk.1.ffn_gate_exps.weight", {(uint64_t) embd, (uint64_t) ff, (uint64_t) experts}, (uint32_t) ggml_iq2_xs,  37},
    };
    auto kv0 = fixture::split_keys(0, 2, t0.size());
    kv0.push_back(fixture::str("general.name", "unaligned-odirect-shard0-padding-abc"));
    const fixture::Written w0 = fixture::write(s0, kv0, t0);

    // Shard 1 holds blk.0 down, blk.1 up, blk.1 down.
    std::vector<fixture::Tensor> t1 = {
        {"blk.0.ffn_down_exps.weight", {(uint64_t) ff, (uint64_t) embd, (uint64_t) experts}, (uint32_t) ggml_iq4_nl,  53},
        {"blk.1.ffn_up_exps.weight",   {(uint64_t) embd, (uint64_t) ff, (uint64_t) experts}, (uint32_t) ggml_iq2_xs,  71},
        {"blk.1.ffn_down_exps.weight", {(uint64_t) ff, (uint64_t) embd, (uint64_t) experts}, (uint32_t) ggml_iq4_nl,  89},
    };
    auto kv1 = fixture::split_keys(1, 2, t1.size());
    kv1.push_back(fixture::str("general.name", "unaligned-odirect-shard1-padding-xyz"));
    const fixture::Written w1 = fixture::write(s1, kv1, t1);
    fsync_file(s0);
    fsync_file(s1);

    const uint64_t g0_off = w0.data_start + w0.offsets[0];
    const uint64_t u0_off = w0.data_start + w0.offsets[1];
    const uint64_t d0_off = w1.data_start + w1.offsets[0];
    const uint64_t g1_off = w0.data_start + w0.offsets[2];
    const uint64_t u1_off = w1.data_start + w1.offsets[1];
    const uint64_t d1_off = w1.data_start + w1.offsets[2];
    require(g0_off % 4096 != 0 && u0_off % 4096 != 0 && g1_off % 4096 != 0 && d0_off % 4096 != 0,
            "fixture tensor offsets must be non-4KiB-aligned");

    // Write native_experts.txt v4 with per-role shard column.
    {
        std::ofstream meta(dir.path / "native_experts.txt");
        meta << "# strata native experts v4 (n_expert " << experts << ")\n";
        meta << "0 " << ggml_iq3_xxs << ' ' << ggml_iq4_nl << " 0 " << f0.bytes << ' '
             << g0_off << ' ' << u0_off << ' ' << d0_off << ' '
             << s0.filename().string() << ',' << s0.filename().string() << ',' << s1.filename().string() << '\n';
        meta << "1 " << ggml_iq2_xs << ' ' << ggml_iq4_nl << ' ' << (f0.bytes * (uint64_t) experts) << ' ' << f1.bytes << ' '
             << g1_off << ' ' << u1_off << ' ' << d1_off << ' '
             << s0.filename().string() << ',' << s1.filename().string() << ',' << s1.filename().string() << '\n';
        require((bool) meta, "failed writing native_experts.txt v4");
    }

    const bool v4_ok = expert_layout_load(dir.path.string(), layers, experts, err);
    require(v4_ok, "expert_layout_load v4: " + err);
    // BC-7: the loader has read the GGUF header by now - model that, then require begin() leaves page 0 alone
    // (the folio-granular probe eviction clamps clear of it).
    touch_file_pages(s0, 0, 4096);
    fsync_dir_files(dir.path);   // BC-7: clean the fixture writes before begin's probe eviction
    FileExpertSource src;
    src.set_gguf(s0.string());
    const bool gguf_ok = src.open(dir.path.string(), layers, experts, err);
    require(gguf_ok, "open GGUF in place: " + err);
    require(src.gguf_mode(), "expected gguf_mode()");
    const int fd_base = count_open_fds();

    // Capture buffered reference blobs for all (layer, expert).
    std::vector<std::vector<uint8_t>> ref((size_t) (layers * experts));
    for (int64_t l = 0; l < layers; ++l) {
        const uint64_t bsz = expert_layout().blob_bytes(l);
        for (int64_t e = 0; e < experts; ++e) {
            const uint8_t* p = src.blob(l, e);
            require(p != nullptr, "buffered GGUF blob() returned null");
            ref[(size_t) (l * experts + e)].assign(p, p + (size_t) bsz);
        }
    }

    // Begin O_DIRECT startup fill for GGUF-in-place.
    std::string why;
    if (!src.begin_startup_unbuffered(why)) {
        std::cout << "startup_unbuffered_test: GGUF O_DIRECT skipped (" << why << ")\n";
        require(count_open_fds() == fd_base, "failed GGUF begin_startup_unbuffered leaked fds");
        src.close();
        return;
    }
    require(src.unbuffered() && src.startup_unbuffered(), "GGUF begin_startup_unbuffered flags not set");
    require(count_open_fds() == fd_base + 2, "expected 2 O_DIRECT fds (one per GGUF shard)");

    // BC-7 sort key: GGUF in place answers (gate-role shard, mapped offset). NOTE: the strict mincore probe-
    // leak check lives in the experts.bin test; here the fixture's blob (0,0) shares its 2 MiB folios with
    // shard page 0 (the GGUF header), which the folio-granular eviction deliberately never drops - the same
    // large-folio rule the 9b0198 release path encodes. Header preservation is asserted below after the full
    // release_pairs sweep exactly as before.
    {
        // BC-7 sort key: GGUF in place answers (gate-role shard, mapped offset); monotone per shard, and the
        // down role of layer 0 keys to the OTHER shard - exactly what makes a hotness-order fill seek.
        const auto pos0 = src.file_position(0, 0);
        require(pos0.first == 0 && pos0.second == (uint64_t) g0_off,
                "GGUF layer-0 gate must key to shard 0 at the gate block start");
        const uint64_t stride = (uint64_t) src.file_position(0, 1).second - (uint64_t) pos0.second;
        require(stride > 0, "GGUF file_position must step forward per expert");
        for (int64_t e = 1; e < experts; ++e) {
            const auto pos = src.file_position(0, e);
            require(pos.first == 0 && (uint64_t) pos.second == (uint64_t) pos0.second + (uint64_t) e * stride,
                    "GGUF file_position must step by a constant role stride at (0," + std::to_string(e) + ")");
        }
        const auto p1 = src.file_position(1, 0);   // layer 1 gate: shard 0, past layer 0's gate block
        require(p1.first == 0 && p1.second > (uint64_t) g0_off,
                "GGUF layer-1 gate must key past layer 0 in the same shard");
        require(src.file_position(layers, 0) == std::make_pair((int64_t) 0, (uint64_t) 0),
                "out-of-range GGUF file_position must answer the default (0, 0)");
        // The probe's own folio (shard page 0's) must NOT have been dropped: the eviction clamps clear of it.
        const size_t s0_sz = (size_t) fs::file_size(s0);
        const int sfd = ::open(s0.c_str(), O_RDONLY);
        require(sfd >= 0, "open shard 0 for header check failed");
        void* smap = ::mmap(nullptr, s0_sz, PROT_READ, MAP_SHARED, sfd, 0);
        require(smap != MAP_FAILED, "mmap shard 0 for header check failed");
        const auto hdr = count_resident_pages((const uint8_t*) smap, 4096, false);
        ::munmap(smap, s0_sz);
        ::close(sfd);
        std::cout << "startup_unbuffered_test: GGUF shard0 header after begin: " << hdr.first << "/"
                  << hdr.second << "\n";
        require(hdr.first == 1, "begin_startup_unbuffered dropped the GGUF header page 0 it must never touch");
    }

    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < experts; ++e)
            pairs.emplace_back((int32_t) l, (int32_t) e);
    src.prefetch_pairs(pairs.data(), (int64_t) pairs.size());

    for (const auto& [l, e] : pairs) {
        const uint64_t bsz = expert_layout().blob_bytes(l);
        const uint8_t* b = src.blob_stable(l, e);
        require(b != nullptr, "GGUF O_DIRECT blob_stable() returned null");
        require(std::memcmp(b, ref[(size_t) (l * experts + e)].data(), (size_t) bsz) == 0,
                "GGUF O_DIRECT byte mismatch vs buffered mmap at (" + std::to_string(l) + "," + std::to_string(e) + ")");
    }
    require(src.direct_fallbacks() == 0, "GGUF O_DIRECT fell back unexpectedly");

    // End startup unbuffered: both shard O_DIRECT fds closed, stage_blob_ preserved for GGUF staged reads!
    const bool gend_ok = src.end_startup_unbuffered(why);
    require(gend_ok, "GGUF end_startup_unbuffered failed: " + why);
    require(!src.unbuffered() && !src.startup_unbuffered(), "GGUF end_startup_unbuffered left flags set");
    require(count_open_fds() == fd_base, "GGUF end_startup_unbuffered leaked O_DIRECT fd(s)");

    // Buffered release_pairs() across multi-shard GGUF must succeed cleanly and preserve data.
    // Also verify page-cache eviction on shard 0 via mincore() without holding a second live MAP_SHARED
    // mapping during release_pairs() (a second live PTE would legitimately block eviction).
    // Note: g0 starts in page 0 alongside the GGUF header, so release_pairs() protects page 0 (which on
    // Linux large-folio kernels keeps the initial header folio resident); blk.1 gate (g1) sits wholly past
    // the header folio and proves genuine multi-shard eviction (and that page 0 stays protected).
    {
        const size_t s0_bytes = (size_t) fs::file_size(s0);
        const size_t g1_len = (size_t) f1.up_off;
        // Touch via src.blob() so src's own shard mapping (m.base) holds the PTEs, matching production.
        for (const auto& [l, e] : pairs) require(src.blob(l, e) != nullptr, "GGUF blob touch failed");
        auto check_s0_residency = [&](size_t off, size_t len, bool interior_only) {
            const int sfd = ::open(s0.c_str(), O_RDONLY);
            require(sfd >= 0, "open shard 0 for mincore failed");
            void* smap = ::mmap(nullptr, s0_bytes, PROT_READ, MAP_SHARED, sfd, 0);
            require(smap != MAP_FAILED, "mmap shard 0 for mincore failed");
            const auto res = count_resident_pages((const uint8_t*) smap + off, len, interior_only);
            ::munmap(smap, s0_bytes);
            ::close(sfd);
            return res;
        };
        const auto [hdr_b, hdr_t] = check_s0_residency(0, 4096, false);
        const auto [rb, tp] = check_s0_residency((size_t) g1_off, g1_len, false);
        const auto [ib, ip] = check_s0_residency((size_t) g1_off, g1_len, true);
        require(tp > 4 && ip > 2 && rb == tp && ib == ip, "GGUF shard 0 g1 pages not resident before release_pairs");
        require(src.release_pairs(pairs.data(), (int64_t) pairs.size()), "GGUF release_pairs failed");
        const auto [hdr_a, hdr_ta] = check_s0_residency(0, 4096, false);
        const auto [ra, tpa] = check_s0_residency((size_t) g1_off, g1_len, false);
        const auto [ia, ipa] = check_s0_residency((size_t) g1_off, g1_len, true);
        std::cout << "startup_unbuffered_test: GGUF shard0 g1 mincore eviction " << rb << "->" << ra << "/" << tp
                  << " (interior " << ib << "->" << ia << "/" << ip << "; header page0 "
                  << hdr_b << "->" << hdr_a << "/" << hdr_t << ")\n";
        require(hdr_t == 1 && hdr_ta == 1 && hdr_a == 1, "GGUF header page 0 was unexpectedly evicted");
        require(tpa == tp && ipa == ip, "GGUF mincore page count changed");
        require(ia == 0, "expected 0 GGUF g1 interior pages resident after release_pairs(), got " +
                             std::to_string(ia) + "/" + std::to_string(ip));
        require(ra <= 2, "expected <= 2 GGUF g1 boundary pages resident after release_pairs(), got " +
                             std::to_string(ra) + "/" + std::to_string(tp));
    }

    // Subsequent staged blob() AND copy_blob() must still allocate properly (proves stage_blob_ wasn't zeroed!).
    for (const auto& [l, e] : pairs) {
        const uint64_t bsz = expert_layout().blob_bytes(l);
        const uint8_t* b = src.blob(l, e);
        require(b != nullptr, "post-end GGUF blob() returned null (stage_blob_ clobbered?)");
        require(std::memcmp(b, ref[(size_t) (l * experts + e)].data(), (size_t) bsz) == 0,
                "post-end GGUF blob() byte mismatch");
    }

    src.close();
    std::cout << "startup_unbuffered_test: multi-shard unaligned GGUF O_DIRECT + stage_blob_ PASS\n";
}
#endif

void test_tmpfs_graceful_fallback() {
    using namespace strata::core;
    using namespace strata::kernels::cpu;
    const fs::path tmp = "/tmp";
    if (!path_is_tmpfs(tmp)) {
        std::cout << "startup_unbuffered_test: /tmp is not tmpfs, skipping tmpfs fallback check\n";
        return;
    }
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 2;
    const uint64_t blob_b = (uint64_t) BLOB;
    const std::vector<uint8_t> truth = make_pattern((size_t) (experts * blob_b), 0x123456789ABCDEF0ull);

    TempDir dir(tmp, "tmpfs");
    std::string err;
    const bool tload_ok = expert_layout_load(dir.path.string(), layers, experts, err);
    require(tload_ok, "expert_layout_load tmpfs: " + err);
    write_experts_pack(dir.path, truth);

    FileExpertSource src;
    const bool topen_ok = src.open(dir.path.string(), layers, experts, err);
    require(topen_ok, "open tmpfs pack: " + err);
    const int fd_base = count_open_fds();

    std::string why;
    const bool ub = src.begin_startup_unbuffered(why);
    if (!ub) {
        // Older kernels / filesystems without O_DIRECT fall back cleanly with zero fd leak.
        require(!why.empty(), "tmpfs fallback reason should be populated");
        require(!src.unbuffered() && !src.startup_unbuffered(), "tmpfs fallback left unbuffered flags set");
        require(count_open_fds() == fd_base, "tmpfs fallback leaked an fd");
    } else {
        // Linux 6.x+ tmpfs may support O_DIRECT directly: verify byte-exactness and clean teardown.
        require(src.unbuffered() && src.startup_unbuffered(), "tmpfs O_DIRECT flags not set");
        require(count_open_fds() == fd_base + 1, "tmpfs O_DIRECT fd count mismatch");
        for (int64_t e = 0; e < experts; ++e) {
            const uint8_t* p = src.blob_stable(0, e);
            require(p != nullptr && std::memcmp(p, truth.data() + (size_t) (e * blob_b), (size_t) blob_b) == 0,
                    "tmpfs O_DIRECT blob mismatch");
        }
        std::string end_why;
        const bool end_ok = src.end_startup_unbuffered(end_why);
        require(end_ok, "tmpfs end_startup_unbuffered failed: " + end_why);
        require(!src.unbuffered() && !src.startup_unbuffered(), "tmpfs end_startup_unbuffered left flags set");
        require(count_open_fds() == fd_base, "tmpfs end_startup_unbuffered leaked an fd");
    }

    // Buffered reads + POSIX_FADV_DONTNEED fallback remain exact and clean.
    const std::pair<int32_t, int32_t> pairs[2] = {{0, 0}, {0, 1}};
    for (int64_t e = 0; e < experts; ++e) {
        const uint8_t* p = src.blob(0, e);
        require(p != nullptr && std::memcmp(p, truth.data() + (size_t) (e * blob_b), (size_t) blob_b) == 0,
                "tmpfs buffered blob mismatch");
    }
    require(src.release_pairs(pairs, 2), "tmpfs release_pairs failed");
    src.close();
    std::cout << "startup_unbuffered_test: tmpfs " << (ub ? "O_DIRECT" : "fallback") << " (" << why << ") PASS\n";
}

void test_per_layer_profile_prefilter() {
    using strata::core::filter_profile_per_layer;
    // Empty / invalid bounds
    require(filter_profile_per_layer({}, 4, 8, 10).empty(), "empty profile should return empty");
    require(filter_profile_per_layer({{0, 0}}, 0, 8, 10).empty(), "zero layers should return empty");
    require(filter_profile_per_layer({{0, 0}}, 4, 0, 10).empty(), "zero experts should return empty");
    require(filter_profile_per_layer({{0, 0}}, 4, 8, 0).empty(), "zero slots should return empty");

    // 3 layers, 6 experts, 7 slots -> q=2, caps: layer0=2, layer1=2, layer2=3 (matches layer_slot_range).
    const std::vector<std::pair<int32_t, int32_t>> ranked = {
        {-1, 0}, {3, 0}, {0, -1}, {0, 6},   // out of range: skipped
        {0, 1}, {0, 1}, {0, 2}, {0, 3}, {0, 4},  // layer 0: admits (0,1),(0,2); dedups (0,1); rejects (0,3),(0,4)
        {1, 5}, {1, 0}, {1, 2},                   // layer 1: admits (1,5),(1,0); rejects (1,2)
        {2, 0}, {2, 1}, {2, 2}, {2, 3},           // layer 2 (last): admits 3 slots (2,0),(2,1),(2,2); rejects (2,3)
    };
    const auto got = filter_profile_per_layer(ranked, 3, 6, 7);
    const std::vector<std::pair<int32_t, int32_t>> expected = {
        {0, 1}, {0, 2},
        {1, 5}, {1, 0},
        {2, 0}, {2, 1}, {2, 2},
    };
    require(got == expected, "per-layer prefilter mismatch for normal remainder case");

    // slots < n_layers -> q=0, only last layer receives slots (matching ExpertCache::layer_slot_range).
    const std::vector<std::pair<int32_t, int32_t>> tiny_ranked = {
        {0, 0}, {1, 0}, {2, 4}, {2, 1}, {2, 2},
    };
    const auto tiny_got = filter_profile_per_layer(tiny_ranked, 3, 6, 2);
    const std::vector<std::pair<int32_t, int32_t>> tiny_expected = {{2, 4}, {2, 1}};
    require(tiny_got == tiny_expected, "per-layer prefilter mismatch when slots < n_layers");

    std::cout << "startup_unbuffered_test: per-layer profile prefilter PASS\n";
}

void test_file_read_order_sort() {
    using namespace strata::core;
    // A source whose (file, offset) layout is deliberately scattered against the hotness order, with many
    // EQUAL keys so a lost stability is visible (multi-shard GGUF offsets collide across roles all the time).
    struct FakeSource : ExpertSource {
        const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
        std::pair<int64_t, uint64_t> file_position(int64_t l, int64_t e) const override {
            return {(l + e) % 3, (uint64_t) (((7 * e + 3 * l) % 11) * 4096)};
        }
    } fake;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (int32_t l = 0; l < 6; ++l)
        for (int32_t e = 0; e < 4; ++e) pairs.emplace_back(l, e);
    const std::vector<std::pair<int32_t, int32_t>> orig = pairs;
    const std::vector<int64_t> order = file_read_order(fake, pairs);

    // (a) a permutation: exact set membership and multiplicity, nothing added or dropped
    require(order.size() == pairs.size(), "file_read_order changed the pair count");
    std::vector<int> seen(pairs.size(), 0);
    for (int64_t i : order) {
        require(i >= 0 && i < (int64_t) pairs.size(), "file_read_order index out of range");
        ++seen[(size_t) i];
    }
    for (int s : seen) require(s == 1, "file_read_order is not a permutation (slot admission membership must not move)");

    // (b) ascending by (file_idx, file_offset) - the O_DIRECT stream direction
    for (size_t j = 1; j < order.size(); ++j) {
        const auto a = fake.file_position(pairs[(size_t) order[j - 1]].first, pairs[(size_t) order[j - 1]].second);
        const auto b = fake.file_position(pairs[(size_t) order[j]].first, pairs[(size_t) order[j]].second);
        require(!(b < a), "file_read_order is not ascending by (file_idx, file_offset)");
    }

    // (c) stable on equal keys: equal-keyed pairs keep their relative input (hotness) order
    for (size_t a = 0; a < order.size(); ++a)
        for (size_t b = a + 1; b < order.size(); ++b) {
            const auto ka = fake.file_position(pairs[(size_t) order[a]].first, pairs[(size_t) order[a]].second);
            const auto kb = fake.file_position(pairs[(size_t) order[b]].first, pairs[(size_t) order[b]].second);
            if (ka == kb)
                require(order[a] < order[b], "equal keys must keep the profile order (stable sort)");
        }

    // (d) the input itself is untouched - the caller keeps admitting pairs in hotness order
    require(pairs == orig, "file_read_order must not reorder its input");

    // (e) a source with no file position (the default (0, 0) for every pair) keeps the profile order exactly
    struct PlainSource : ExpertSource {
        const uint8_t* blob(int64_t, int64_t) override { return nullptr; }
    } plain;
    const std::vector<int64_t> plain_order = file_read_order(plain, pairs);
    for (size_t i = 0; i < plain_order.size(); ++i)
        require(plain_order[i] == (int64_t) i, "default (0, 0) sources must keep the input order");

    // and an empty profile is a clean empty permutation
    require(file_read_order(fake, {}).empty(), "empty profile must give an empty order");
    std::cout << "startup_unbuffered_test: file_read_order sort PASS\n";
}

void test_prefetch_advise_skip_predicate() {
    // Mirrors FileExpertSource::prefetch, prefetch_pairs, and advise_pairs skip predicate:
    // hybrid RAM+O_DIRECT mode must skip complement_ready_ RAM-resident and override_ lent entries.
    const auto should_skip = [](bool complement_ready, const uint8_t* resident_blob,
                                const std::vector<const uint8_t*>& overrides, size_t index) {
        if (complement_ready && resident_blob != nullptr) return true;
        if (!overrides.empty() && overrides[index] != nullptr) return true;
        return false;
    };
    const uint8_t dummy_ram = 0x5A;
    const uint8_t dummy_ovr = 0xA5;
    std::vector<const uint8_t*> no_ovr;
    std::vector<const uint8_t*> with_ovr = {nullptr, &dummy_ovr};

    // Negative control: un-lent, non-resident expert must NOT be skipped.
    require(!should_skip(false, nullptr, no_ovr, 0), "cold non-override expert must not be skipped");
    require(!should_skip(true, nullptr, with_ovr, 0), "complement_ready with null resident_blob must not be skipped");
    require(!should_skip(false, &dummy_ram, no_ovr, 0), "complement_ready=false must not skip resident_blob");

    // Positive: complement_ready_ + resident_blob OR non-null override_ must be skipped.
    require(should_skip(true, &dummy_ram, no_ovr, 0), "complement_ready resident expert must be skipped");
    require(should_skip(false, nullptr, with_ovr, 1), "override expert must be skipped");
    require(should_skip(true, &dummy_ram, with_ovr, 1), "resident+override expert must be skipped");
    std::cout << "startup_unbuffered_test: prefetch/advise skip predicate PASS\n";
}

}  // namespace

int main() {
    try {
        test_experts_bin_odirect_and_lifecycle();
#if defined(STRATA_NATIVE_EXPERTS)
        test_gguf_multishard_unaligned_odirect();
#endif
        test_tmpfs_graceful_fallback();
        test_per_layer_profile_prefilter();
        test_file_read_order_sort();
        test_prefetch_advise_skip_predicate();
        std::cout << "startup_unbuffered_test: PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "startup_unbuffered_test: FAIL: " << e.what() << '\n';
        return 1;
    }
}

#else

int main() {
    std::cout << "startup_unbuffered_test: Linux-only, skipped\n";
    return 0;
}

#endif
