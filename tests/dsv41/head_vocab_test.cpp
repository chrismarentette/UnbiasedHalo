// Unit parity tests for strata-dsv41's --head-vocab and DSpark shortlist helpers (no GPU, no model).
#include "ds4_head_vocab.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace hv = strata::ds4::hv;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void write_le_i32_file(const std::string& path, const std::vector<int32_t>& ids, size_t extra_bytes = 0) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    for (int32_t id : ids) {
        const uint32_t u = (uint32_t) id;
        const uint8_t b[4] = {(uint8_t) (u & 0xff), (uint8_t) ((u >> 8) & 0xff), (uint8_t) ((u >> 16) & 0xff),
                              (uint8_t) ((u >> 24) & 0xff)};
        f.write((const char*) b, 4);
    }
    for (size_t i = 0; i < extra_bytes; ++i) {
        const char z = 0x55;
        f.write(&z, 1);
    }
}

void test_load_and_validate() {
    std::string err;
    hv::Subset s;
    const std::string tmp = (std::filesystem::temp_directory_path() / "ds4_hv_test.bin").string();

    // Reject empty, unsorted, duplicate, out-of-range
    check(!s.load_ids({}, 100, err), "empty subset rejected");
    check(!s.load_ids({3, 2, 5}, 100, err), "unsorted subset rejected");
    check(!s.load_ids({2, 2, 5}, 100, err), "duplicate subset rejected");
    check(!s.load_ids({-1, 2}, 100, err), "negative id rejected");
    check(!s.load_ids({0, 100}, 100, err), "id == vocab rejected");
    check(!s.load_ids({0, 1}, 0, err), "vocab <= 0 rejected");

    // Truncated / malformed file
    write_le_i32_file(tmp, {0, 3, 7}, 2);
    check(!s.load_file(tmp, 16, err), "non-multiple-of-4 file rejected");

    // Missing file
    check(!s.load_file(tmp + ".missing", 16, err), "missing file rejected");

    // Valid round-trip file (little-endian headerless format of tools/head_vocab.py)
    const std::vector<int32_t> ids = {0, 1, 5, 11, 15, 1024, 129279};
    write_le_i32_file(tmp, ids);
    check(s.load_file(tmp, 129280, err), "valid LE file loads");
    check(s.size() == (int32_t) ids.size(), "subset size matches");
    check(s.n_vocab == 129280, "vocab matches");
    for (size_t i = 0; i < ids.size(); ++i) {
        check(s.contains(ids[i]), "contains kept id");
        check(s.to_compact(ids[i]) == (int32_t) i, "to_compact exact");
        check(s.to_canonical((int32_t) i) == ids[i], "to_canonical exact");
    }
    check(!s.contains(2) && s.to_compact(2) == -1, "dropped id returns -1");
    check(!s.contains(-5) && s.to_compact(-5) == -1, "negative lookup returns -1");
    check(!s.contains(129280) && s.to_compact(129280) == -1, "OOB lookup returns -1");
    check(s.to_canonical(-1) == -1 && s.to_canonical((int32_t) ids.size()) == -1, "OOB compact returns -1");

    const std::vector<int32_t> cov = {0, 5, 1024, 129279};
    const std::vector<int32_t> uncov = {0, 5, 42, 129279};
    const std::vector<int32_t> oob = {0, 5, 129280};
    check(s.prompt_covered(cov.data(), cov.size()), "covered prompt passes");
    check(!s.prompt_covered(uncov.data(), uncov.size()), "uncovered prompt fails");
    check(!s.prompt_covered(oob.data(), oob.size()), "OOB prompt fails");

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

void test_row_gather_parity() {
    // Verify byte-exact row gathering for Q6_K (4200 B/row for dim=5120), Q8_0 (5440 B/row), BF16, and DSpark F16 (512 B/row)
    const int32_t full_rows = 32;
    const std::vector<int32_t> keep = {0, 3, 7, 8, 15, 29, 31};
    const size_t row_sizes[] = {4200, 5440, 10240, 512};
    for (size_t rb : row_sizes) {
        std::vector<uint8_t> src((size_t) full_rows * rb);
        for (int32_t r = 0; r < full_rows; ++r)
            for (size_t b = 0; b < rb; ++b)
                src[(size_t) r * rb + b] = (uint8_t) ((r * 37 + (int32_t) (b * 13)) & 0xff);

        std::vector<uint8_t> dst(keep.size() * rb, 0);
        hv::gather_rows(src.data(), rb, keep, dst.data());

        for (size_t i = 0; i < keep.size(); ++i) {
            const uint8_t* want = src.data() + (size_t) keep[i] * rb;
            const uint8_t* got = dst.data() + i * rb;
            check(std::memcmp(want, got, rb) == 0, "gather_rows byte-exact match");
        }
        check(hv::compact_matrix_bytes(src.size(), full_rows, (int32_t) keep.size()) == dst.size(),
              "compact_matrix_bytes exact");
    }
}

void test_mode_matrix_and_cli_flags() {
    std::string err, why;
    bool use_sub = false, promoted = false;

    // CLI flag validation
    check(hv::validate_cli_flags("", false, true, err), "no subset allows full logits");
    check(!hv::validate_cli_flags("", true, false, err), "fallback without head-vocab refused");
    check(!hv::validate_cli_flags("h.bin", false, true, err), "compact-only refuses full logits");
    check(hv::validate_cli_flags("h.bin", true, true, err), "fallback allows full logits");

    // Mode parsing
    hv::Mode m = hv::Mode::Auto;
    check(hv::parse_mode("auto", m) && m == hv::Mode::Auto, "parse auto");
    check(hv::parse_mode("subset", m) && m == hv::Mode::Subset, "parse subset");
    check(hv::parse_mode("full", m) && m == hv::Mode::Full, "parse full");
    check(!hv::parse_mode("bogus", m), "reject invalid mode");

    // No --head-vocab
    check(hv::resolve_mode(hv::Mode::Auto, false, false, true, use_sub, promoted, why, err) && !use_sub && !promoted,
          "no-hv auto -> full, not promoted");
    check(hv::resolve_mode(hv::Mode::Full, false, false, true, use_sub, promoted, why, err) && !use_sub && !promoted,
          "no-hv full -> full, not promoted");
    check(!hv::resolve_mode(hv::Mode::Subset, false, false, true, use_sub, promoted, why, err),
          "no-hv subset -> error");

    // Compact-only (--head-vocab without --head-vocab-fallback)
    check(hv::resolve_mode(hv::Mode::Auto, true, false, true, use_sub, promoted, why, err) && use_sub && !promoted,
          "compact-only auto covered -> subset");
    check(!hv::resolve_mode(hv::Mode::Auto, true, false, false, use_sub, promoted, why, err),
          "compact-only auto uncovered -> error");
    check(hv::resolve_mode(hv::Mode::Subset, true, false, true, use_sub, promoted, why, err) && use_sub && !promoted,
          "compact-only subset covered -> subset");
    check(!hv::resolve_mode(hv::Mode::Subset, true, false, false, use_sub, promoted, why, err),
          "compact-only subset uncovered -> error");
    check(!hv::resolve_mode(hv::Mode::Full, true, false, true, use_sub, promoted, why, err),
          "compact-only full -> error");

    // Fallback (--head-vocab + --head-vocab-fallback)
    check(hv::resolve_mode(hv::Mode::Auto, true, true, true, use_sub, promoted, why, err) && use_sub && !promoted,
          "fallback auto covered -> subset");
    check(hv::resolve_mode(hv::Mode::Auto, true, true, false, use_sub, promoted, why, err) && !use_sub && promoted,
          "fallback auto uncovered -> full + promoted");
    check(hv::resolve_mode(hv::Mode::Full, true, true, true, use_sub, promoted, why, err) && !use_sub && promoted,
          "fallback full -> full + promoted");
    check(!hv::resolve_mode(hv::Mode::Subset, true, true, false, use_sub, promoted, why, err),
          "fallback subset uncovered -> error");
}

void test_dspark_remap_roundtrip() {
    std::string err;
    hv::Subset s;
    const std::vector<int32_t> keep = {1, 4, 9, 100, 128799};
    check(s.load_ids(keep, 129280, err), "load dspark subset");

    // Simulate sampled compact draft ids -> canonical remap -> back to compact for verify()
    std::vector<int32_t> draft_compact = {0, 2, 4, 1, 3};
    std::vector<int32_t> ids = draft_compact;
    hv::remap_ids_inplace(ids.data(), ids.size(), s.sub_to_id);
    check(ids == std::vector<int32_t>({1, 9, 128799, 4, 100}), "compact -> canonical remap exact");
    hv::to_compact_inplace(ids.data(), ids.size(), s);
    check(ids == draft_compact, "canonical -> compact round-trip exact");

    // Uncovered canonical token maps to -1 and fill_point_draft sets n=0 so qof(-1)==0.0 (plain draw)
    std::vector<int32_t> mixed = {9, 42, 128799};
    hv::to_compact_inplace(mixed.data(), mixed.size(), s);
    check(mixed == std::vector<int32_t>({2, -1, 4}), "uncovered canonical maps to -1");
    int32_t qn = -1, qid = -99;
    double qp = -1.0;
    hv::fill_point_draft(mixed[0], qn, qid, qp);
    check(qn == 1 && qid == 2 && qp == 1.0, "covered point draft sets n=1, id=compact, p=1.0");
    hv::fill_point_draft(mixed[1], qn, qid, qp);
    check(qn == 0 && qid == -1 && qp == 0.0, "uncovered point draft sets n=0, p=0.0 (qof == 0.0)");
    hv::fill_point_draft(mixed[2], qn, qid, qp);
    check(qn == 1 && qid == 4 && qp == 1.0, "covered point draft after uncovered resets n=1, p=1.0");
}

}  // namespace

int main() {
    test_load_and_validate();
    test_row_gather_parity();
    test_mode_matrix_and_cli_flags();
    test_dspark_remap_roundtrip();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_head_vocab_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_head_vocab_test: PASS (all checks)\n");
    return 0;
}
