// src/core/head_subset_test.cpp — CPU unit tests for strata::core::HeadSubset (Phase 2a of the
// runtime LM-head row-skipping plan).  Run through ctest as `head_subset_test`; with a GPU present
// it also exercises the device-table pair, and skips (never fails) that part when there is none.
//
// The negative cases are the POINT: this class is the runtime's only defence against a corrupt or
// hostile subset bin reaching `NativeHead::apply_subset` (a bad id index there is a row gather
// outside the tensor), so every malformed shape must be REJECTED with a specific message, and each
// negative case doubles as the negative control for the validation pass next to it.
#include "strata/core/head_subset.hpp"

#include <cuda_runtime.h>    // the device-table checks in fixture 7

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

using strata::core::HeadSubset;

static int g_fail = 0;
static void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("  FAIL: %s\n", what);
        ++g_fail;
    }
}

/// Runs `load_ids` and asserts it failed with `needle` in the message (specific-diagnostics check:
/// a bare "malformed" would pass every case and catch nothing).
static void expect_reject(std::vector<int32_t> ids, int32_t n_vocab, const char* needle, const char* what) {
    HeadSubset s;
    std::string err;
    const bool ok = s.load_ids(std::move(ids), n_vocab, err);
    check(!ok && err.find(needle) != std::string::npos, what);
    check(!s.loaded() && s.size() == 0, "a rejected load leaves the subset unloaded");
}

static void write_bin(const std::string& path, const std::vector<int32_t>& ids, int pad_bytes = 0) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        check(false, "temp file opens");
        return;
    }
    if (!ids.empty()) std::fwrite(ids.data(), sizeof(int32_t), ids.size(), f);
    for (int i = 0; i < pad_bytes; ++i) std::fputc(0, f);
    std::fclose(f);
}

static std::string temp_path(const char* tag) {
#ifndef _WIN32
    char tmpl[64];
    std::snprintf(tmpl, sizeof(tmpl), "head_subset_test_%s_XXXXXX", tag);
    const int fd = mkstemp(tmpl);
    if (fd >= 0) close(fd);
    return std::string(tmpl);
#else
    return std::string("head_subset_test_") + tag + ".bin";
#endif
}

int main() {
    const int32_t NV = 248320;    // the QFN-class runtime vocab the canary measured

    // 1. a valid subset: tables, containment, boundaries
    {
        HeadSubset s;
        std::string err;
        check(s.load_ids({0, 5, 7, 4095, 248319}, NV, err), "valid subset loads");
        check(s.size() == 5 && s.n_vocab() == NV && s.loaded(), "size/n_vocab/loaded");
        check(s.contains(0) && s.contains(248319), "endpoints contained");
        check(!s.contains(-1) && !s.contains(NV) && !s.contains(6), "excluded ids not contained");
        check(s.sub_to_id()[3] == 4095, "sub_to_id direct");
        check(s.id_to_sub()[4095] == 3 && s.id_to_sub()[6] == -1, "inverse table");
        check(s.dev_sub_to_id() == nullptr && s.dev_id_to_sub() == nullptr, "device tables null before upload");
        // the inverse and the forward table must agree on EVERY id of a small vocab
        HeadSubset d;
        check(d.load_ids({1, 2, 3}, 8, err), "dense small subset loads");
        bool agree = true;
        for (int32_t i = 0; i < 8; ++i)
            agree = agree && (d.contains(i) == (d.id_to_sub()[i] >= 0)) &&
                    (d.id_to_sub()[i] < 0 || d.sub_to_id()[d.id_to_sub()[i]] == i);
        check(agree, "forward/inverse tables agree elementwise");
    }

    // 2. negatives (each is the negative control of the validation pass named in its message)
    expect_reject({}, NV, "empty", "empty subset rejected");
    expect_reject({5, 3, 9}, NV, "not strictly ascending", "unsorted ids rejected");
    expect_reject({5, 5}, NV, "duplicate", "duplicate ids rejected");
    expect_reject({0, NV}, NV, "out of range", "id == n_vocab rejected");
    expect_reject({-3, 4}, NV, "out of range", "negative id rejected");
    {
        HeadSubset s;
        std::string err;
        check(!s.load_ids({0, 1}, 0, err) && err.find("n_vocab") != std::string::npos,
              "non-positive n_vocab rejected");
    }

    // 3. file format (the tools/head_vocab.py headerless int32 blob)
    {
        HeadSubset s;
        std::string err;
        const std::string good = temp_path("good"), bad = temp_path("bad"), rag = temp_path("rag");
        write_bin(good, {0, 16, 32, 248318});
        write_bin(bad, {8, 8});
        write_bin(rag, {1, 2, 3}, 2);
        check(s.load_file(good.c_str(), NV, err), "good file loads");
        check(s.size() == 4 && s.contains(248318), "good file contents");
        check(!s.load_file(bad.c_str(), NV, err) && err.find("duplicate") != std::string::npos,
              "bad file rejected with its diagnostic");
        std::string e2;
        check(!s.load_file(rag.c_str(), NV, e2) && e2.find("multiple of 4") != std::string::npos,
              "ragged file rejected");
        std::string e3;
        check(!s.load_file("head_subset_test_does_not_exist.bin", NV, e3) &&
                  e3.find("cannot open") != std::string::npos,
              "missing file rejected");
        std::remove(good.c_str());
        std::remove(bad.c_str());
        std::remove(rag.c_str());
    }

    // 4. prompt_covered (the fallback gate): out-of-range ids are NOT covered, never read as in-range
    {
        HeadSubset s;
        std::string err;
        check(s.load_ids({2, 4, 6}, NV, err), "cover subset loads");
        const int32_t all[] = {2, 6, 4, 2};
        check(s.prompt_covered(all, 4), "all-covered prompt passes");
        check(s.prompt_covered(nullptr, 0), "empty prompt passes");
        check(!s.prompt_covered(nullptr, 3), "null array with n > 0 is not covered");
        const int32_t miss[] = {2, 3};
        check(!s.prompt_covered(miss, 2), "missing id fails coverage");
        const int32_t oob[] = {2, NV, 4};
        check(!s.prompt_covered(oob, 3), "out-of-range id fails coverage (red zone)");
        const int32_t neg[] = {-1};
        check(!s.prompt_covered(neg, 1), "negative id fails coverage (red zone)");
    }

    // 5. intersect_ids (the draft-vocab intersection the MTP drafter will use)
    {
        HeadSubset s;
        std::string err;
        std::vector<int32_t> out;
        check(s.load_ids({1, 3, 5, 7, 9}, 16, err), "intersect subset loads");
        check(s.intersect_ids({0, 1, 2, 5, 8, 9, 15}, out, err) && out == std::vector<int32_t>({1, 5, 9}),
              "partial intersection, ascending");
        check(s.intersect_ids({0, 2, 4}, out, err) && out.empty(), "empty intersection is a success");
        check(s.intersect_ids({}, out, err) && out.empty(), "empty other is a success");
        check(s.intersect_ids({1, 3, 5, 7, 9}, out, err) && out.size() == 5, "self-intersection is full");
        check(!s.intersect_ids({5, 3}, out, err) && out.size() == 5, "unsorted other rejected, out untouched");
        check(!s.intersect_ids({2, 2}, out, err), "duplicate other rejected");
        check(!s.intersect_ids({1, 16}, out, err) && err.find("out of range") != std::string::npos,
              "out-of-range other rejected");
        HeadSubset none;
        check(!none.intersect_ids({1}, out, err), "intersection without a subset fails loudly");
    }

    // 6. move semantics (generate.cpp will move subsets around its config struct)
    {
        HeadSubset a, b;
        std::string err;
        check(a.load_ids({3, 9}, 16, err), "move source loads");
        b = std::move(a);
        check(b.size() == 2 && b.contains(9), "move target usable");
        check(a.size() == 0 && !a.loaded(), "move source emptied");
    }

    // 7. device tables, only when a device is present (the CI gate runs this on the GPU box)
    {
        HeadSubset s;
        std::string err;
        check(s.load_ids({4, 8, 151643}, 248320, err), "device subset loads");
        if (s.upload(err)) {
            std::vector<int32_t> f(3), i(248320);
            bool ok = cudaMemcpy(f.data(), s.dev_sub_to_id(), 3 * sizeof(int32_t), cudaMemcpyDeviceToHost) ==
                      cudaSuccess;
            ok = ok && cudaMemcpy(i.data(), s.dev_id_to_sub(), i.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost) == cudaSuccess;
            check(ok, "device tables copy back");
            check(ok && f[2] == 151643 && i[151643] == 2 && i[7] == -1, "device tables carry the host values");
            check(s.upload(err), "upload is idempotent");
            s.unload_device();
            check(s.dev_sub_to_id() == nullptr && s.dev_id_to_sub() == nullptr, "unload_device nulls both");
            check(s.contains(151643), "host tables survive unload_device");
        } else {
            std::printf("  (no usable device — device-table checks skipped: %s)\n", err.c_str());
        }
    }

    if (g_fail == 0) {
        std::printf("head_subset: PASS\n");
        return 0;
    }
    std::printf("head_subset: %d failures\n", g_fail);
    return 1;
}
