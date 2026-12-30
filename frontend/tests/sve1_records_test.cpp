// Pure-host unit test for src/dsv41/ds4_sve1.hpp: SVE1 parsing, F32->BF16 conversion and image-token span mapping.
// Build & run without GPU/model:
//   g++-15 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -I src/dsv41
//       frontend/tests/sve1_records_test.cpp -o /tmp/sve1_records_test && /tmp/sve1_records_test
// Planted negative control (must exit RED rc=1): -DSVE1_NEGCTL_BAD_CONVERT
#include "ds4_sve1.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <string>
#include <vector>

static int g_fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); ++g_fails; } } while (0)

static std::string tmp_path(const char* tag) {
    char b[128];
    std::snprintf(b, sizeof b, "/tmp/sve1_records_test_%s_%d.bin", tag, (int) ::getpid());
    return b;
}

int main() {
    CHECK(strata::ds4::sve1::f32_to_bf16(1.0f) == 0x3f80, "1.0 -> bf16 0x3f80");
    CHECK(strata::ds4::sve1::f32_to_bf16(-2.0f) == 0xc000, "-2.0 -> bf16 0xc000");
#ifdef SVE1_NEGCTL_BAD_CONVERT
    CHECK(strata::ds4::sve1::f32_to_bf16(1.0f) == 0x3f81, "planted negctl: wrong bf16 rounding");
#endif

    const std::string path = tmp_path("ok");
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr, "open temp file");
        if (f) {
            int32_t hdr[5] = {strata::ds4::sve1::kMagic, 2, 2, 1, 3};
            float vals[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
            std::fwrite(hdr, sizeof hdr, 1, f);
            std::fwrite(vals, sizeof(float), 6, f);
            std::fclose(f);
        }
    }
    std::vector<strata::ds4::sve1::Record> recs;
    std::string err;
    CHECK(strata::ds4::sve1::read(path, 3, recs, err), "valid SVE1 record reads");
    CHECK(recs.size() == 1 && recs[0].n == 2 && recs[0].rows.size() == 6, "record shape");
    CHECK(recs[0].rows[0] == 0x3f80 && recs[0].rows[5] == 0x40c0, "rows converted to BF16");

    std::vector<int> ids = {7, 129264, 129264, 8, 9};
    std::vector<std::pair<int64_t, size_t>> spans;
    CHECK(strata::ds4::sve1::map(ids, 129264, recs, spans, err), "record maps to first run");
    CHECK(spans.size() == 1 && spans[0].first == 1 && spans[0].second == 2, "span start/len");
    // two records for two runs
    std::vector<strata::ds4::sve1::Record> two = recs;
    two.push_back(recs[0]);
    std::vector<int> ids_two = {7, 129264, 129264, 9, 129264, 129264};
    CHECK(strata::ds4::sve1::map(ids_two, 129264, two, spans, err) && spans.size() == 2 && spans[1].first == 4,
          "two records map to two runs");
    // short second run rejected
    std::vector<int> ids_short = {129264, 129264, 9, 129264};
    CHECK(strata::ds4::sve1::map(ids_short, 129264, two, spans, err) == false,
          "short second run rejected");
    // leftover image token rejected
    std::vector<int> ids2 = {129264, 129264, 129264};
    CHECK(strata::ds4::sve1::map(ids2, 129264, recs, spans, err) == false,
          "leftover image token rejected");

    // Malformed headers are rejected before any allocation: nx*ny must equal rows, rows and total values are capped.
    auto write_header = [&](const char * tag, int32_t rows, int32_t nx, int32_t ny, int32_t width) {
        const std::string p2 = tmp_path(tag);
        std::FILE * f = std::fopen(p2.c_str(), "wb");
        if (f) {
            const int32_t hdr[5] = {strata::ds4::sve1::kMagic, rows, nx, ny, width};
            std::fwrite(hdr, sizeof hdr, 1, f);
            std::fclose(f);
        }
        return p2;
    };
    std::vector<strata::ds4::sve1::Record> bad;
    {
        const std::string p2 = write_header("badgeom", 3, 2, 2, 3);
        CHECK(strata::ds4::sve1::read(p2, 3, bad, err) == false, "nx*ny != rows rejected");
        std::remove(p2.c_str());
    }
    {
        const std::string p2 = write_header("caprows", strata::ds4::sve1::kMaxRows + 1,
                                            strata::ds4::sve1::kMaxRows + 1, 1, 3);
        CHECK(strata::ds4::sve1::read(p2, 3, bad, err) == false, "row cap rejected");
        std::remove(p2.c_str());
    }
    {
        // rows * width exceeds kMaxValues even though rows alone is under kMaxRows
        const std::string p2 = write_header("capvals", 16384, 16384, 1, 5120);
        CHECK(strata::ds4::sve1::read(p2, 5120, bad, err) == false, "value cap rejected before allocation");
        std::remove(p2.c_str());
    }
    {
        const std::string p2 = write_header("badwidth", 2, 2, 1, 4);
        CHECK(strata::ds4::sve1::read(p2, 3, bad, err) == false, "width mismatch rejected");
        std::remove(p2.c_str());
    }
    {
        const std::string p2 = write_header("zero", 0, 0, 0, 3);
        CHECK(strata::ds4::sve1::read(p2, 3, bad, err) == false, "zero geometry rejected");
        std::remove(p2.c_str());
    }
    std::remove(path.c_str());
    if (g_fails == 0) {
        std::printf("sve1_records_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "sve1_records_test: %d failure(s)\n", g_fails);
    return 1;
}
