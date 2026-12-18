// tests/prefill/tuning_table_coverage_test.cpp - halo-opt-6a: the shipped gfx1151 hipBLASLt calibration must
// carry MEASURED rows for the dense prefill shapes at every token bucket 128 .. 16384, so a cached-prefix
// agentic turn of any length picks a solution that was validated at (or beside) its own T instead of snapping
// to the 2047 bucket or falling back to rocBLAS.  Host-only: it parses the file, no GPU, no hipBLASLt.
// Usage: tuning_table_coverage_test <path-to-gfx1151-hipblaslt-<version>.txt>
#include "hipblaslt_tuning.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using strata::prefill::hipblaslt::InputType;
using strata::prefill::hipblaslt::TuningTable;

namespace {

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

struct Need { InputType type; int n, k, ldy; const char* what; };

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::printf("usage: %s <tuning file>\n", argv[0]); return 2; }

    // the header's version, read raw: this guard checks content, whatever hipBLASLt build it was tuned against
    int version = 0;
    std::string arch;
    {
        std::ifstream head(argv[1]);
        if (!head) { std::printf("FAIL: cannot open %s\n", argv[1]); return 1; }
        std::string line;
        while (std::getline(head, line)) {
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos || line[first] == '#') continue;
            std::istringstream row(line.substr(first));
            std::string magic, extra;
            if (!(row >> magic >> arch >> version) || magic != "STRATA_HIPBLASLT_TUNING_V1" || (row >> extra)) {
                std::printf("FAIL: bad tuning header: %s\n", line.c_str());
                return 1;
            }
            break;
        }
    }
    CHECK(arch == "gfx1151");

    TuningTable table;
    std::string err;
    if (!table.load(argv[1], arch, version, err)) { std::printf("FAIL: load: %s\n", err.c_str()); return 1; }
    std::printf("tuning_table_coverage_test: %s (arch %s, version %d, %zu rows)\n", argv[1], arch.c_str(), version,
                table.rows().size());

    // the dense prompt projections of QFN (Qwen3-Next-80B-A3B class) and Qwen4-35B-A3B, per the audit Rank 1
    const std::vector<Need> need = {
        {InputType::f16, 10240, 2560, 10240, "QFN qkv/gate-up f16"},
        {InputType::f16, 12288, 2560, 12288, "QFN wide f16"},
        {InputType::f16, 2560, 6144, 2560, "QFN out/ssm-out f16"},
        {InputType::bf16, 320, 10240, 320, "QFN HC down bf16"},
        {InputType::f16, 8192, 2048, 8192, "Qwen4 GDN QKV f16"},
        {InputType::f16, 2048, 4096, 2048, "Qwen4 out f16"},
    };
    const std::vector<int> buckets = {128, 256, 512, 1024, 2048, 4096, 8192, 16384};
    for (const auto& s : need) {
        for (const int b : buckets) {
            bool exact = false;
            for (const auto& r : table.rows())
                if (r.type == s.type && r.n == s.n && r.k == s.k && r.ldy == s.ldy && r.t_bucket == b) exact = true;
            if (!exact) {
                std::printf("FAIL: no calibration row for %s (%s %d x %d ldy %d) at t_bucket %d\n", s.what,
                            s.type == InputType::f16 ? "f16" : "bf16", s.n, s.k, s.ldy, b);
                ++fails;
            }
            const auto* row = table.closest(s.type, s.n, s.k, s.ldy, b);
            CHECK(row != nullptr);
        }
        // every T in the guarded window must resolve to some row (no hipBLASEx fallback by missing calibration)
        for (int t = 128; t <= 16384; t = t < 16384 ? t * 3 : t + 1)
            CHECK(table.closest(s.type, s.n, s.k, s.ldy, t) != nullptr);
    }

    std::printf(fails ? "tuning_table_coverage_test: %d FAILED\n" : "tuning_table_coverage_test: OK\n", fails);
    return fails ? 1 : 0;
}
