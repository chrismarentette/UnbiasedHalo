// tests/core/ik2_logpos_test.cpp - unit & negative-control test for IK2_LOGPOS TSV writer and compat arg parser.
#include "../../src/ik2/ik2_logpos.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void test_write_rows_and_format() {
    const int n_vocab = 6;
    const int T = 2;
    // Row 0: peak at idx 2 (3.0), target idx 1 (1.0), extra idx 5 (-10.0)
    // Row 1: peak at idx 4 (2.0), target idx 4 (2.0), extra idx 5 (1.5)
    const float logits[T * n_vocab] = {
        0.0f, 1.0f, 3.0f, -1.0f, 0.5f, -10.0f,
        -2.0f, 0.0f, 1.0f, 0.5f, 2.0f, 1.5f,
    };
    const int targets[T] = {1, 4};

    std::FILE* tmp = std::tmpfile();
    assert(tmp != nullptr);
    std::string err;
    const bool ok = ik2_logpos_write_rows(logits, T, n_vocab, 100, targets, 5, 4, tmp, err);
    assert(ok);
    assert(err.empty());

    std::rewind(tmp);
    char buf[4096];
    std::vector<std::string> lines;
    while (std::fgets(buf, sizeof(buf), tmp)) {
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) lines.push_back(s);
    }
    std::fclose(tmp);
    assert(lines.size() == 2);

    // Parse row 0: 8 fixed fields + 4 top-k fields = 12 tab-separated fields
    auto split_tabs = [](const std::string& line) {
        std::vector<std::string> out;
        size_t pos = 0;
        for (;;) {
            size_t tab = line.find('\t', pos);
            if (tab == std::string::npos) {
                out.push_back(line.substr(pos));
                break;
            }
            out.push_back(line.substr(pos, tab - pos));
            pos = tab + 1;
        }
        return out;
    };

    const auto f0 = split_tabs(lines[0]);
    assert(f0.size() == 12);
    assert(std::stoll(f0[0]) == 100);
    assert(std::stoi(f0[1]) == 1);
    assert(std::stoll(f0[3]) == 2);
    assert(std::stoi(f0[5]) == 0);   // argmax != target
    // Verify logsumexp math on row 0
    double sum0 = 0.0, sum0_no5 = 0.0;
    for (int v = 0; v < n_vocab; ++v) {
        double e = std::exp((double) logits[v] - 3.0);
        sum0 += e;
        if (v != 5) sum0_no5 += e;
    }
    const double lse0 = 3.0 + std::log(sum0);
    const double exp_lp_tgt0 = 1.0 - lse0;
    const double exp_lp_without0 = 1.0 - (3.0 + std::log(sum0_no5));
    assert(std::fabs(std::stod(f0[2]) - exp_lp_tgt0) < 1e-7);
    assert(std::fabs(std::stod(f0[7]) - exp_lp_without0) < 1e-7);
    // Top-1 id in topk list must be 2
    assert(f0[8].rfind("2:", 0) == 0);
    assert(f0[9].rfind("1:", 0) == 0);

    const auto f1 = split_tabs(lines[1]);
    assert(f1.size() == 12);
    assert(std::stoll(f1[0]) == 101);
    assert(std::stoi(f1[1]) == 4);
    assert(std::stoll(f1[3]) == 4);
    assert(std::stoi(f1[5]) == 1);   // argmax == target

    // Negative control: non-finite logits must fail loudly
    float bad_logits[n_vocab] = {0.0f, NAN, 1.0f, 0.0f, 0.0f, 0.0f};
    std::FILE* tmp2 = std::tmpfile();
    assert(tmp2 != nullptr);
    std::string bad_err;
    const bool bad_ok = ik2_logpos_write_rows(bad_logits, 1, n_vocab, 0, targets, 5, 4, tmp2, bad_err);
    std::fclose(tmp2);
    assert(!bad_ok);
    assert(!bad_err.empty());
}

static void test_compat_args_and_env() {
    int chunk = 2048;
    std::vector<int> eos;
    std::string drafting = "on";
    int kv_cli = -1;
    bool died = false;
    auto die_fn = [&](const std::string&) { died = true; };

    std::vector<std::string> args = {
        "--expert-cache", "1", "--adapt-every", "100000", "--pcie-frac", "0",
        "--suffix-draft", "0", "--prompt-cache", "0", "--kv", "fp16",
        "--short-read", "1064", "--prefill", "512", "--eos-ids", "199999,200006",
        "--resident-experts",
    };
    for (size_t i = 0; i < args.size(); ++i) {
        auto next = [&]() -> std::string { return args[++i]; };
        const bool handled = ik2_logpos_compat_arg(args[i], next, chunk, eos, drafting, kv_cli, die_fn);
        assert(handled);
    }
    assert(!died);
    assert(chunk == 512);
    assert(drafting == "off");
    assert(kv_cli == 0);
    assert(eos.size() == 2 && eos[0] == 199999 && eos[1] == 200006);

    // Unknown arg returns false
    auto dummy_next = [&]() -> std::string { return ""; };
    assert(!ik2_logpos_compat_arg("--definitely-unknown", dummy_next, chunk, eos, drafting, kv_cli, die_fn));

    // Env precedence: IK2_LOGPOS beats STRATA_LOGPOS
    setenv("STRATA_LOGPOS", "/tmp/strata.tsv", 1);
    assert(std::string(ik2_logpos_env_path()) == "/tmp/strata.tsv");
    setenv("IK2_LOGPOS", "/tmp/ik2.tsv", 1);
    assert(std::string(ik2_logpos_env_path()) == "/tmp/ik2.tsv");
    unsetenv("IK2_LOGPOS");
    unsetenv("STRATA_LOGPOS");
    assert(ik2_logpos_env_path() == nullptr);
}

int main() {
    test_write_rows_and_format();
    test_compat_args_and_env();
    std::printf("ik2_logpos_test OK\n");
    return 0;
}
