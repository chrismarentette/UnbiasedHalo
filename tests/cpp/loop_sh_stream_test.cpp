// tests/cpp/loop_sh_stream_test.cpp - CPU-only unit test for Bug 1 (STRATA_SH_STREAM BLAS/scratch isolation).
#include "strata/kernels/loop_adapter.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

using strata::kernels::LoopLoraDispatch;
using strata::kernels::LoopStreamLane;
using strata::kernels::LoopTarget;
using strata::kernels::is_shared_expert_target;
using strata::kernels::kLoopCublasMinTok;
using strata::kernels::select_loop_lora_dispatch;

// Assert zero BLAS-handle / scratch aliasing between any main-stream target and any shared-expert target.
bool no_alias_between(const LoopLoraDispatch& main_d, const LoopLoraDispatch& sh_d) {
    if (main_d.lane == sh_d.lane) return false;
    if (main_d.use_sh_lora_tmp == sh_d.use_sh_lora_tmp) return false;
    if (main_d.use_sh_f16_tmp == sh_d.use_sh_f16_tmp) return false;
    if (main_d.use_sh_blas == sh_d.use_sh_blas) return false;
    return true;
}

std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::string slice_fn(const std::string& src, const std::string& sig, const std::string& next_sig) {
    const size_t a = src.find(sig);
    if (a == std::string::npos) return {};
    const size_t b = next_sig.empty() ? src.size() : src.find(next_sig, a + sig.size());
    return src.substr(a, (b == std::string::npos ? src.size() : b) - a);
}

}  // namespace

int main(int argc, char** argv) {
    // 1. Target classification
    check(is_shared_expert_target(LoopTarget::kShGate), "kShGate is shared-expert");
    check(is_shared_expert_target(LoopTarget::kShUp), "kShUp is shared-expert");
    check(is_shared_expert_target(LoopTarget::kShDown), "kShDown is shared-expert");
    check(!is_shared_expert_target(LoopTarget::kGdnQkv), "kGdnQkv is main");
    check(!is_shared_expert_target(LoopTarget::kGdnOut), "kGdnOut is main");
    check(!is_shared_expert_target(LoopTarget::kQsaQ), "kQsaQ is main");
    check(!is_shared_expert_target(LoopTarget::kMoeGate), "kMoeGate is main");

    // 2. Resource isolation across n_tok = 1, 4, 8, 16, 64, 256 (both f32 and f16 paths)
    const int toks[] = {1, 4, 8, 16, 64, 256};
    const LoopTarget main_targets[] = {LoopTarget::kGdnQkv, LoopTarget::kGdnOut, LoopTarget::kQsaO, LoopTarget::kMoeGate};
    const LoopTarget sh_targets[] = {LoopTarget::kShGate, LoopTarget::kShUp, LoopTarget::kShDown};

    for (int n_tok : toks) {
        const bool expect_blas = (n_tok >= kLoopCublasMinTok);
        for (bool need_f16 : {false, true}) {
            for (LoopTarget mt : main_targets) {
                for (LoopTarget st : sh_targets) {
                    const LoopLoraDispatch md = select_loop_lora_dispatch(
                        mt, n_tok, kLoopCublasMinTok, /*has_main_blas=*/true, /*has_sh_blas=*/true,
                        need_f16, /*has_main_f16_tmp=*/true, /*has_sh_f16_tmp=*/true, 2560, 2560, 2560);
                    const LoopLoraDispatch sd = select_loop_lora_dispatch(
                        st, n_tok, kLoopCublasMinTok, /*has_main_blas=*/true, /*has_sh_blas=*/true,
                        need_f16, /*has_main_f16_tmp=*/true, /*has_sh_f16_tmp=*/true, 2560, 2560, 2560);
#if defined(STRATA_NEGCTL_SHARED_BLAS)
                    // Planted negative control simulating pre-fix shared st.blas / st.d_f16_tmp.
                    LoopLoraDispatch bad_sd = sd;
                    bad_sd.use_sh_blas = false;
                    bad_sd.use_sh_f16_tmp = false;
                    check(no_alias_between(md, bad_sd), "negctl: shared blas/f16_tmp must fail");
#else
                    check(no_alias_between(md, sd), "main and sh lanes must never alias BLAS/scratch");
#endif
                    check(md.use_blas == expect_blas, "main use_blas threshold mismatch");
                    check(sd.use_blas == expect_blas, "sh use_blas threshold mismatch");
                    check(md.lane == LoopStreamLane::kMain, "main lane mismatch");
                    check(sd.lane == LoopStreamLane::kSharedExpert, "sh lane mismatch");
                }
            }
        }
    }

    // 3. Fallback when shared-expert BLAS handle or f16 staging buffer is absent / too small
    {
        const auto no_sh_blas = select_loop_lora_dispatch(
            LoopTarget::kShGate, 64, kLoopCublasMinTok, true, false, false, true, true, 2560, 2560, 2560);
        check(!no_sh_blas.use_blas, "sh lane must not fall back to main blas when sh_blas is null");
        check(no_sh_blas.use_sh_blas, "sh lane remains pinned to sh_blas");

        const auto no_sh_f16 = select_loop_lora_dispatch(
            LoopTarget::kShDown, 64, kLoopCublasMinTok, true, true, true, true, false, 2560, 2560, 2560);
        check(!no_sh_f16.use_blas, "sh f16 lane must not fall back to main d_f16_tmp when d_sh_f16_tmp is null");
        check(no_sh_f16.use_sh_f16_tmp, "sh f16 lane remains pinned to d_sh_f16_tmp");

        const auto small_sh_f16 = select_loop_lora_dispatch(
            LoopTarget::kShDown, 64, kLoopCublasMinTok, true, true, true, true, true, 4096, 4096, 2560);
        check(!small_sh_f16.use_blas, "sh f16 lane must check max_sh_f16_in_dim (not max_f16_in_dim)");

        const auto main_unaffected = select_loop_lora_dispatch(
            LoopTarget::kGdnQkv, 64, kLoopCublasMinTok, true, false, true, true, false, 2560, 2560, 0);
        check(main_unaffected.use_blas, "main lane stays BLAS-enabled even when sh resources are absent");
    }

    // 4. Verify live loop_adapter.cu uses select_loop_lora_dispatch and has no raw st.blas/st.d_f16_tmp races
    const std::string cu_path = (argc > 1) ? std::string(argv[1]) : std::string("src/kernels/cuda/loop_adapter.cu");
    const std::string src = read_text(cu_path);
    check(!src.empty(), "must be able to read loop_adapter.cu");
    if (!src.empty()) {
        const std::string fn_f32 = slice_fn(src, "void loop_lora_add(", "void loop_lora_add_f16(");
        const std::string fn_f16 = slice_fn(src, "void loop_lora_add_f16(", "void loop_gdn_ab_epilogue(");
        check(!fn_f32.empty() && !fn_f16.empty(), "located loop_lora_add and loop_lora_add_f16");
        check(fn_f32.find("select_loop_lora_dispatch(") != std::string::npos,
              "loop_lora_add must route through select_loop_lora_dispatch");
        check(fn_f16.find("select_loop_lora_dispatch(") != std::string::npos,
              "loop_lora_add_f16 must route through select_loop_lora_dispatch");
        check(fn_f32.find("cublasSetStream(st.blas") == std::string::npos,
              "loop_lora_add must not call cublasSetStream(st.blas, ...) directly");
        check(fn_f16.find("cublasSetStream(st.blas") == std::string::npos,
              "loop_lora_add_f16 must not call cublasSetStream(st.blas, ...) directly");
        check(fn_f32.find("cublasSgemm(st.blas") == std::string::npos,
              "loop_lora_add must not call cublasSgemm(st.blas, ...) directly");
        check(fn_f16.find("cublasSgemm(st.blas") == std::string::npos,
              "loop_lora_add_f16 must not call cublasSgemm(st.blas, ...) directly");
        check(fn_f16.find("st.d_f16_tmp,") == std::string::npos,
              "loop_lora_add_f16 must not pass raw st.d_f16_tmp directly to kernels/cuBLAS");
        check(src.find("cublasDestroy(sh_blas)") != std::string::npos,
              "LoopAdapterStore::reset must destroy sh_blas");
    }

    std::printf("loop_sh_stream_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
