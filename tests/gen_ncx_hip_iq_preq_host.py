#!/usr/bin/env python3
"""Extract unmodified production Slice #2 kernels from ncx_hip_iq.cuh & ncx_kernels.cu
into a host-compilable header for tests/test_ncx_hip_iq_preq.cpp (0-ULP host CI)."""
import re
import sys
from pathlib import Path


def extract_brace_block(src: str, start_idx: int) -> str:
    brace = src.index("{", start_idx)
    depth = 0
    i = brace
    in_line_comment = False
    in_block_comment = False
    in_str = False
    while i < len(src):
        ch = src[i]
        nxt = src[i + 1] if i + 1 < len(src) else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_str:
            if ch == "\\":
                i += 1
            elif ch == '"':
                in_str = False
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[start_idx : i + 1]
        i += 1
    raise RuntimeError(f"Unclosed brace starting at {start_idx}")


def extract_decl_block(src: str, anchor: str, suffix: str = "") -> str:
    idx = src.find(anchor)
    if idx < 0:
        raise RuntimeError(f"Anchor not found: {anchor!r}")
    return extract_brace_block(src, idx) + suffix


def extract_stmt_block(src: str, start_anchor: str, end_anchor: str) -> str:
    s = src.find(start_anchor)
    if s < 0:
        raise RuntimeError(f"Start anchor not found: {start_anchor!r}")
    e = src.find(end_anchor, s)
    if e < 0:
        raise RuntimeError(f"End anchor not found: {end_anchor!r}")
    return src[s:e]


def rewrite_launches(code: str) -> str:
    # Rewrite KERNEL<...>(args) or KERNEL(args) launched with <<<grid, block, 0, st>>>(args)
    pat = re.compile(
        r"([A-Za-z_][A-Za-z0-9_]*(?:\s*<[^<>]+>)?)\s*<<<(.*?)>>>\s*\("
    )
    out = []
    pos = 0
    while True:
        m = pat.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        out.append(code[pos : m.start()])
        kernel = m.group(1).strip()
        cfg = m.group(2)
        parts = []
        depth = 0
        cur = []
        for ch in cfg:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        parts.append("".join(cur).strip())
        assert len(parts) == 4, f"Expected 4 launch params, got {parts}"
        grid, block, smem, st = parts
        assert smem == "0", f"Expected smem=0, got {smem}"
        # Find matching ')'
        i = m.end()
        d = 1
        while i < len(code) and d > 0:
            if code[i] == "(":
                d += 1
            elif code[i] == ")":
                d -= 1
            i += 1
        args = code[m.end() : i - 1].strip()
        out.append(f"NCX_HOST_LAUNCH(({kernel}), ({grid}), ({block}), ({st}), {args})")
        pos = i
    return "".join(out)


def rewrite_shared_for_host(code: str) -> str:
    # Replace `__shared__` with `static` (each CTA runs one grid block at a time on 256 std::threads)
    # and strip CUDA/HIP-only `#pragma unroll` directives so host g++15 compiles cleanly under -Werror.
    code = re.sub(r"^\s*#pragma\s+unroll[^\n]*\n", "", code, flags=re.MULTILINE)
    return code.replace("__shared__", "static")


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: gen_ncx_hip_iq_preq_host.py <ncx_dir> <out_hpp>\n")
        return 2
    ncx_dir = Path(sys.argv[1])
    out_hpp = Path(sys.argv[2])

    iq_src = (ncx_dir / "ncx_hip_iq.cuh").read_text()
    ku_src = (ncx_dir / "ncx_kernels.cu").read_text()

    # Check DPP include order invariant in ncx_kernels.cu
    i_hpp = ku_src.find('#include "ncx_kernels.hpp"')
    i_dpp = ku_src.find('#include "ncx_hip_dpp.cuh"')
    i_cod = ku_src.find('#include "ncx_codec.cuh"')
    dpp_order_ok = (0 <= i_hpp < i_dpp < i_cod)

    # Extract hipiq functions (verbatim from production ncx_hip_iq.cuh)
    hipiq_pieces = [
        extract_decl_block(iq_src, "__device__ __forceinline__ float wsum32("),
        extract_decl_block(iq_src, "__device__ __forceinline__ uint16_t rd16_a2("),
        extract_decl_block(iq_src, "__device__ __forceinline__ uint32_t rd32_a2("),
        extract_decl_block(iq_src, "__device__ __forceinline__ int sign_negate4("),
        extract_decl_block(iq_src, "__device__ __forceinline__ int iq4nl_unpack4("),
        extract_decl_block(iq_src, "__device__ __forceinline__ void r4_lut16("),
        extract_decl_block(iq_src, "__host__ __device__ __forceinline__ int sb_bytes_all("),
        extract_decl_block(iq_src, "constexpr int sb_bytes_const("),
        extract_decl_block(iq_src, "template <int CODE>\n__device__ __forceinline__ void dec8_i8("),
        extract_decl_block(iq_src, "template <int CODE>\n__device__ __forceinline__ float dot8_dp4a("),
        extract_decl_block(iq_src, "__device__ __forceinline__ void quant8_sub32("),
        extract_stmt_block(
            iq_src,
            "struct HipActBuf {",
            "template <bool ACT>\n__global__ void __launch_bounds__(32) k_quant_x_hip(",
        ),
        extract_decl_block(iq_src, "template <bool ACT>\n__global__ void __launch_bounds__(32) k_quant_x_hip("),
        extract_decl_block(iq_src, "template <int CODE, int MT, int RW, typename OutT>\n__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast3k("),
        extract_decl_block(iq_src, "struct GdpIqGroup {", ";"),
        extract_decl_block(iq_src, "template <int CODE, int MT, int RW>\n__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast3k_grp("),
        extract_decl_block(iq_src, "template <int CODE>\ninline void dispatch_gemv_iq_grp("),
        extract_decl_block(iq_src, "template <int MT>\n__global__ void __launch_bounds__(256) k_gemv_bf16_pair_hip("),
        extract_decl_block(iq_src, "inline void launch_gdp_in_iq6_hip("),
        extract_decl_block(iq_src, "__device__ __forceinline__ int8_t* hbuf_aq_ptr("),
        extract_decl_block(iq_src, "__device__ __forceinline__ const int8_t* hbuf_aq_cptr("),
        extract_decl_block(iq_src, "__device__ __forceinline__ float* hbuf_as_ptr("),
        extract_decl_block(iq_src, "__device__ __forceinline__ const float* hbuf_as_cptr("),
        extract_decl_block(iq_src, "__device__ __forceinline__ void epilogue_act_q32_128("),
        extract_decl_block(iq_src, "__global__ void __launch_bounds__(96) k_quant_zb_hip("),
        extract_decl_block(iq_src, "template <int CODE>\n__global__ void __launch_bounds__(256) k_expert_iq_w1_hip_preq("),
        extract_decl_block(iq_src, "template <int CODE>\n__global__ void __launch_bounds__(256) k_expert_iq_w1_hip("),
        extract_decl_block(iq_src, "template <int CODE>\ninline void launch_w1_one_preq("),
    ]

    # Note: launch_gdp_in_iq6_hip calls launch_gemv_iq_hip on fallback; provide forward decl before it.
    ku_pieces = [
        extract_decl_block(ku_src, "__device__ __forceinline__ float ws_bf16_round("),
        extract_decl_block(ku_src, "__device__ __forceinline__ float2 ws_bf162_to_f32x2("),
        extract_decl_block(ku_src, "__device__ __forceinline__ uint32_t ws_f32x2_to_bf162("),
        extract_decl_block(ku_src, "template <int K4, int NREADS, bool DO_WRITE>\n__global__ void __launch_bounds__(256) k_wide_step_v4("),
    ]

    body_hipiq = "\n\n".join(hipiq_pieces)
    # Forward-declare launch_gemv_iq_hip stub before launch_gdp_in_iq6_hip
    fwd_stub = """
template <bool ACT, typename OutT>
inline bool launch_gemv_iq_hip(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                               float cs, OutT* y, cudaStream_t st, int ld_y = 0, int y_off = 0, bool x_prequant = false);
"""
    body_hipiq = body_hipiq.replace(
        "inline void launch_gdp_in_iq6_hip(",
        fwd_stub + "\ninline void launch_gdp_in_iq6_hip(",
        1,
    )
    body_hipiq = rewrite_shared_for_host(rewrite_launches(body_hipiq))
    # Avoid shadowing std::min / max inside host builds
    body_ku = rewrite_shared_for_host(rewrite_launches("\n\n".join(ku_pieces)))

    # Fix static-local inside __global__ kernels: C++ allows `static` inside template function,
    # and we mark each thread-local CTA execution strictly sequential across blocks.
    # For template kernels with different template args, each instantiation gets its own static array.
    out = [
        "// AUTO-GENERATED by tests/gen_ncx_hip_iq_preq_host.py — DO NOT EDIT.",
        "#pragma once",
        f"static constexpr bool kProdDppBeforeCodec = {'true' if dpp_order_ok else 'false'};",
        f"static constexpr long kProdLineHpp = {i_hpp};",
        f"static constexpr long kProdLineDpp = {i_dpp};",
        f"static constexpr long kProdLineCodec = {i_cod};",
        "",
        "namespace ncx::hipiq {",
        body_hipiq,
        "}  // namespace ncx::hipiq",
        "",
        "namespace ncx {",
        body_ku,
        "}  // namespace ncx",
        "",
    ]
    out_hpp.parent.mkdir(parents=True, exist_ok=True)
    out_hpp.write_text("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
