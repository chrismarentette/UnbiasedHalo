"""tools/mtp_rt.py - plan v0.3 P6: the MTP draft layer's runtime files, from the packed MTP GGUF.

    python tools/mtp_rt.py --gguf <PolyStrata>/mtp-bf16/mtp-q2_0.gguf --out <PolyStrata>/mtp-bf16/rt
    python tools/mtp_rt.py --gguf <qwen4exp-mtp.gguf or model-00001.gguf> --out <out_dir> [--experts native|q2_0]

Writes
  experts.bin   routed experts in Q2_0 blob layout (QFN) or native GGUF layout (q4_lite, accompanied by experts.txt).
  experts.txt   present only for native experts: <gu_type> <d_type> <blob_bytes> <n_expert>
  dense.bin     every other tensor (Q8_0 projections, BF16 hyper-connections & router, F32 norms).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)
Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def f32_to_bf16(x: np.ndarray) -> bytes:
    """Round float32 array to nearest-even bfloat16 bytes."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) >> np.uint32(16)).astype(np.uint16).tobytes()


def dequant_tensor(t) -> np.ndarray:
    tt = int(t.tensor_type)
    if tt == 0:
        return np.asarray(t.data, dtype=np.float32)
    if tt == 1:
        return np.asarray(t.data, dtype=np.float16).astype(np.float32)
    if tt == 30:
        u16 = np.asarray(t.data).view(np.uint16)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)


def q2_0_quant(w: np.ndarray) -> np.ndarray:
    x = w.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(x * inv), -1, 2)
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(x * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out


def blob_of(gu: np.ndarray, dn: np.ndarray, h: int = H, ff: int = FF) -> bytes:
    """gu: (2*ff, h//64*18) Q2_0 rows (gate rows 0..ff-1, up rows ff..2*ff-1); dn: (h, ff//64*18)."""
    gub = gu.reshape(2 * ff, h // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(h, ff // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    exp_blob = 3 * (h * ff * 18 // 64)
    assert len(out) == exp_blob, (len(out), exp_blob)
    return out


def write_qwen4exp(r: gguf.GGUFReader, out: Path, experts_mode: str) -> int:
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    p = "qwen4exp."
    n_embd = int(meta[p + "embedding_length"])
    n_expert = int(meta[p + "expert_count"])
    n_ff = int(meta[p + "expert_feed_forward_length"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    hc = int(meta[p + "hyper_connection.count"])

    tens_all = {t.name: t for t in r.tensors}
    prefix = ""
    if "nextn.eh_proj.weight" not in tens_all:
        block_count = int(meta[p + "block_count"])
        n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
        if n_mtp <= 0:
            raise ValueError(f"{arch}: no nextn.eh_proj.weight or blk.<trunk>.nextn.eh_proj.weight found")
        prefix = f"blk.{block_count - n_mtp}."
    tens = {name[len(prefix):]: t for name, t in tens_all.items() if name.startswith(prefix)}

    tg = tens["ffn_gate_exps.weight"]
    tu = tens["ffn_up_exps.weight"]
    td = tens["ffn_down_exps.weight"]
    if experts_mode == "native":
        gu_t, d_t = int(tg.tensor_type), int(td.tensor_type)
        assert int(tu.tensor_type) == gu_t, (tg.tensor_type, tu.tensor_type)
        g_raw, u_raw, d_raw = np.asarray(tg.data), np.asarray(tu.data), np.asarray(td.data)
        blob_bytes = g_raw[0].nbytes + u_raw[0].nbytes + d_raw[0].nbytes
        with open(out / "experts.bin", "wb") as f:
            for e in range(n_expert):
                f.write(g_raw[e].tobytes())
                f.write(u_raw[e].tobytes())
                f.write(d_raw[e].tobytes())
        (out / "experts.txt").write_text(f"{gu_t} {d_t} {blob_bytes} {n_expert}\n", encoding="utf-8")
        exp_info = f"experts.bin {n_expert * blob_bytes} B (native type gu={gu_t} d={d_t})"
    else:
        etxt = out / "experts.txt"
        if etxt.exists():
            etxt.unlink()
        g_f = dequant_tensor(tg)
        u_f = dequant_tensor(tu)
        d_f = dequant_tensor(td)
        exp_blob = 3 * (n_embd * n_ff * 18 // 64)
        with open(out / "experts.bin", "wb") as f:
            for e in range(n_expert):
                gu_q = np.concatenate([q2_0_quant(g_f[e]), q2_0_quant(u_f[e])], axis=0)
                dn_q = q2_0_quant(d_f[e])
                f.write(blob_of(gu_q, dn_q, n_embd, n_ff))
        exp_info = f"experts.bin {n_expert * exp_blob} B (q2_0)"

    entries = []
    eh = dequant_tensor(tens["nextn.eh_proj.weight"])
    assert eh.shape == (n_embd, 2 * n_embd), eh.shape
    entries.append(("fc_embedding.weight", "q8_0", n_embd, n_embd, q8_0(eh[:, :n_embd])))
    entries.append(("fc_hidden.weight", "q8_0", n_embd, n_embd, q8_0(eh[:, n_embd:])))

    q8_map = [
        ("attn_k.weight", "self_attn.k_proj.weight"),
        ("attn_q.weight", "self_attn.q_proj.weight"),
        ("attn_v.weight", "self_attn.v_proj.weight"),
        ("attn_output.weight", "self_attn.o_proj.weight"),
        ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
        ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
        ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
    ]
    for src_name, dst_name in q8_map:
        arr = dequant_tensor(tens[src_name])
        rows, cols = arr.shape
        entries.append((dst_name, "q8_0", rows, cols, q8_0(arr)))

    f32_map = [
        ("nextn.enorm.weight", "pre_fc_norm_embedding.weight"),
        ("nextn.hnorm.weight", "pre_fc_norm_hidden.weight"),
        ("attn_k_norm.weight", "self_attn.k_norm.weight"),
        ("attn_q_norm.weight", "self_attn.q_norm.weight"),
        ("hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight"),
        ("hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight"),
        ("nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight"),
    ]
    for src_name, dst_name in f32_map:
        arr = dequant_tensor(tens[src_name]).astype(np.float32)
        entries.append((dst_name, "f32", 1, arr.size, arr.tobytes()))

    for hc_src, hc_dst in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
        if f"{hc_src}_down_inject.weight" in tens:
            di = dequant_tensor(tens[f"{hc_src}_down_inject.weight"])
            dn, inj = di[:lr, :], di[lr:lr + hc, :]
        else:
            dn = dequant_tensor(tens[f"{hc_src}_down.weight"])
            inj = dequant_tensor(tens[f"{hc_src}_inject.weight"])
        up = dequant_tensor(tens[f"{hc_src}_up.weight"])
        entries.append((f"{hc_dst}.input_mix_weight_down.weight", "bf16", dn.shape[0], dn.shape[1], f32_to_bf16(dn)))
        entries.append((f"{hc_dst}.input_mix_weight_up.weight", "bf16", up.shape[0], up.shape[1], f32_to_bf16(up)))
        entries.append((f"{hc_dst}.block_inject_weight.weight", "bf16", inj.shape[0], inj.shape[1], f32_to_bf16(inj)))

    hd = dequant_tensor(tens["nextn.hc_head_down.weight"])
    hu = dequant_tensor(tens["nextn.hc_head_up.weight"])
    entries.append(("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hd.shape[0], hd.shape[1], f32_to_bf16(hd)))
    entries.append(("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1], f32_to_bf16(hu)))

    mg = dequant_tensor(tens["ffn_gate_inp.weight"])
    entries.append(("mlp.gate.weight", "bf16", mg.shape[0], mg.shape[1], f32_to_bf16(mg)))
    sg = dequant_tensor(tens["ffn_gate_inp_shexp.weight"]).reshape(-1, 1)
    entries.append(("mlp.shared_expert_gate.weight", "bf16", sg.shape[0], sg.shape[1], f32_to_bf16(sg)))

    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for short, kind, rows, cols, raw in entries:
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{exp_info}, dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", choices=["native", "q2_0"], default="native",
                    help="expert storage for qwen4exp MTP blocks (default: native)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    arch_f = r.fields.get("general.architecture")
    arch = arch_f.contents() if arch_f else ""
    if arch in ("qwen4exp", "qwen4exp-mtp") or "nextn.eh_proj.weight" in tens:
        return write_qwen4exp(r, out, a.experts)
    gu = np.asarray(tens["mtp.layers.0.mlp.experts.gate_up_proj"].data)
    dn = np.asarray(tens["mtp.layers.0.mlp.experts.down_proj"].data)
    assert gu.shape == (NE, 2 * FF, 720) and dn.shape == (NE, H, 180), (gu.shape, dn.shape)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(blob_of(gu[e], dn[e]))
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, t in tens.items():
            if "experts." in name:
                continue
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            data = np.asarray(t.data)
            if int(t.tensor_type) == 0:        # F32 norm weights: raw GemmaRMSNorm w -> 1 + w
                arr = (data.astype(np.float32) + 1.0)
                raw, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            else:                              # BF16
                u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
                u16 = u16.reshape(data.shape[0], -1)
                rows, cols = u16.shape
                if short in Q8:
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {NE * BLOB} B, dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
