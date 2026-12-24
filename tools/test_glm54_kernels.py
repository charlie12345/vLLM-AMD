#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests & microbenchmarks for GLM-5.4 gfx1151 kernels:
  1. NK3 affine MoE (w3.hip T=1, W3_DEDUP T=2,4,8,12, and moe_wmma bfmt=4 T=32,128)
  2. MXFP4 gated SiLU MoE (mxfp4.hip T=1,8 + moe_wmma bfmt=5 T=64)
  3. Dual-bank sparse MLA (strix::sparse_mla_bf16 + triton_merge_attn_states)
"""

from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F

import vllm_strix.ops  # noqa: F401
from tools.glm54_fetch_quant import (
    dequant_mxfp4_ref,
    dequant_nk3_affine_ref,
    quant_mxfp4_mse,
    quant_nk3_affine_opt,
)


def ref_moe_bf16(x: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    T, H = x.shape
    I = w2.shape[2]
    top_k = ids.shape[1]
    out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
    for t in range(T):
        for k in range(top_k):
            e = int(ids[t, k].item())
            gu = (x[t].float() @ w13[e].float().t()).to(torch.bfloat16).float()
            g, u = gu[:I], gu[I:]
            inter = (F.silu(g) * u).to(torch.bfloat16).float()
            out[t] += (inter @ w2[e].float().t()) * float(tw[t, k].item())
    return out.to(torch.bfloat16)


def test_nk3_affine() -> None:
    print("=== Test 1: NK3 Affine g128 MoE (T=1, W3_DEDUP T=2,4,8,12, WMMA T=32,64) ===")
    dev = torch.device("cuda")
    E, H, I, G, top_k = 16, 6144, 1024, 128, 8
    torch.manual_seed(42)

    w13_f = torch.randn((E, 2 * I, H), dtype=torch.float32, device=dev) * 0.02
    w2_f = torch.randn((E, H, I), dtype=torch.float32, device=dev) * 0.02

    lo13 = torch.empty((E, 2 * I, H // 4), dtype=torch.uint8, device=dev)
    hi13 = torch.empty((E, 2 * I, H // 8), dtype=torch.uint8, device=dev)
    s13 = torch.empty((E, 2 * I, H // G), dtype=torch.bfloat16, device=dev)
    b13 = torch.empty((E, 2 * I, H // G), dtype=torch.bfloat16, device=dev)
    lo2 = torch.empty((E, H, I // 4), dtype=torch.uint8, device=dev)
    hi2 = torch.empty((E, H, I // 8), dtype=torch.uint8, device=dev)
    s2 = torch.empty((E, H, I // G), dtype=torch.bfloat16, device=dev)
    b2 = torch.empty((E, H, I // G), dtype=torch.bfloat16, device=dev)

    w13_dq = torch.empty_like(w13_f)
    w2_dq = torch.empty_like(w2_f)
    for e in range(E):
        lo13[e], hi13[e], s13[e], b13[e] = quant_nk3_affine_opt(w13_f[e], G)
        lo2[e], hi2[e], s2[e], b2[e] = quant_nk3_affine_opt(w2_f[e], G)
        w13_dq[e] = dequant_nk3_affine_ref(lo13[e], hi13[e], s13[e], b13[e], G)
        w2_dq[e] = dequant_nk3_affine_ref(lo2[e], hi2[e], s2[e], b2[e], G)

    for T in (1, 2, 4, 8, 12, 32, 64):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.5
        # Deliberately include repeated experts across tokens to stress W3_DEDUP
        ids = torch.randint(0, E, (T, top_k), dtype=torch.int32, device=dev)
        tw = F.softmax(torch.randn((T, top_k), device=dev), dim=-1).float() * 2.5

        out = torch.ops.strix.moe_w3(x, tw, ids, lo13, hi13, s13, None, lo2, hi2, s2, None, None, G, b13, b2)
        ref = ref_moe_bf16(x, ids, tw, w13_dq, w2_dq)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        max_err = (out.float() - ref.float()).abs().max().item()
        rel_err = (out.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)

        # Also compare W3_DEDUP vs non-dedup at T=8
        extra = ""
        if T == 8:
            os.environ["VLLM_STRIX_W3_DEDUP"] = "0"
            vllm_strix.ops.W3_DEDUP = False
            out_nod = torch.ops.strix.moe_w3(x, tw, ids, lo13, hi13, s13, None, lo2, hi2, s2, None, None, G, b13, b2)
            os.environ["VLLM_STRIX_W3_DEDUP"] = "1"
            vllm_strix.ops.W3_DEDUP = True
            diff_nd = (out.float() - out_nod.float()).abs().max().item()
            extra = f" | dedup_vs_nodedup_max={diff_nd:.6f}"

        print(f"  T={T:2d}: cos={cos:.6f} rel_err={rel_err:.5f} max_err={max_err:.5f}{extra}")
        assert cos > 0.9995, f"NK3 MoE accuracy failed at T={T}: cos={cos}"

    # Microbenchmark T=8 dedup vs non-dedup (simulating DFlash2 K=7 on 256 experts -> ~45 unique out of 64)
    x8 = torch.randn((8, H), dtype=torch.bfloat16, device=dev)
    ids8 = torch.randint(0, 12, (8, top_k), dtype=torch.int32, device=dev)  # ~12 unique out of 64
    tw8 = torch.full((8, top_k), 0.3, dtype=torch.float32, device=dev)
    for mode in (True, False):
        vllm_strix.ops.W3_DEDUP = mode
        for _ in range(5):
            torch.ops.strix.moe_w3(x8, tw8, ids8, lo13, hi13, s13, None, lo2, hi2, s2, None, None, G, b13, b2)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            torch.ops.strix.moe_w3(x8, tw8, ids8, lo13, hi13, s13, None, lo2, hi2, s2, None, None, G, b13, b2)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 50
        print(f"  Bench T=8 (dedup={mode}): {ms:.3f} ms/layer")
    vllm_strix.ops.W3_DEDUP = True


def test_mxfp4_moe() -> None:
    print("\n=== Test 2: MXFP4 Gated SiLU MoE (T=1, 8, 64) ===")
    dev = torch.device("cuda")
    E, H, I, top_k = 16, 6144, 1024, 8
    torch.manual_seed(43)

    w13_f = torch.randn((E, 2 * I, H), dtype=torch.float32, device=dev) * 0.02
    w2_f = torch.randn((E, H, I), dtype=torch.float32, device=dev) * 0.02

    w13 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    s13 = torch.empty((E, 2 * I, H // 32), dtype=torch.uint8, device=dev)
    w2 = torch.empty((E, H, I // 2), dtype=torch.uint8, device=dev)
    s2 = torch.empty((E, H, I // 32), dtype=torch.uint8, device=dev)
    w13_dq = torch.empty_like(w13_f)
    w2_dq = torch.empty_like(w2_f)
    for e in range(E):
        w13[e], s13[e] = quant_mxfp4_mse(w13_f[e])
        w2[e], s2[e] = quant_mxfp4_mse(w2_f[e])
        w13_dq[e] = dequant_mxfp4_ref(w13[e], s13[e])
        w2_dq[e] = dequant_mxfp4_ref(w2[e], s2[e])

    for T in (1, 8, 64):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.5
        ids = torch.randint(0, E, (T, top_k), dtype=torch.int32, device=dev)
        tw = F.softmax(torch.randn((T, top_k), device=dev), dim=-1).float() * 2.5
        out = torch.ops.strix.moe_mxfp4(x, tw, ids, w13, s13, w2, s2, None, 0.0, 0.0, 0.0, False)
        ref = ref_moe_bf16(x, ids, tw, w13_dq, w2_dq)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        rel_err = (out.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
        print(f"  T={T:2d}: cos={cos:.6f} rel_err={rel_err:.5f}")
        assert cos > 0.999, f"MXFP4 MoE accuracy failed at T={T}: cos={cos}"


def test_dual_bank_sparse_mla() -> None:
    print("\n=== Test 3: Dual-Bank Sparse MLA (strix::sparse_mla_bf16 + merge_attn_states) ===")
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    dev = torch.device("cuda")
    torch.manual_seed(44)
    T, H, D, KV_N = 8, 32, 576, 512
    scale = (192 + 64) ** -0.5

    q = torch.randn((T, H, D), dtype=torch.bfloat16, device=dev) * 0.3
    kv_pre = torch.randn((KV_N, D), dtype=torch.bfloat16, device=dev) * 0.3
    kv_win = torch.randn((KV_N, D), dtype=torch.bfloat16, device=dev) * 0.3

    # Build variable-length CSR for prefix (including one empty row t=0!) and window
    pre_lens = [0, 32, 128, 256, 64, 17, 200, 100]
    win_lens = [1, 16, 64, 128, 128, 32, 128, 128]
    pre_indptr = torch.tensor([0] + list(torch.tensor(pre_lens).cumsum(0).tolist()), dtype=torch.int32, device=dev)
    win_indptr = torch.tensor([0] + list(torch.tensor(win_lens).cumsum(0).tolist()), dtype=torch.int32, device=dev)
    pre_idx = torch.randint(0, KV_N, (int(pre_indptr[-1]),), dtype=torch.int32, device=dev)
    win_idx = torch.randint(0, KV_N, (int(win_indptr[-1]),), dtype=torch.int32, device=dev)

    o_pre, l_pre = torch.ops.strix.sparse_mla_bf16(q, kv_pre, pre_idx, pre_indptr, scale, None, 0)
    o_win, l_win = torch.ops.strix.sparse_mla_bf16(q, kv_win, win_idx, win_indptr, scale, None, 0)

    merged = torch.empty_like(o_pre)
    merge_attn_states(
        merged,
        o_pre,
        l_pre.transpose(0, 1).contiguous(),
        o_win,
        l_win.transpose(0, 1).contiguous(),
    )

    # Exact FP32 reference over concatenated (prefix + window) keys
    ref = torch.zeros_like(merged, dtype=torch.float32)
    for t in range(T):
        k_p = kv_pre[pre_idx[pre_indptr[t] : pre_indptr[t + 1]]].float()
        k_w = kv_win[win_idx[win_indptr[t] : win_indptr[t + 1]]].float()
        k_all = torch.cat([k_p, k_w], dim=0)  # [K_tot, 576]
        scores = (q[t].float() @ k_all.t()) * scale  # [H, K_tot]
        probs = F.softmax(scores, dim=-1)
        ref[t] = probs @ k_all[:, :512]

    cos = F.cosine_similarity(merged.float().flatten(), ref.flatten(), dim=0).item()
    max_err = (merged.float() - ref).abs().max().item()
    print(f"  Dual-bank merge (incl. empty prefix row): cos={cos:.6f} max_err={max_err:.5f}")
    assert cos > 0.9999 and max_err < 0.02, f"Dual-bank sparse MLA failed: cos={cos} max={max_err}"


def test_mxfp8_linear() -> None:
    print("\n=== Test 4: Native E8M0 MXFP8 Linear (smode=3: gemv, WMMA M=1..32, dequant prefill) ===")
    dev = torch.device("cuda")
    torch.manual_seed(45)
    for (N, K) in ((6144, 8192), (2048, 6144), (6144, 1024)):
        w_f = torch.randn((N, K), dtype=torch.float32, device=dev) * 0.05
        # Quantize exact MXFP8 1x32: E4M3FN + E8M0
        w_blk = w_f.view(N, K // 32, 32)
        amax = w_blk.abs().amax(dim=-1).clamp_min(1e-12)
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
        s_u8 = (exp + 127).to(torch.uint8)
        s_f32 = torch.bitwise_left_shift(s_u8.to(torch.int32), 23).view(torch.float32)
        w_fp8 = (w_blk / s_f32.unsqueeze(-1)).to(torch.float8_e4m3fn).view(N, K).contiguous()
        w_dq = (w_fp8.float().view(N, K // 32, 32) * s_f32.unsqueeze(-1)).view(N, K)

        for M in (1, 2, 4, 8, 16, 32, 64):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
            out = torch.ops.strix.w8_linear(x, w_fp8, 0, s_u8, 3, 1, 32, None)
            ref = (x.float() @ w_dq.t()).to(torch.bfloat16)
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            rel = (out.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
            assert cos > 0.9998, f"MXFP8 smode=3 failed ({N}x{K}, M={M}): cos={cos} rel={rel}"
        print(f"  Shape ({N}x{K}) M=1..64: ALL PASS (cos > 0.9998)")

        # Benchmark M=4, 8: WMMA (smode=3) vs GEMV (smode=3) vs old FP32 GEMV (smode=2)
        for M in (4, 8):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
            results = []
            for label, fn in (
                ("old_f32_gemv", lambda: torch.ops.strix.w8_linear(x, w_fp8, 0, s_f32, 2, 1, 32, None)),
                ("new_u8_gemv", lambda: (os.environ.__setitem__("VLLM_STRIX_MXFP8_WMMA_MIN_M", "99"), torch.ops.strix.w8_linear(x, w_fp8, 0, s_u8, 3, 1, 32, None))[1]),
                ("new_u8_wmma", lambda: (os.environ.__setitem__("VLLM_STRIX_MXFP8_WMMA_MIN_M", "1"), torch.ops.strix.w8_linear(x, w_fp8, 0, s_u8, 3, 1, 32, None))[1]),
            ):
                for _ in range(5): fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(100): fn()
                torch.cuda.synchronize()
                us = (time.perf_counter() - t0) * 1e6 / 100
                results.append(f"{label}={us:.1f}us")
            os.environ["VLLM_STRIX_MXFP8_WMMA_MIN_M"] = "4"
            print(f"  Bench ({N}x{K}, M={M}): " + "  ".join(results))


def bench_glm54_realistic_nk3() -> None:
    print("\n=== Test 5: Realistic GLM-5.4 NK3 Benchmarks (E=256, H=6144, I=1024, top_k=8) ===")
    dev = torch.device("cuda")
    E, H, I, G, top_k = 256, 6144, 1024, 128, 8
    lo13 = torch.randint(0, 256, (E, 2 * I, H // 4), dtype=torch.uint8, device=dev)
    hi13 = torch.randint(0, 256, (E, 2 * I, H // 8), dtype=torch.uint8, device=dev)
    s13 = torch.full((E, 2 * I, H // G), 0.01, dtype=torch.bfloat16, device=dev)
    b13 = torch.full((E, 2 * I, H // G), -0.03, dtype=torch.bfloat16, device=dev)
    lo2 = torch.randint(0, 256, (E, H, I // 4), dtype=torch.uint8, device=dev)
    hi2 = torch.randint(0, 256, (E, H, I // 8), dtype=torch.uint8, device=dev)
    s2 = torch.full((E, H, I // G), 0.01, dtype=torch.bfloat16, device=dev)
    b2 = torch.full((E, H, I // G), -0.03, dtype=torch.bfloat16, device=dev)

    # Decode T=8 (~56 unique experts out of 256)
    x8 = torch.randn((8, H), dtype=torch.bfloat16, device=dev)
    ids8 = torch.randint(0, E, (8, top_k), dtype=torch.int32, device=dev)
    tw8 = torch.full((8, top_k), 0.3, dtype=torch.float32, device=dev)
    uniq = int(ids8.unique().numel())
    for gu_lpr, dn_lpr in ((16, 8), (16, 16), (32, 16)):
        os.environ["VLLM_STRIX_W3_GU_LPR"] = str(gu_lpr)
        os.environ["VLLM_STRIX_W3_DN_LPR"] = str(dn_lpr)
        for _ in range(5):
            torch.ops.strix.moe_w3(x8, tw8, ids8, lo13, hi13, s13, None, lo2, hi2, s2, None, None, G, b13, b2)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            torch.ops.strix.moe_w3(x8, tw8, ids8, lo13, hi13, s13, None, lo2, hi2, s2, None, None, G, b13, b2)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 40
        print(f"  Decode T=8 (uniq={uniq}/64, gu_lpr={gu_lpr}, dn_lpr={dn_lpr}): {ms:.3f} ms/layer (75L = {ms*75:.1f} ms)")
    os.environ.pop("VLLM_STRIX_W3_GU_LPR", None)
    os.environ.pop("VLLM_STRIX_W3_DN_LPR", None)

    # Prefill T=2048 (direct LUT moe_wmma bfmt=4)
    x2k = torch.randn((2048, H), dtype=torch.bfloat16, device=dev)
    ids2k = torch.randint(0, E, (2048, top_k), dtype=torch.int32, device=dev)
    tw2k = torch.full((2048, top_k), 0.3, dtype=torch.float32, device=dev)
    for _ in range(2):
        torch.ops.strix.moe_w3(x2k, tw2k, ids2k, lo13, hi13, s13, None, lo2, hi2, s2, None, None, G, b13, b2)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        torch.ops.strix.moe_w3(x2k, tw2k, ids2k, lo13, hi13, s13, None, lo2, hi2, s2, None, None, G, b13, b2)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / 5
    print(f"  Prefill T=2048 (NK3 direct-LUT WMMA): {ms:.2f} ms/layer (75L = {ms*75/1000:.2f}s)")


def test_router_gemv_wpr() -> None:
    print("\n=== Test 6: Router BF16 Wave-Per-Row GEMV (N=256, K=6144, +128B pad vs unpadded vs F.linear) ===")
    dev = torch.device("cuda")
    torch.manual_seed(46)
    N, K = 256, 6144
    w = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.05
    w_pad_buf = torch.empty((N, K + 64), dtype=torch.bfloat16, device=dev)
    w_pad_buf[:, :K].copy_(w)
    w_pad = w_pad_buf[:, :K]

    for M in (1, 2, 4, 5, 8):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
        ref = x.float() @ w.float().t()
        for out_bf16 in (False, True):
            y = torch.ops.strix.gemv_skinny(x, w_pad, out_bf16)
            r = ref.to(torch.bfloat16) if out_bf16 else ref
            cos = F.cosine_similarity(y.float().flatten(), r.float().flatten(), dim=0).item()
            max_err = (y.float() - r.float()).abs().max().item()
            assert cos > 0.99999 and max_err < (0.05 if out_bf16 else 1e-3), (M, out_bf16, cos, max_err)
    print("  Accuracy M=1..8 (fp32 & bf16 out, +128B padded): ALL PASS (cos > 0.99999)")

    for M in (1, 4, 8):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
        res = []
        for label, fn in (
            ("wpr_unpad", lambda: torch.ops.strix.gemv_skinny(x, w, False)),
            ("wpr_pad128", lambda: torch.ops.strix.gemv_skinny(x, w_pad, False)),
            ("F.linear_bf16", lambda: F.linear(x, w_pad).float()),
        ):
            for _ in range(10): fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(200): fn()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) * 1e6 / 200
            res.append(f"{label}={us:.1f}us")
        print(f"  Bench (256x6144, M={M}): " + "  ".join(res))


def test_sigmoid_bias_topk() -> None:
    print("\n=== Test 7: Fused 1-Wave Sigmoid+Bias TopK (E=256, top_k=8, T=1,4,8,2048) ===")
    dev = torch.device("cuda")
    torch.manual_seed(47)
    E, top_k, scale = 256, 8, 2.5
    bias = torch.randn((E,), dtype=torch.float32, device=dev) * 0.1

    for T in (1, 4, 8, 64, 2048):
        logits = torch.randn((T, E), dtype=torch.float32, device=dev)
        is_pad = torch.zeros((T,), dtype=torch.bool, device=dev)
        if T >= 4:
            is_pad[-2:] = True

        w_out, i_out = torch.ops.strix.sigmoid_bias_topk(logits, bias, is_pad, top_k, True, scale)

        # Reference matching grouped_topk_router.py (n_group=1, topk_group=1)
        scores = logits.sigmoid()
        choice = scores + bias.unsqueeze(0)
        ref_ids = torch.topk(choice, k=top_k, dim=-1, sorted=True)[1].to(torch.int32)
        ref_w = scores.gather(1, ref_ids.long())
        ref_w = (ref_w / ref_w.sum(dim=-1, keepdim=True)) * scale
        ref_w = ref_w.masked_fill(is_pad.unsqueeze(1), 0.0)
        ref_ids = ref_ids.masked_fill(is_pad.unsqueeze(1), -1)

        id_match = bool((i_out == ref_ids).all().item())
        max_w_err = (w_out - ref_w).abs().max().item()
        assert id_match and max_w_err < 1e-5, f"sigmoid_bias_topk mismatch T={T}: id_match={id_match} err={max_w_err}"

    print("  Accuracy T=1..2048 (with is_padding mask): ALL PASS (100% exact ids, max_w_err < 1e-5)")

    for T in (8, 2048):
        logits = torch.randn((T, E), dtype=torch.float32, device=dev)
        def ref_fn():
            scores = logits.sigmoid()
            choice = scores + bias.unsqueeze(0)
            ids = torch.topk(choice, k=top_k, dim=-1, sorted=False)[1]
            w = scores.gather(1, ids)
            w = (w / w.sum(dim=-1, keepdim=True)) * scale
            return w.float(), ids.int()
        for _ in range(10):
            torch.ops.strix.sigmoid_bias_topk(logits, bias, None, top_k, True, scale)
            ref_fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            torch.ops.strix.sigmoid_bias_topk(logits, bias, None, top_k, True, scale)
        torch.cuda.synchronize()
        us_hip = (time.perf_counter() - t0) * 1e6 / 200
        t0 = time.perf_counter()
        for _ in range(200):
            ref_fn()
        torch.cuda.synchronize()
        us_ref = (time.perf_counter() - t0) * 1e6 / 200
        print(f"  Bench T={T:4d}: hip_fused={us_hip:.1f}us vs pytorch={us_ref:.1f}us ({us_ref/us_hip:.1f}x faster)")


def test_usb4_ar_add_rmsnorm() -> None:
    print("\n=== Test 8: USB4 Multi-Block allreduce_add_rmsnorm (T=1,2,4,8,16, H=6144 BF16) ===")
    import socket
    import threading
    from vllm_strix import _C

    dev = torch.device("cuda")
    torch.manual_seed(48)
    s0, s1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ch0 = _C.Channel.from_fds([s0.fileno()], 0, 4 << 20)
    ch1 = _C.Channel.from_fds([s1.fileno()], 1, 4 << 20)
    s0.detach()
    s1.detach()
    errs: list[Exception] = []

    def pair_worker(ch):
        try:
            ch.pair(0xCAFE54, 10000)
        except Exception as e:
            errs.append(e)

    t0 = threading.Thread(target=pair_worker, args=(ch0,))
    t1 = threading.Thread(target=pair_worker, args=(ch1,))
    t0.start(); t1.start(); t0.join(); t1.join()
    assert not errs, errs

    H, eps = 6144, 1e-5
    w = (torch.randn((H,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0).contiguous()
    stream0 = torch.cuda.Stream()
    stream1 = torch.cuda.Stream()
    try:
        for rows in (1, 2, 4, 8, 16):
            a0 = torch.randn((rows, H), dtype=torch.bfloat16, device=dev) * 0.5
            a1 = torch.randn((rows, H), dtype=torch.bfloat16, device=dev) * 0.5
            res = torch.randn((rows, H), dtype=torch.bfloat16, device=dev) * 0.5
            o0 = torch.empty_like(a0); r0 = torch.empty_like(res)
            o1 = torch.empty_like(a1); r1 = torch.empty_like(res)
            torch.cuda.synchronize()
            ok0 = ch0.allreduce_add_rmsnorm(
                o0.data_ptr(), r0.data_ptr(), a0.data_ptr(), res.data_ptr(), w.data_ptr(),
                rows, H, eps, 0, stream0.cuda_stream
            )
            ok1 = ch1.allreduce_add_rmsnorm(
                o1.data_ptr(), r1.data_ptr(), a1.data_ptr(), res.data_ptr(), w.data_ptr(),
                rows, H, eps, 0, stream1.cuda_stream
            )
            assert ok0 and ok1, f"allreduce_add_rmsnorm rejected rows={rows}"
            stream0.synchronize(); stream1.synchronize()

            # Exact reference matching kernel rounding order
            s_ref = (a0.float() + a1.float()).to(torch.bfloat16).float()
            x_ref = s_ref + res.float()
            r_ref = x_ref.to(torch.bfloat16)
            inv = torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + eps)
            y_ref = ((x_ref * inv).to(torch.bfloat16).float() * w.float()).to(torch.bfloat16)

            same_ranks = bool((o0 == o1).all() and (r0 == r1).all())
            max_r = (r0.float() - r_ref.float()).abs().max().item()
            max_o = (o0.float() - y_ref.float()).abs().max().item()
            cos_o = F.cosine_similarity(o0.float().flatten(), y_ref.float().flatten(), dim=0).item()
            print(f"  rows={rows:2d} ({rows*H*2//1024:3d} KiB): rank_identical={same_ranks} cos={cos_o:.6f} max_r={max_r:.5f} max_o={max_o:.5f}")
            assert same_ranks and cos_o > 0.99999 and max_r == 0.0 and max_o < 0.02
    finally:
        ch0.close(); ch1.close()


def test_sparse_mla_opt() -> None:
    print("\n=== Test 9: Sparse MLA Collaborative-Reduce + Wave-0 Softmax Accuracy & Bench ===")
    dev = torch.device("cuda")
    torch.manual_seed(49)
    H, D = 32, 576
    scale = (192 + 64) ** -0.5

    # 1. Accuracy check across odd T=33 (empty row + causal + scattered + non-multiple-of-16 H=20)
    for H_test in (20, 32):
        T_acc, KV_N = 33, 512
        q = torch.randn((T_acc, H_test, D), dtype=torch.bfloat16, device=dev) * 0.3
        kv = torch.randn((KV_N, D), dtype=torch.bfloat16, device=dev) * 0.3
        idx_list = []
        indptr_list = [0]
        for t in range(T_acc):
            if t == 0:
                row = []
            elif t < 16:
                row = list(range(0, 64 + (t // 2) * 16 + (t % 2)))
            else:
                row = torch.randint(0, KV_N, (37 + (t * 13) % 90,)).tolist()
            idx_list.extend(row)
            indptr_list.append(len(idx_list))
        indices = torch.tensor(idx_list, dtype=torch.int32, device=dev)
        indptr = torch.tensor(indptr_list, dtype=torch.int32, device=dev)

        ref_o = torch.zeros((T_acc, H_test, 512), dtype=torch.float32, device=dev)
        for t in range(T_acc):
            s, e = indptr_list[t], indptr_list[t + 1]
            if s == e:
                continue
            k_t = kv[indices[s:e]].float()
            scores = (q[t].float() @ k_t.t()) * scale
            ref_o[t] = F.softmax(scores, dim=-1) @ k_t[:, :512]

        o, _ = torch.ops.strix.sparse_mla_bf16(q, kv, indices, indptr, scale, None, 0)
        cos = F.cosine_similarity(o.float().flatten(), ref_o.flatten(), dim=0).item()
        max_err = (o.float() - ref_o).abs().max().item()
        print(f"  Accuracy T={T_acc} H={H_test}: cos={cos:.6f} max_err={max_err:.5f}")
        assert cos > 0.9999 and max_err < 0.02, (H_test, cos, max_err)

    # 2. Prefill & Decode benchmarks (H=32)
    T_pf = 2048
    q_pf = torch.randn((T_pf, H, D), dtype=torch.bfloat16, device=dev) * 0.2
    kv_pf = torch.randn((T_pf, D), dtype=torch.bfloat16, device=dev) * 0.2
    lens_c = torch.arange(1, T_pf + 1, dtype=torch.int32)
    indptr_c = torch.cat([torch.zeros(1, dtype=torch.int32), lens_c.cumsum(0)]).to(dev)
    indices_c = torch.cat([torch.arange(t + 1, dtype=torch.int32) for t in range(T_pf)]).to(dev)
    for _ in range(2):
        torch.ops.strix.sparse_mla_bf16(q_pf, kv_pf, indices_c, indptr_c, scale, None, 0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        torch.ops.strix.sparse_mla_bf16(q_pf, kv_pf, indices_c, indptr_c, scale, None, 0)
    torch.cuda.synchronize()
    ms_c = (time.perf_counter() - t0) * 1000 / 5
    print(f"  Prefill 2K causal (avg K=1024): {ms_c:.2f} ms/layer (106L ~ {ms_c*106/1000:.2f}s)")

    kv_16k = torch.randn((16384, D), dtype=torch.bfloat16, device=dev) * 0.2
    indptr_s = (torch.arange(T_pf + 1, dtype=torch.int32) * 2048).to(dev)
    indices_s = torch.randint(0, 16384, (T_pf * 2048,), dtype=torch.int32, device=dev)
    for _ in range(2):
        torch.ops.strix.sparse_mla_bf16(q_pf, kv_16k, indices_s, indptr_s, scale, None, 0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        torch.ops.strix.sparse_mla_bf16(q_pf, kv_16k, indices_s, indptr_s, scale, None, 0)
    torch.cuda.synchronize()
    ms_s = (time.perf_counter() - t0) * 1000 / 3
    print(f"  Prefill 16K sparse (K=2048)  : {ms_s:.2f} ms/layer (106L ~ {ms_s*106/1000:.2f}s)")

    q_dec = torch.randn((8, H, D), dtype=torch.bfloat16, device=dev) * 0.2
    indptr_d = (torch.arange(9, dtype=torch.int32) * 2048).to(dev)
    indices_d = torch.randint(0, 16384, (8 * 2048,), dtype=torch.int32, device=dev)
    for _ in range(5):
        torch.ops.strix.sparse_mla_bf16(q_dec, kv_16k, indices_d, indptr_d, scale, None, 8)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        torch.ops.strix.sparse_mla_bf16(q_dec, kv_16k, indices_d, indptr_d, scale, None, 8)
    torch.cuda.synchronize()
    us_d = (time.perf_counter() - t0) * 1e6 / 50
    print(f"  Decode T=8 K=2048 splits=8   : {us_d:.1f} us/layer (106L = {us_d*106/1000:.2f} ms)")


if __name__ == "__main__":
    import sys
    if "--v3-only" in sys.argv:
        test_router_gemv_wpr()
        test_sigmoid_bias_topk()
        test_usb4_ar_add_rmsnorm()
        test_sparse_mla_opt()
        print("\nALL V3 KERNEL TESTS PASSED!")
    else:
        test_nk3_affine()
        test_mxfp4_moe()
        test_dual_bank_sparse_mla()
        test_mxfp8_linear()
        bench_glm54_realistic_nk3()
        test_router_gemv_wpr()
        test_sigmoid_bias_topk()
        test_usb4_ar_add_rmsnorm()
        test_sparse_mla_opt()
        print("\nALL GLM-5.4 KERNEL TESTS PASSED!")
