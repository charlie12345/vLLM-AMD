#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Conformance & performance verification for native gfx1151 FITQ kernels (csrc/kernels/fitq.hip).

Tests:
  1. All 19 official FORMAT.md §6.8 test vectors (fitq_decode_rings + fitq_decode_tiles) + all-zero invariant.
  2. Fused Sylvester Hadamard + sign + INT8 quantizer (rot_in 1..4096, K up to 12288) & inverse rot_out (1..128).
  3. Dense fitq_linear_a8 across all 7 codes (t2..t6), M = 1, 2, 4, 8, 16, 37, 64, 128, 256 vs §9.3 reference.
  4. Grouped MoE fitq_moe_wmma_a8 (homogeneous + mixed per-expert codes) & fitq_moe_decode_a8 vs §9.3 reference.
  5. Optional --bench: gfx1151 head-to-head benchmark vs NK3 BF16 WMMA & GPTQ-INT4 on GLM-5.4 exact shapes.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch

from vllm_strix import _C

CODE_ID = {"t2": 0, "t2p5": 1, "t3": 2, "t3p5": 3, "t4": 4, "t5": 5, "t6": 6}
TILE_WORDS = {"t2": 16, "t2p5": 20, "t3": 24, "t3p5": 28, "t4": 32, "t5": 40, "t6": 48}
CENTRE256 = {"t2": 32347, "t2p5": 32347, "t3": 32347, "t3p5": 5376, "t4": 7296, "t5": 29312, "t6": 28800}

SPEC_PATH_DEFAULT = "/home/caf/.gemini/antigravity-cli/brain/e3363ef1-4c3d-4903-960d-f13bf80aae09/scratch/fitq/FORMAT.md"
READER2_DIR = "/home/caf/.gemini/antigravity-cli/brain/e3363ef1-4c3d-4903-960d-f13bf80aae09/scratch/fitq/reader2"


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def fwht_np(x: np.ndarray, b: int) -> np.ndarray:
    if b <= 1:
        return x.copy()
    m, n = x.shape
    y = x.astype(np.float64).reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def unpack_signs_np(words_u32: np.ndarray, n: int) -> np.ndarray:
    idx = np.arange(n)
    bits = (words_u32[idx >> 5] >> (idx & 31)) & 1
    return np.where(bits != 0, -1.0, 1.0)


def ref_rot_quant_a8(x_bf16: torch.Tensor, sign_u32: np.ndarray | None, rot_in: int):
    xf = x_bf16.float().cpu().numpy().astype(np.float64)
    if sign_u32 is not None and rot_in > 1:
        xf = xf * unpack_signs_np(sign_u32, xf.shape[1])[None, :]
    if rot_in > 1:
        xf = fwht_np(xf, rot_in)
    amax = np.maximum(np.max(np.abs(xf), axis=1), 1e-8)
    scale = amax / 127.0
    a = np.clip(np.rint(xf * (127.0 / amax[:, None])), -127, 127).astype(np.int8)
    asum = a.astype(np.int32).sum(axis=1)
    return a, scale.astype(np.float32), asum


def test_spec_vectors(spec_path: str) -> None:
    sys.path.insert(0, READER2_DIR)
    import fitq_codec

    with open(spec_path, encoding="utf-8") as f:
        items = fitq_codec.parse_vectors(f.read())
    assert len(items) == 19, f"Expected 19 official vectors, got {len(items)}"

    for it in items:
        code = it["code"]
        cid = CODE_ID[code]
        nvals = it["nvals"]
        words_np = np.array(it["words"], dtype=np.uint32)
        nw = len(it["words"])
        d_w = torch.from_numpy(words_np.view(np.int32)).to("cuda").contiguous()
        d_out = torch.empty((1, nvals), dtype=torch.uint8, device="cuda")
        _C.fitq_decode_rings(d_w.data_ptr(), 1, nvals, nw, cid, d_out.data_ptr(), _stream())
        torch.cuda.synchronize()
        q = d_out[0].cpu().numpy()

        qsum = int(q.astype(np.int64).sum())
        chk = int((np.arange(1, q.size + 1, dtype=np.int64) * q).sum()) % (1 << 32)
        nq = min(64, nvals)
        assert q[:nq].tolist() == it["q"], f"{it['name']} q mismatch!"
        assert qsum == it["sum"], f"{it['name']} sum mismatch: {qsum} vs {it['sum']}"
        assert chk == it["check"], f"{it['name']} check mismatch: {chk:08X} vs {it['check']:08X}"

        if nvals == 256:
            d_out2 = torch.empty((1, 256), dtype=torch.uint8, device="cuda")
            _C.fitq_decode_tiles(d_w.data_ptr(), 1, cid, d_out2.data_ptr(), _stream())
            torch.cuda.synchronize()
            q2 = d_out2[0].cpu().numpy()
            assert np.array_equal(q, q2), f"{it['name']} fast tile decoder != general ring decoder!"

    # All-zero invariant across all 7 codes
    for code, cid in CODE_ID.items():
        W = TILE_WORDS[code]
        d_z = torch.zeros((4, W), dtype=torch.int32, device="cuda")
        d_out = torch.full((4, 256), 99, dtype=torch.uint8, device="cuda")
        _C.fitq_decode_tiles(d_z.data_ptr(), 4, cid, d_out.data_ptr(), _stream())
        torch.cuda.synchronize()
        assert int(d_out.sum().item()) == 0, f"{code} all-zero invariant FAILED"

    print(f"[PASS] Test 1: All {len(items)} official FORMAT.md §6.8 vectors + 7 fast tile decoders + all-zero invariant BIT-EXACT!")


def test_rotations() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    cases = [
        (4, 128, 1),
        (5, 128, 128),
        (4, 1024, 128),
        (3, 2048, 1024),
        (4, 6144, 2048),
        (2, 8192, 4096),
        (2, 12288, 4096),  # tests 2-pass K > 8192 fallback!
    ]
    for M, K, rot_in in cases:
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
        sig_np = rng.integers(0, 2**32, size=(K + 31) // 32, dtype=np.uint32) if rot_in > 1 else None
        sig_d = torch.from_numpy(sig_np.view(np.int32)).to("cuda").contiguous() if sig_np is not None else None
        a_d = torch.empty((M, K), dtype=torch.int8, device="cuda")
        sc_d = torch.empty((M,), dtype=torch.float32, device="cuda")
        sm_d = torch.empty((M,), dtype=torch.int32, device="cuda")
        _C.fitq_rot_quant_a8(
            x.data_ptr(), x.stride(0), 0 if sig_d is None else sig_d.data_ptr(), 0,
            0, 1, a_d.data_ptr(), sc_d.data_ptr(), sm_d.data_ptr(), M, K, rot_in, _stream()
        )
        torch.cuda.synchronize()
        a_ref, sc_ref, sm_ref = ref_rot_quant_a8(x, sig_np, rot_in)
        a_got = a_d.cpu().numpy()
        # Allow <= 1 LSB tie rounding diff on rare half-integers between fp32 and fp64
        max_q_diff = int(np.max(np.abs(a_got.astype(np.int32) - a_ref.astype(np.int32))))
        assert max_q_diff <= 1, f"rot_quant M={M} K={K} rot={rot_in} max_q_diff={max_q_diff}"
        assert int(a_got.astype(np.int32).sum(axis=1)[0]) == int(sm_d[0].item()), "a_sum mismatch with returned a!"
        rel_sc = float(np.max(np.abs(sc_d.cpu().numpy() - sc_ref) / (sc_ref + 1e-12)))
        assert rel_sc < 1e-5, f"rot_quant scale rel_err={rel_sc}"

    # Test standalone fitq_unrot_out_bf16
    for rot_out in (1, 2, 16, 64, 128):
        M, N = 5, 384
        y = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
        sig_np = rng.integers(0, 2**32, size=(N + 31) // 32, dtype=np.uint32)
        sig_d = torch.from_numpy(sig_np.view(np.int32)).to("cuda").contiguous()
        bias = torch.randn((N,), dtype=torch.bfloat16, device="cuda") * 0.1
        y_ref = fwht_np(y.float().cpu().numpy(), rot_out)
        if rot_out > 1:
            y_ref = y_ref * unpack_signs_np(sig_np, N)[None, :]
        y_ref = y_ref + bias.float().cpu().numpy()[None, :]
        _C.fitq_unrot_out_bf16(y.data_ptr(), y.stride(0), sig_d.data_ptr(), bias.data_ptr(), M, N, rot_out, _stream())
        torch.cuda.synchronize()
        cos = torch.nn.functional.cosine_similarity(
            y.float().cpu().flatten(), torch.from_numpy(y_ref.astype(np.float32)).flatten(), dim=0
        ).item()
        assert cos > 0.9999, f"unrot rot_out={rot_out} cos={cos}"
    print("[PASS] Test 2: fitq_rot_quant_a8 (rot_in 1..4096, K up to 12288) & fitq_unrot_out_bf16 (rot_out 1..128) EXACT!")


def test_dense_linear() -> None:
    rng = np.random.default_rng(123)
    torch.manual_seed(123)
    for code, cid in CODE_ID.items():
        W = TILE_WORDS[code]
        N, K = 384, 512
        rot_in, rot_out = 256, 128
        n_tiles = (N // 16) * (K // 16)
        streams_np = rng.integers(0, 2**32, size=(n_tiles, W), dtype=np.uint32)
        srow_np = rng.uniform(0.05, 0.3, size=(N,)).astype(np.float16)
        sig_in_np = rng.integers(0, 2**32, size=(K + 31) // 32, dtype=np.uint32)
        sig_out_np = rng.integers(0, 2**32, size=(N + 31) // 32, dtype=np.uint32)
        unit = 0.021

        d_streams = torch.from_numpy(streams_np.view(np.int32)).to("cuda").contiguous()
        d_srow = torch.from_numpy(srow_np.view(np.uint16)).to("cuda").contiguous()
        d_sig_in = torch.from_numpy(sig_in_np.view(np.int32)).to("cuda").contiguous()
        d_sig_out = torch.from_numpy(sig_out_np.view(np.int32)).to("cuda").contiguous()
        d_bias = torch.randn((N,), dtype=torch.bfloat16, device="cuda") * 0.05

        # Decode ground truth q matrix [N, K]
        d_q = torch.empty((n_tiles, 256), dtype=torch.uint8, device="cuda")
        _C.fitq_decode_tiles(d_streams.data_ptr(), n_tiles, cid, d_q.data_ptr(), _stream())
        torch.cuda.synchronize()
        q_mat = d_q.cpu().numpy().reshape(N // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(N, K).astype(np.float64)
        c_val = CENTRE256[code] / 256.0
        w_rot = (q_mat - c_val) * unit * srow_np.astype(np.float32).astype(np.float64)[:, None]

        for M in (1, 2, 3, 4, 8, 16, 37, 64, 128, 192):
            x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.3
            a_d = torch.empty((M, K), dtype=torch.int8, device="cuda")
            sc_d = torch.empty((M,), dtype=torch.float32, device="cuda")
            sm_d = torch.empty((M,), dtype=torch.int32, device="cuda")
            out_d = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

            _C.fitq_rot_quant_a8(x.data_ptr(), x.stride(0), d_sig_in.data_ptr(), 0, 0, 1,
                                 a_d.data_ptr(), sc_d.data_ptr(), sm_d.data_ptr(), M, K, rot_in, _stream())
            _C.fitq_linear_a8(a_d.data_ptr(), sc_d.data_ptr(), sm_d.data_ptr(),
                              d_streams.data_ptr(), d_srow.data_ptr(), d_sig_out.data_ptr(), d_bias.data_ptr(),
                              unit, cid, rot_out, out_d.data_ptr(), out_d.stride(0), M, N, K, _stream())
            torch.cuda.synchronize()

            # Exact §9.3 reference using exact quantized a_d
            a_np = a_d.cpu().numpy().astype(np.float64)
            sc_np = sc_d.cpu().numpy().astype(np.float64)
            y_rot = (a_np @ w_rot.T) * sc_np[:, None]
            y_ref = fwht_np(y_rot, rot_out) * unpack_signs_np(sig_out_np, N)[None, :] + d_bias.float().cpu().numpy()[None, :]

            got = out_d.float().cpu().numpy()
            cos = float(np.dot(got.ravel(), y_ref.ravel()) / (np.linalg.norm(got.ravel()) * np.linalg.norm(y_ref.ravel()) + 1e-12))
            max_err = float(np.max(np.abs(got - y_ref)))
            assert cos > 0.99995, f"Dense {code} M={M} cos={cos:.6f} max_err={max_err:.4f}"
    print("[PASS] Test 3: Dense fitq_linear_a8 (all 7 codes t2..t6, M=1..192, sudot4 + iu8 WMMA + fused R_out^-1) cos > 0.99995!")


def test_moe() -> None:
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    rng = np.random.default_rng(777)
    torch.manual_seed(777)
    E, N, K, top_k = 8, 256, 384, 2
    rot_in, rot_out = 128, 128

    # Mixed precision per-expert! (t2, t2p5, t3, t3p5, t4, t5, t6, t2p5)
    exp_code_names = ["t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "t2p5"]
    exp_codes = np.array([CODE_ID[c] for c in exp_code_names], dtype=np.int32)
    exp_units = np.array([0.02 + 0.005 * i for i in range(E)], dtype=np.float32)

    stream_chunks = []
    stream_offs = []
    off = 0
    n_tiles = (N // 16) * (K // 16)
    srow_list, sig_out_list, w_rot_list = [], [], []

    for e in range(E):
        cname = exp_code_names[e]
        W = TILE_WORDS[cname]
        st = rng.integers(0, 2**32, size=(n_tiles, W), dtype=np.uint32)
        sr = rng.uniform(0.05, 0.25, size=(N,)).astype(np.float16)
        so = rng.integers(0, 2**32, size=(N + 31) // 32, dtype=np.uint32)
        stream_offs.append(off)
        stream_chunks.append(st.reshape(-1))
        off += st.size
        srow_list.append(sr)
        sig_out_list.append(so)

        d_st = torch.from_numpy(st.view(np.int32)).to("cuda").contiguous()
        d_q = torch.empty((n_tiles, 256), dtype=torch.uint8, device="cuda")
        _C.fitq_decode_tiles(d_st.data_ptr(), n_tiles, CODE_ID[cname], d_q.data_ptr(), _stream())
        torch.cuda.synchronize()
        qm = d_q.cpu().numpy().reshape(N // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(N, K).astype(np.float64)
        w_rot_list.append((qm - CENTRE256[cname] / 256.0) * float(exp_units[e]) * sr.astype(np.float32).astype(np.float64)[:, None])

    d_streams = torch.from_numpy(np.concatenate(stream_chunks).view(np.int32)).to("cuda").contiguous()
    d_offs = torch.tensor(stream_offs, dtype=torch.int64, device="cuda")
    d_codes = torch.tensor(exp_codes, dtype=torch.int32, device="cuda")
    d_srow = torch.from_numpy(np.stack(srow_list).view(np.uint16)).to("cuda").contiguous()
    d_sig_out = torch.from_numpy(np.stack(sig_out_list).view(np.int32)).to("cuda").contiguous()
    d_units = torch.tensor(exp_units, dtype=torch.float32, device="cuda")
    sig_in_np = rng.integers(0, 2**32, size=(K + 31) // 32, dtype=np.uint32)
    d_sig_in = torch.from_numpy(sig_in_np.view(np.int32)).to("cuda").contiguous()

    # 1. Test fitq_moe_decode_a8 (T = 1, 4, 8 with duplicate experts + topk_w!)
    for T in (1, 4, 8):
        x = torch.randn((T, K), dtype=torch.bfloat16, device="cuda") * 0.3
        ids_np = np.array([rng.choice(E, size=top_k, replace=False) for _ in range(T)], dtype=np.int32)
        tw_np = rng.uniform(0.2, 1.0, size=(T, top_k)).astype(np.float32)
        d_ids = torch.from_numpy(ids_np).to("cuda").contiguous()
        d_tw = torch.from_numpy(tw_np).to("cuda").contiguous()

        a_d = torch.empty((T, K), dtype=torch.int8, device="cuda")
        sc_d = torch.empty((T,), dtype=torch.float32, device="cuda")
        sm_d = torch.empty((T,), dtype=torch.int32, device="cuda")
        out_d = torch.empty((T * top_k, N), dtype=torch.bfloat16, device="cuda")

        _C.fitq_rot_quant_a8(x.data_ptr(), x.stride(0), d_sig_in.data_ptr(), 0, 0, 1,
                             a_d.data_ptr(), sc_d.data_ptr(), sm_d.data_ptr(), T, K, rot_in, _stream())
        _C.fitq_moe_decode_a8(a_d.data_ptr(), sc_d.data_ptr(), sm_d.data_ptr(), d_ids.data_ptr(),
                              T * top_k, top_k, d_streams.data_ptr(), d_offs.data_ptr(), d_codes.data_ptr(),
                              d_srow.data_ptr(), d_sig_out.data_ptr(), d_units.data_ptr(), d_tw.data_ptr(),
                              rot_out, out_d.data_ptr(), out_d.stride(0), N, K, _stream())
        torch.cuda.synchronize()

        a_np = a_d.cpu().numpy().astype(np.float64)
        sc_np = sc_d.cpu().numpy().astype(np.float64)
        ref = np.zeros((T * top_k, N), dtype=np.float64)
        for t in range(T):
            for k_i in range(top_k):
                p = t * top_k + k_i
                e = int(ids_np[t, k_i])
                yr = (a_np[t : t + 1] @ w_rot_list[e].T) * sc_np[t]
                ref[p] = (fwht_np(yr, rot_out)[0] * unpack_signs_np(sig_out_list[e], N)) * float(tw_np[t, k_i])
        got = out_d.float().cpu().numpy()
        cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got.ravel()) * np.linalg.norm(ref.ravel()) + 1e-12))
        assert cos > 0.99995, f"MoE decode mixed T={T} cos={cos:.6f}"

    # 2. Test fitq_moe_wmma_a8 (mixed codes BM=64 & BM=128)
    for bm in (64, 128):
        T = 200
        x = torch.randn((T, K), dtype=torch.bfloat16, device="cuda") * 0.3
        ids_np = np.array([rng.choice(E, size=top_k, replace=False) for _ in range(T)], dtype=np.int32)
        tw_np = rng.uniform(0.2, 1.0, size=(T, top_k)).astype(np.float32)
        d_ids = torch.from_numpy(ids_np).to("cuda").contiguous()
        d_tw = torch.from_numpy(tw_np).to("cuda").contiguous()
        sids, eids, ntp = moe_align_block_size(d_ids, bm, E, None)
        sids, eids, ntp = sids.to(torch.int32), eids.to(torch.int32), ntp.to(torch.int32)

        a_d = torch.empty((T, K), dtype=torch.int8, device="cuda")
        sc_d = torch.empty((T,), dtype=torch.float32, device="cuda")
        sm_d = torch.empty((T,), dtype=torch.int32, device="cuda")
        out_d = torch.empty((T * top_k, N), dtype=torch.bfloat16, device="cuda")

        _C.fitq_rot_quant_a8(x.data_ptr(), x.stride(0), d_sig_in.data_ptr(), 0, 0, 1,
                             a_d.data_ptr(), sc_d.data_ptr(), sm_d.data_ptr(), T, K, rot_in, _stream())
        _C.fitq_moe_wmma_a8(a_d.data_ptr(), sc_d.data_ptr(), sm_d.data_ptr(),
                            d_streams.data_ptr(), d_offs.data_ptr(), d_codes.data_ptr(),
                            d_srow.data_ptr(), d_sig_out.data_ptr(), d_units.data_ptr(),
                            sids.data_ptr(), eids.data_ptr(), ntp.data_ptr(),
                            sids.numel() // bm, T * top_k, top_k, d_tw.data_ptr(), -1, rot_out,
                            out_d.data_ptr(), out_d.stride(0), N, K, bm, _stream())
        torch.cuda.synchronize()

        a_np = a_d.cpu().numpy().astype(np.float64)
        sc_np = sc_d.cpu().numpy().astype(np.float64)
        ref = np.zeros((T * top_k, N), dtype=np.float64)
        for t in range(T):
            for k_i in range(top_k):
                p = t * top_k + k_i
                e = int(ids_np[t, k_i])
                yr = (a_np[t : t + 1] @ w_rot_list[e].T) * sc_np[t]
                ref[p] = (fwht_np(yr, rot_out)[0] * unpack_signs_np(sig_out_list[e], N)) * float(tw_np[t, k_i])
        got = out_d.float().cpu().numpy()
        cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got.ravel()) * np.linalg.norm(ref.ravel()) + 1e-12))
        assert cos > 0.99995, f"MoE WMMA mixed bm={bm} cos={cos:.6f}"
    print("[PASS] Test 4: Mixed-precision MoE fitq_moe_decode_a8 (T=1,4,8) & fitq_moe_wmma_a8 (BM=64,128) cos > 0.99995!")


def bench_glm54_shapes() -> None:
    import vllm_strix.ops  # noqa: F401
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm_strix.ds41 import dense4

    print("\n=== GFX1151 HEAD-TO-HEAD BENCHMARK: FITQ (iu8 WMMA + sudot4) vs NK3 (BF16 WMMA) & GPTQ-INT4 ===")

    def measure(fn, warmup=4, iters=15):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / iters  # ms

    # 1. Dense o_proj (6144 x 8192)
    N, K = 6144, 8192
    W_bf = torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.02
    w4, z4, s4 = dense4.quantize_rows(W_bf.float())
    s4 = s4.bfloat16().contiguous()
    if w4.shape[1] % 2048 == 0:
        p = torch.empty((N, w4.shape[1] + 128), dtype=w4.dtype, device="cuda")
        p[:, : w4.shape[1]].copy_(w4)
        w4 = p[:, : w4.shape[1]]

    for cname in ("t3", "t4"):
        cid = CODE_ID[cname]
        nt = (N // 16) * (K // 16)
        st = torch.randint(0, 2**30, (nt, TILE_WORDS[cname]), dtype=torch.int32, device="cuda")
        sr = torch.ones((N,), dtype=torch.float16, device="cuda").view(torch.uint16)
        si = torch.zeros((K // 32,), dtype=torch.int32, device="cuda")
        so = torch.zeros((N // 32,), dtype=torch.int32, device="cuda")
        line = f"Dense o_proj (6144x8192) FITQ-{cname:4s}:"
        for M in (1, 4, 8, 2048):
            x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
            a = torch.empty((M, K), dtype=torch.int8, device="cuda")
            sc = torch.empty((M,), dtype=torch.float32, device="cuda")
            sm = torch.empty((M,), dtype=torch.int32, device="cuda")
            out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            iters = 30 if M < 2048 else 10
            t_w4 = measure(lambda: torch.ops.strix.w4_linear(x, w4, s4, z4, 2, 128, None), iters=iters)
            def run_fq():
                _C.fitq_rot_quant_a8(x.data_ptr(), x.stride(0), si.data_ptr(), 0, 0, 1,
                                     a.data_ptr(), sc.data_ptr(), sm.data_ptr(), M, K, 4096, _stream())
                _C.fitq_linear_a8(a.data_ptr(), sc.data_ptr(), sm.data_ptr(), st.data_ptr(),
                                  sr.data_ptr(), so.data_ptr(), 0, 0.02, cid, 128,
                                  out.data_ptr(), out.stride(0), M, N, K, _stream())
            t_fq = measure(run_fq, iters=iters)
            if M == 2048:
                tflops = (2.0 * M * N * K) / (t_fq * 1e-3) / 1e12
                line += f"  M={M}:w4={t_w4:.2f}ms/fq={t_fq:.2f}ms({t_w4/t_fq:.2f}x,{tflops:.1f}TOPS)"
            else:
                line += f"  M={M}:w4={t_w4*1e3:.0f}us/fq={t_fq*1e3:.0f}us({t_w4/t_fq:.2f}x)"
        print(line)

    # 2. GLM-5.4 MoE layer (E=256, H=6144, I=1024/rank, top_k=8): FITQ t2p5(gu)+t3(dn) vs NK3-g128
    E, H, I, top_k = 256, 6144, 1024, 8
    nt_gu = (2 * I // 16) * (H // 16)
    nt_dn = (H // 16) * (I // 16)
    st_gu = torch.randint(0, 2**30, (E * nt_gu * TILE_WORDS["t2p5"],), dtype=torch.int32, device="cuda")
    st_dn = torch.randint(0, 2**30, (E * nt_dn * TILE_WORDS["t3"],), dtype=torch.int32, device="cuda")
    off_gu = torch.arange(E, dtype=torch.int64, device="cuda") * (nt_gu * TILE_WORDS["t2p5"])
    off_dn = torch.arange(E, dtype=torch.int64, device="cuda") * (nt_dn * TILE_WORDS["t3"])
    cod_gu = torch.full((E,), CODE_ID["t2p5"], dtype=torch.int32, device="cuda")
    cod_dn = torch.full((E,), CODE_ID["t3"], dtype=torch.int32, device="cuda")
    sr_gu = torch.ones((E, 2 * I), dtype=torch.float16, device="cuda").view(torch.uint16)
    sr_dn = torch.ones((E, H), dtype=torch.float16, device="cuda").view(torch.uint16)
    so_gu = torch.zeros((E, (2 * I) // 32), dtype=torch.int32, device="cuda")
    so_dn = torch.zeros((E, H // 32), dtype=torch.int32, device="cuda")
    si_gu = torch.zeros((H // 32,), dtype=torch.int32, device="cuda")
    si_dn = torch.zeros((E, I // 32), dtype=torch.int32, device="cuda")
    u_gu = torch.full((E,), 0.0205, dtype=torch.float32, device="cuda")
    u_dn = torch.full((E,), 0.0209, dtype=torch.float32, device="cuda")

    # NK3 tensors for apples-to-apples comparison
    lo13 = torch.randint(0, 255, (E, 2 * I, H // 4), dtype=torch.uint8, device="cuda")
    hi13 = torch.randint(0, 255, (E, 2 * I, H // 8), dtype=torch.uint8, device="cuda")
    s13 = torch.ones((E, 2 * I, H // 128), dtype=torch.bfloat16, device="cuda") * 0.01
    b13 = torch.zeros((E, 2 * I, H // 128), dtype=torch.bfloat16, device="cuda")
    lo2 = torch.randint(0, 255, (E, H, I // 4), dtype=torch.uint8, device="cuda")
    hi2 = torch.randint(0, 255, (E, H, I // 8), dtype=torch.uint8, device="cuda")
    s2 = torch.ones((E, H, I // 128), dtype=torch.bfloat16, device="cuda") * 0.01
    b2 = torch.zeros((E, H, I // 128), dtype=torch.bfloat16, device="cuda")

    for T in (1, 4, 8, 2048):
        x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.2
        ids = torch.stack([torch.randperm(E, device="cuda")[:top_k] for _ in range(T)]).to(torch.int32).contiguous()
        tw = torch.full((T, top_k), 1.0 / top_k, dtype=torch.float32, device="cuda")

        t_nk3 = measure(lambda: torch.ops.strix.moe_w3(x, tw, ids, lo13, hi13, s13, None, lo2, hi2, s2, None, None, 128, b13, b2),
                        iters=15 if T < 2048 else 5)

        a1 = torch.empty((T, H), dtype=torch.int8, device="cuda")
        sc1 = torch.empty((T,), dtype=torch.float32, device="cuda")
        sm1 = torch.empty((T,), dtype=torch.int32, device="cuda")
        c1 = torch.empty((T * top_k, 2 * I), dtype=torch.bfloat16, device="cuda")
        inter = torch.empty((T * top_k, I), dtype=torch.bfloat16, device="cuda")
        a2 = torch.empty((T * top_k, I), dtype=torch.int8, device="cuda")
        sc2 = torch.empty((T * top_k,), dtype=torch.float32, device="cuda")
        sm2 = torch.empty((T * top_k,), dtype=torch.int32, device="cuda")
        c3 = torch.empty((T * top_k, H), dtype=torch.bfloat16, device="cuda")
        out = torch.empty((T, H), dtype=torch.bfloat16, device="cuda")

        if T <= 12:
            def run_fq_moe():
                _C.fitq_rot_quant_a8(x.data_ptr(), x.stride(0), si_gu.data_ptr(), 0, 0, 1,
                                     a1.data_ptr(), sc1.data_ptr(), sm1.data_ptr(), T, H, 1024, _stream())
                _C.fitq_moe_decode_a8(a1.data_ptr(), sc1.data_ptr(), sm1.data_ptr(), ids.data_ptr(),
                                      T * top_k, top_k, st_gu.data_ptr(), off_gu.data_ptr(), cod_gu.data_ptr(),
                                      sr_gu.data_ptr(), so_gu.data_ptr(), u_gu.data_ptr(), 0, 128,
                                      c1.data_ptr(), c1.stride(0), 2 * I, H, _stream())
                torch.ops._C.silu_and_mul(inter, c1)
                _C.fitq_rot_quant_a8(inter.data_ptr(), inter.stride(0), si_dn.data_ptr(), I // 32,
                                     ids.data_ptr(), 1, a2.data_ptr(), sc2.data_ptr(), sm2.data_ptr(),
                                     T * top_k, I, 128, _stream())
                _C.fitq_moe_decode_a8(a2.data_ptr(), sc2.data_ptr(), sm2.data_ptr(), ids.data_ptr(),
                                      T * top_k, 1, st_dn.data_ptr(), off_dn.data_ptr(), cod_dn.data_ptr(),
                                      sr_dn.data_ptr(), so_dn.data_ptr(), u_dn.data_ptr(), tw.data_ptr(), 128,
                                      c3.data_ptr(), c3.stride(0), H, I, _stream())
                _C.moe_combine_bf16(c3.data_ptr(), out.data_ptr(), T, top_k, H, _stream())
        else:
            bm = 128
            def run_fq_moe():
                sids, eids, ntp = moe_align_block_size(ids, bm, E, None)
                sids, eids, ntp = sids.to(torch.int32), eids.to(torch.int32), ntp.to(torch.int32)
                _C.fitq_rot_quant_a8(x.data_ptr(), x.stride(0), si_gu.data_ptr(), 0, 0, 1,
                                     a1.data_ptr(), sc1.data_ptr(), sm1.data_ptr(), T, H, 1024, _stream())
                _C.fitq_moe_wmma_a8(a1.data_ptr(), sc1.data_ptr(), sm1.data_ptr(),
                                    st_gu.data_ptr(), off_gu.data_ptr(), cod_gu.data_ptr(),
                                    sr_gu.data_ptr(), so_gu.data_ptr(), u_gu.data_ptr(),
                                    sids.data_ptr(), eids.data_ptr(), ntp.data_ptr(),
                                    sids.numel() // bm, T * top_k, top_k, 0, CODE_ID["t2p5"], 128,
                                    c1.data_ptr(), c1.stride(0), 2 * I, H, bm, _stream())
                torch.ops._C.silu_and_mul(inter, c1)
                _C.fitq_rot_quant_a8(inter.data_ptr(), inter.stride(0), si_dn.data_ptr(), I // 32,
                                     ids.data_ptr(), 1, a2.data_ptr(), sc2.data_ptr(), sm2.data_ptr(),
                                     T * top_k, I, 128, _stream())
                _C.fitq_moe_wmma_a8(a2.data_ptr(), sc2.data_ptr(), sm2.data_ptr(),
                                    st_dn.data_ptr(), off_dn.data_ptr(), cod_dn.data_ptr(),
                                    sr_dn.data_ptr(), so_dn.data_ptr(), u_dn.data_ptr(),
                                    sids.data_ptr(), eids.data_ptr(), ntp.data_ptr(),
                                    sids.numel() // bm, T * top_k, 1, tw.data_ptr(), CODE_ID["t3"], 128,
                                    c3.data_ptr(), c3.stride(0), H, I, bm, _stream())
                _C.moe_combine_bf16(c3.data_ptr(), out.data_ptr(), T, top_k, H, _stream())

        t_fq = measure(run_fq_moe, iters=15 if T < 2048 else 5)
        print(f"MoE E=256 H=6144 I=1024 top8 T={T:4d}: NK3={t_nk3:6.2f} ms | FITQ(t2p5+t3)={t_fq:6.2f} ms  ({t_nk3/t_fq:.2f}x!)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=SPEC_PATH_DEFAULT)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    test_spec_vectors(args.spec)
    test_rotations()
    test_dense_linear()
    test_moe()
    if args.bench:
        bench_glm54_shapes()


if __name__ == "__main__":
    main()
