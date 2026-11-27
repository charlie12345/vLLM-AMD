# SPDX-License-Identifier: Apache-2.0
"""Verify gfx1151 DS41 Triton patches:
1. Split-K + fused inverse-RoPE sparse MLA decode vs stock fallback + standalone inverse RoPE.
2. Fused Triton BF16-WMMA prefill MQA indexer logits vs reference FP32 computation.
GPU test: run in a model-test window.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops  # noqa: E402
from vllm_strix.ds41.patches import patch_decode_inv_rope, patch_indexer_logits  # noqa: E402


def bench(fn, it=100):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / it * 1e6


def test_splitk_mla():
    torch.manual_seed(0)
    dev = "cuda"
    H, nope, rope = 32, 448, 64
    D = nope + rope
    block_size = 64
    num_blocks = 32
    main_cache = torch.randint(0, 128, (num_blocks, block_size, 584), dtype=torch.uint8, device=dev)
    extra_cache = torch.randint(0, 128, (num_blocks, block_size, 584), dtype=torch.uint8, device=dev)
    for cache in (main_cache, extra_cache):
        flat = cache.view(num_blocks, -1)
        flat[:, block_size * 576 :] = 124
        rope_view = flat[:, : block_size * 576].view(num_blocks, block_size, 576)[:, :, nope:nope + rope * 2]
        rope_view.view(torch.uint16).fill_(0x3F00)
    attn_sink = torch.randn(H, dtype=torch.float32, device=dev) * 0.5
    cos_sin = torch.randn(4096, rope, dtype=torch.float32, device=dev)
    c, s = cos_sin[:, : rope // 2], cos_sin[:, rope // 2 :]
    norm = (c * c + s * s).sqrt().clamp_min(1e-6)
    cos_sin = torch.cat([c / norm, s / norm], dim=-1).contiguous()
    scale = D ** -0.5

    orig_ragged = ops._rocm_sparse_attn_decode_ragged_triton
    os.environ["VLLM_STRIX_DS41_SPLITK"] = "1"
    patch_decode_inv_rope()
    splitk_ragged = ops._rocm_sparse_attn_decode_ragged_triton
    assert splitk_ragged is not orig_ragged, "splitk patch did not install"

    # Short prompt edge case (swa=16, no extra cache)
    q1 = (torch.randn(1, H, D, device=dev) * 0.5).bfloat16()
    idx1 = torch.randint(0, num_blocks * block_size, (16,), dtype=torch.int32, device=dev)
    ip1 = torch.tensor([0, 16], dtype=torch.int32, device=dev)
    pos1 = torch.tensor([16], dtype=torch.int64, device=dev)
    ref1 = orig_ragged(q1, main_cache, idx1, ip1, scale, attn_sink, nope, rope)
    ops.rocm_inverse_rope_rows_(ref1, pos1, cos_sin, rope)
    got1 = splitk_ragged(q1, main_cache, idx1, ip1, scale, attn_sink, nope, rope,
                         inv_rope_positions=pos1, inv_rope_cos_sin_cache=cos_sin)
    rel1 = ((got1.float() - ref1.float()).norm() / ref1.float().norm().clamp_min(1e-6)).item()
    assert rel1 < 2e-2, ("short", rel1)
    print(f"T=1 (short SWA=16, no extra): rel={rel1:.2e} OK")

    for T in (1, 2, 4, 5, 8):
        q = (torch.randn(T, H, D, device=dev) * 0.5).bfloat16()
        swa_len, topk_len = 128, 512
        main_idx = torch.randint(0, num_blocks * block_size, (T * swa_len,), dtype=torch.int32, device=dev)
        main_indptr = torch.arange(0, (T + 1) * swa_len, swa_len, dtype=torch.int32, device=dev)
        extra_idx = torch.randint(0, num_blocks * block_size, (T * topk_len,), dtype=torch.int32, device=dev)
        extra_indptr = torch.arange(0, (T + 1) * topk_len, topk_len, dtype=torch.int32, device=dev)
        pos = torch.arange(100, 100 + T, dtype=torch.int64, device=dev)

        ref = orig_ragged(
            q, main_cache, main_idx, main_indptr, scale, attn_sink, nope, rope,
            extra_cache=extra_cache, extra_indices=extra_idx, extra_indptr=extra_indptr,
        )
        ref_rot = ref.clone()
        ops.rocm_inverse_rope_rows_(ref_rot, pos, cos_sin, rope)

        got = splitk_ragged(
            q, main_cache, main_idx, main_indptr, scale, attn_sink, nope, rope,
            extra_cache=extra_cache, extra_indices=extra_idx, extra_indptr=extra_indptr,
            inv_rope_positions=pos, inv_rope_cos_sin_cache=cos_sin,
        )
        diff = (got.float() - ref_rot.float()).abs().max().item()
        rel = ((got.float() - ref_rot.float()).norm() / ref_rot.float().norm().clamp_min(1e-6)).item()
        assert rel < 2e-2, (T, diff, rel)

        def run_ref():
            o = orig_ragged(
                q, main_cache, main_idx, main_indptr, scale, attn_sink, nope, rope,
                extra_cache=extra_cache, extra_indices=extra_idx, extra_indptr=extra_indptr,
            )
            ops.rocm_inverse_rope_rows_(o, pos, cos_sin, rope)
            return o

        def run_sk():
            return splitk_ragged(
                q, main_cache, main_idx, main_indptr, scale, attn_sink, nope, rope,
                extra_cache=extra_cache, extra_indices=extra_idx, extra_indptr=extra_indptr,
                inv_rope_positions=pos, inv_rope_cos_sin_cache=cos_sin,
            )

        us_ref = bench(run_ref)
        us_sk = bench(run_sk)
        print(f"T={T} (SWA={swa_len}+TopK={topk_len}): rel={rel:.2e} max={diff:.3e} | "
              f"stock+invrope {us_ref:6.1f} us -> splitK+fused {us_sk:6.1f} us ({us_ref/us_sk:.2f}x)")


def test_prefill_mqa():
    torch.manual_seed(1)
    dev = "cuda"
    patch_indexer_logits()
    fn = ops.rocm_fp8_mqa_logits
    # Test H=32 and H=64, non-multiple M=37, packed multi-sequence ks/ke
    for H, M, N in ((32, 37, 519), (64, 53, 1031), (32, 256, 2048)):
        D = 128
        q = torch.randn(M, H, D, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        k = torch.randn(N, D, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        s = torch.rand(N, 1, device=dev, dtype=torch.float32) * 0.1
        w = torch.randn(M, H, device=dev, dtype=torch.float32)
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        ke = torch.arange(1, M + 1, dtype=torch.int32, device=dev).clamp_max(N)
        if M > 20:
            # Second packed sequence in the second half of M starting at N//2
            half = M // 2
            ks[half:] = N // 2
            ke[half:] = (N // 2 + torch.arange(1, M - half + 1, dtype=torch.int32, device=dev)).clamp_max(N)
        got = fn(q, (k, s), w, ks, ke).clone()
        # Exact FP32 reference
        qf = q.float().transpose(0, 1)  # [H, M, D]
        kf = k.float().t()              # [D, N]
        sc = torch.matmul(qf, kf) * s.reshape(1, 1, N)
        sc = sc.relu() * w.transpose(0, 1).unsqueeze(-1)
        ref = sc.sum(dim=0)
        cols = torch.arange(N, device=dev)[None, :]
        ref.masked_fill_((cols < ks[:, None]) | (cols >= ke[:, None]), float("-inf"))
        fin = torch.isfinite(ref)
        mism = int((fin != torch.isfinite(got)).sum())
        rel = ((got[fin] - ref[fin]).norm() / ref[fin].norm().clamp_min(1e-6)).item()
        assert mism == 0 and rel < 1e-3, (H, M, N, mism, rel)
        print(f"MQA prefill H={H} M={M} N={N}: mism={mism} rel={rel:.2e} OK")

    # Speed check at realistic DS41 shapes (H=32 and H=64, M=2048, N=8192)
    for H in (32, 64):
        M, N, D = 2048, 8192, 128
        q = torch.randn(M, H, D, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        k = torch.randn(N, D, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        s = torch.rand(N, 1, device=dev, dtype=torch.float32) * 0.1
        w = torch.randn(M, H, device=dev, dtype=torch.float32)
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        ke = torch.arange(N - M + 1, N + 1, dtype=torch.int32, device=dev)
        us = bench(lambda: fn(q, (k, s), w, ks, ke), it=10)
        print(f"MQA prefill speed H={H} M={M} N={N}: {us/1e3:.2f} ms/layer (x40 = {us*40/1e6:.2f} s)")


if __name__ == "__main__":
    test_splitk_mla()
    test_prefill_mqa()
    print("ALL OK")
