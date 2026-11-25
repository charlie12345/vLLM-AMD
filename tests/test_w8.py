# SPDX-License-Identifier: Apache-2.0
"""FP8 / INT8 weight kernels vs a float32 reference, plus a DRAM-bound benchmark against vLLM's
stock ROCm paths. Run: python tests/test_w8.py [--bench]"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401

dev = "cuda"
torch.manual_seed(0)
FP8 = torch.float8_e4m3fn


def ref_deq(w, fmt, s, smode, bn, bk):
    wf = w.float() if fmt == 0 else w.view(torch.int8).float()
    N, K = wf.shape
    if smode == 0:
        return wf * s[0]
    if smode == 1:
        return wf * s[:, None]
    return wf * s.repeat_interleave(bn, 0)[:N].repeat_interleave(bk, 1)[:, :K]


def make(N, K, fmt, smode, bn=128, bk=128):
    if fmt == 0:
        w = (torch.randn(N, K, device=dev) * 2).clamp(-448, 448).to(FP8)
    else:
        w = torch.randint(-127, 128, (N, K), dtype=torch.int8, device=dev)
    if smode == 0:
        s = torch.rand(1, device=dev) * 0.01 + 1e-3
    elif smode == 1:
        s = torch.rand(N, device=dev) * 0.01 + 1e-3
    else:
        s = torch.rand((N + bn - 1) // bn, (K + bk - 1) // bk, device=dev) * 0.01 + 1e-3
    return w, s


def check(name, got, want, tol=2e-2):
    err = (got.float() - want).abs().max().item()
    scale = want.abs().max().item() + 1e-6
    ok = err / scale < tol
    print(f"{'OK ' if ok else 'BAD'} {name}: max rel err {err / scale:.2e}")
    return ok


def test():
    ok = True
    for dtype in (torch.float16, torch.bfloat16):
        for fmt, smodes in ((0, (0, 1, 2)), (1, (0, 1))):
            for smode in smodes:
                for (N, K) in ((4096, 4096), (1536, 768), (2112, 7168), (384, 2048)):
                    w, s = make(N, K, fmt, smode)
                    wd = ref_deq(w, fmt, s, smode, 128, 128)
                    bias = torch.randn(N, device=dev).to(dtype)
                    for M in (1, 2, 3, 6, 8, 16, 33):
                        x = torch.randn(M, K, device=dev).to(dtype)
                        want = x.float() @ wd.t() + bias.float()
                        got = torch.ops.strix.w8_linear(x, w.view(torch.uint8), fmt, s, smode, 128, 128, bias)
                        ok &= check(f"w8 {dtype} fmt{fmt} s{smode} N{N} K{K} M{M}", got, want)
    return ok


def test_moe_fp8():
    ok = True
    E, H, I, k, bn, bk = 16, 1024, 384, 4, 128, 128
    for dtype in (torch.float16, torch.bfloat16):
        w13 = (torch.randn(E, 2 * I, H, device=dev) * 2).to(FP8)
        w2 = (torch.randn(E, H, I, device=dev) * 2).to(FP8)
        s13 = torch.rand(E, (2 * I + bn - 1) // bn, (H + bk - 1) // bk, device=dev) * 0.01 + 1e-3
        s2 = torch.rand(E, (H + bn - 1) // bn, (I + bk - 1) // bk, device=dev) * 0.01 + 1e-3
        for T in (1, 3, 8):
            x = (torch.randn(T, H, device=dev) * 0.5).to(dtype)
            ids = torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(T)]).int()
            tw = torch.softmax(torch.randn(T, k, device=dev), -1)
            want = torch.zeros(T, H, device=dev)
            for t in range(T):
                for j in range(k):
                    e = int(ids[t, j])
                    W13 = ref_deq(w13[e], 0, s13[e], 2, bn, bk)
                    W2 = ref_deq(w2[e], 0, s2[e], 2, bn, bk)
                    gu = (x[t].float() @ W13.t()).to(dtype).float()
                    a = (torch.nn.functional.silu(gu[:I]) * gu[I:]).to(dtype).float()
                    want[t] += tw[t, j] * (a @ W2.t())
            got = torch.ops.strix.moe_fp8(x, tw, ids, w13.view(torch.uint8), s13, w2.view(torch.uint8), s2, None, bn, bk)
            ok &= check(f"moe fp8 {dtype} T{T}", got, want, 3e-2)
    return ok


def bench():
    def t(fns, it=200):
        for i in range(10):
            fns[i % len(fns)]()
        torch.cuda.synchronize()
        a = time.perf_counter()
        for i in range(it):
            fns[i % len(fns)]()
        torch.cuda.synchronize()
        return (time.perf_counter() - a) / it * 1e6

    try:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import w8a8_triton_block_scaled_mm
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
    except Exception as e:  # noqa: BLE001
        w8a8_triton_block_scaled_mm = None
        print("no stock triton block fp8 kernel:", e)
    print("\nFP8 block-128 (bf16 act)   M   strix us   GB/s  | stock triton block us")
    for (N, K) in ((4096, 7168), (7168, 2048), (12288, 4096), (2112, 7168)):
        nbytes = N * K
        copies = max(2, (256 << 20) // nbytes + 1)
        ws = [make(N, K, 0, 2) for _ in range(copies)]
        for M in (1, 2, 4, 8):
            x = torch.randn(M, K, device=dev).bfloat16()
            us = t([lambda w=w: torch.ops.strix.w8_linear(x, w[0].view(torch.uint8), 0, w[1], 2, 128, 128, None) for w in ws])
            us_s = float("nan")
            if w8a8_triton_block_scaled_mm is not None:
                try:
                    def stock(w):
                        q, qs = per_token_group_quant_fp8(x, 128)
                        return w8a8_triton_block_scaled_mm(q, w[0], qs, w[1], [128, 128], output_dtype=torch.bfloat16)
                    us_s = t([lambda w=w: stock(w) for w in ws], 50)
                except Exception as e:  # noqa: BLE001
                    print("   stock failed:", str(e)[:120])
                    w8a8_triton_block_scaled_mm = None
            print(f"  {N:6d}x{K:<6d}           {M:3d} {us:9.1f} {nbytes / us / 1e3:6.0f}  | {us_s:9.1f}")
        del ws
    E, H, I, k = 128, 4096, 768, 8
    w13 = (torch.randn(E, 2 * I, H, device=dev)).to(FP8)
    w2 = (torch.randn(E, H, I, device=dev)).to(FP8)
    s13 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01
    s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
    print("\nMoE FP8 block E128 H4096 I768 top8 (TP=2 shard of Qwen3-235B-FP8)")
    for T in (1, 2, 4, 8):
        x = torch.randn(T, H, device=dev).bfloat16()
        sets = [torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(T)]).int() for _ in range(32)]
        tw = torch.softmax(torch.randn(T, k, device=dev), -1)
        us = t([lambda ids=ids: torch.ops.strix.moe_fp8(x, tw, ids, w13.view(torch.uint8), s13, w2.view(torch.uint8), s2, None, 128, 128) for ids in sets])
        uniq = sum(len(set(i.flatten().tolist())) for i in sets) / len(sets)
        print(f"  T{T}: {us:8.1f} us  {uniq * 3 * I * H / us / 1e3:6.0f} GB/s")
    print("\nINT8 per-channel (bf16 act) M   strix us   GB/s")
    for (N, K) in ((4096, 4096), (12288, 4096)):
        nbytes = N * K
        ws = [make(N, K, 1, 1) for _ in range(max(2, (256 << 20) // nbytes + 1))]
        for M in (1, 4):
            x = torch.randn(M, K, device=dev).bfloat16()
            us = t([lambda w=w: torch.ops.strix.w8_linear(x, w[0].view(torch.uint8), 1, w[1], 1, 1, 1, None) for w in ws])
            print(f"  {N:6d}x{K:<6d}           {M:3d} {us:9.1f} {nbytes / us / 1e3:6.0f}")


if __name__ == "__main__":
    ok = test()
    ok &= test_moe_fp8()
    print("ALL OK" if ok else "FAILURES")
    if "--bench" in sys.argv:
        bench()
    sys.exit(0 if ok else 1)
