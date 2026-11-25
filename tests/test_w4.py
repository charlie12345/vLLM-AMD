# SPDX-License-Identifier: Apache-2.0
"""W4A16 kernels vs a float64-free torch reference, plus a bandwidth benchmark against vLLM's
stock ROCm paths. Run: python tests/test_w4.py [--bench]"""

import os
import sys
import time

os.environ.setdefault("VLLM_USE_TRITON_AWQ", "1")  # the ROCm wheel has no compiled AWQ ops

import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))

import vllm_strix.ops  # noqa: E402,F401
from vllm_strix.quant.w4 import awq_to_nk4  # noqa: E402

dev = "cuda"
torch.manual_seed(0)


def ref_dequant(w, s, z, zmode, G):
    N, K2 = w.shape
    K = K2 * 2
    q = torch.empty((N, K), dtype=torch.int32, device=w.device)
    q[:, 0::2] = (w & 0xF).int()
    q[:, 1::2] = (w >> 4).int()
    if zmode == 0:
        zz = torch.full((N, K // G), 8, dtype=torch.int32, device=w.device)
    elif zmode == 1:
        zp = torch.empty((N, K // G), dtype=torch.int32, device=w.device)
        zp[0::2] = (z & 0xF).int()
        zp[1::2] = (z >> 4).int()
        zz = zp
    else:
        zz = z.int()
    zz = zz.repeat_interleave(G, dim=1)
    ss = s.float().repeat_interleave(G, dim=1)
    return (q - zz).float() * ss


def make(N, K, G, zmode, dtype, E=None):
    shape = (N, K // 2) if E is None else (E, N, K // 2)
    w = torch.randint(0, 256, shape, dtype=torch.uint8, device=dev)
    s = (torch.rand(shape[:-1] + (K // G,), device=dev) * 0.02 + 0.001).to(dtype)
    if zmode == 0:
        z = None
    elif zmode == 1:
        z = torch.randint(0, 256, shape[:-2] + (N // 2, K // G), dtype=torch.uint8, device=dev)
    else:
        z = torch.randint(0, 16, shape[:-1] + (K // G,), dtype=torch.uint8, device=dev)
    return w, s, z


def check(name, got, want, tol=2e-2):
    err = (got.float() - want).abs().max().item()
    scale = want.abs().max().item() + 1e-6
    ok = err / scale < tol
    print(f"{'OK ' if ok else 'BAD'} {name}: max rel err {err / scale:.2e}")
    return ok


def test_gemv():
    ok = True
    for dtype in (torch.float16, torch.bfloat16):
        for zmode in (0, 1, 2):
            for (N, K, G) in ((4096, 4096, 128), (1536, 768, 128), (6144, 4096, 64), (512, 2560, 32)):
                w, s, z = make(N, K, G, zmode, dtype)
                wd = ref_dequant(w, s, z, zmode, G)
                bias = torch.randn(N, device=dev).to(dtype)
                for M in (1, 2, 3, 5, 8, 13, 16, 24, 40):
                    x = torch.randn(M, K, device=dev).to(dtype)
                    want = x.float() @ wd.t() + bias.float()
                    got = torch.ops.strix.w4_linear(x, w, s, z, zmode, G, bias)
                    ok &= check(f"gemv {dtype} z{zmode} N{N} K{K} G{G} M{M}", got, want)
    return ok


def ref_moe(x, tw, ids, w13, s13, z13, w2, s2, z2, zmode, G):
    T, H = x.shape
    E, I2, _ = w13.shape
    I = I2 // 2
    out = torch.zeros(T, H, device=dev)
    for t in range(T):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            W13 = ref_dequant(w13[e], s13[e], None if z13 is None else z13[e], zmode, G)
            W2 = ref_dequant(w2[e], s2[e], None if z2 is None else z2[e], zmode, G)
            gu = (x[t].float() @ W13.t()).to(x.dtype).float()
            g, u = gu[:I], gu[I:]
            a = (torch.nn.functional.silu(g) * u).to(x.dtype).float()
            out[t] += tw[t, k] * (a @ W2.t())
    return out


def test_moe():
    ok = True
    for dtype in (torch.float16, torch.bfloat16):
        for zmode in (0, 1):
            E, H, I, G, k = 16, 1024, 384, 128, 4
            w13, s13, z13 = make(2 * I, H, G, zmode, dtype, E)
            w2, s2, z2 = make(H, I, G, zmode, dtype, E)
            for T in (1, 3, 8):
                x = (torch.randn(T, H, device=dev) * 0.5).to(dtype)
                ids = torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(T)]).int()
                tw = torch.softmax(torch.randn(T, k, device=dev), -1)
                want = ref_moe(x, tw, ids, w13, s13, z13, w2, s2, z2, zmode, G)
                got = torch.ops.strix.moe_w4(x, tw, ids, w13, s13, z13, w2, s2, z2, None, zmode, G, 0)
                ok &= check(f"moe {dtype} z{zmode} T{T}", got, want, 3e-2)
    return ok


def test_awq_convert():
    from vllm.model_executor.layers.quantization.awq_triton import awq_dequantize_triton

    K, N, G = 1024, 512, 128
    qw = torch.randint(-(2**31), 2**31 - 1, (K, N // 8), dtype=torch.int32, device=dev)
    qz = torch.randint(-(2**31), 2**31 - 1, (K // G, N // 8), dtype=torch.int32, device=dev)
    sc = (torch.rand(K // G, N, device=dev) * 0.01).half()
    want = awq_dequantize_triton(qw, sc, qz).float()  # [K, N]
    w, z, s = awq_to_nk4(qw, qz, sc)
    got = ref_dequant(w, s, z, 2, G).t()
    return check("awq -> nk4 conversion vs ops.awq_dequantize", got, want, 1e-3)


def bench():
    """Weights rotate through >=128 MiB of copies and MoE routing through 32 random sets, so the
    32 MiB MALL cannot serve repeats: the GB/s figures are DRAM bandwidth."""

    def t(fns, it=200):
        n = len(fns)
        for i in range(10):
            fns[i % n]()
        torch.cuda.synchronize()
        a = time.perf_counter()
        for i in range(it):
            fns[i % n]()
        torch.cuda.synchronize()
        return (time.perf_counter() - a) / it * 1e6

    from vllm import _custom_ops as ops  # awq_gemm dispatches to Triton on ROCm

    print("\nshape            M   strix us  GB/s   | vllm awq us")
    for (N, K) in ((6144, 4096), (4096, 4096), (12288, 4096), (4096, 12288), (1536, 4096)):
        G = 128
        nbytes = N * K // 2 + N * (K // G) * 3
        copies = max(2, (128 << 20) // nbytes + 1)
        ws = [make(N, K, G, 2, torch.float16) for _ in range(copies)]
        awq = [(torch.randint(-(2**31), 2**31 - 1, (K, N // 8), dtype=torch.int32, device=dev),
                torch.randint(-(2**31), 2**31 - 1, (K // G, N // 8), dtype=torch.int32, device=dev),
                (torch.rand(K // G, N, device=dev) * 0.01).half()) for _ in range(copies)]
        for M in (1, 2, 4, 8, 16, 32):
            x = torch.randn(M, K, device=dev).half()
            us = t([lambda w=w: torch.ops.strix.w4_linear(x, w[0], w[1], w[2], 2, G, None) for w in ws])
            os.environ["VLLM_STRIX_W4_XLDS"] = "0"
            us_l = t([lambda w=w: torch.ops.strix.w4_linear(x, w[0], w[1], w[2], 2, G, None) for w in ws])
            os.environ.pop("VLLM_STRIX_W4_XLDS")
            us_v = t([lambda q=q: ops.awq_gemm(x, q[0], q[2], q[1], 8) for q in awq], 50)
            print(f"{N:6d}x{K:<6d} {M:4d} {us:9.1f} {nbytes / us / 1e3:6.0f}   | {us_v:9.1f} | x-global {us_l:8.1f}")
        del ws, awq
    # MoE: Qwen3-235B-A22B shard at TP=2 (128 experts, H 4096, I 1536/2, top-8)
    E, H, I, G, k = 128, 4096, 768, 128, 8
    w13, s13, z13 = make(2 * I, H, G, 1, torch.bfloat16, E)
    w2, s2, z2 = make(H, I, G, 1, torch.bfloat16, E)
    print("\nMoE E128 H4096 I768 top8 (one TP=2 shard)")
    for T in (1, 2, 4, 8, 16):
        x = torch.randn(T, H, device=dev).bfloat16()
        sets = [torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(T)]).int() for _ in range(32)]
        tw = torch.softmax(torch.randn(T, k, device=dev), -1)
        os.environ["VLLM_STRIX_W4_XLDS"] = "0"
        us0 = t([lambda ids=ids: torch.ops.strix.moe_w4(x, tw, ids, w13, s13, z13, w2, s2, z2, None, 1, G, 0) for ids in sets])
        os.environ.pop("VLLM_STRIX_W4_XLDS")
        print(f"  (activation from global: {us0:.1f} us)")
        us = t([lambda ids=ids: torch.ops.strix.moe_w4(x, tw, ids, w13, s13, z13, w2, s2, z2, None, 1, G, 0) for ids in sets])
        uniq = sum(len(set(i.flatten().tolist())) for i in sets) / len(sets)
        nbytes = uniq * (2 * I * H // 2 + H * I // 2 + (2 * I * H + H * I) // G * 2.25)
        print(f"T{T:3d}: {us:8.1f} us  {nbytes / us / 1e3:6.0f} GB/s (avg unique experts {uniq:.1f})")


if __name__ == "__main__":
    ok = test_awq_convert()
    ok &= test_gemv()
    ok &= test_moe()
    print("ALL OK" if ok else "FAILURES")
    if "--bench" in sys.argv:
        bench()
    sys.exit(0 if ok else 1)
