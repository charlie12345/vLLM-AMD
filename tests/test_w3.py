# SPDX-License-Identifier: Apache-2.0
"""W3 (NK3) kernels: correctness vs a torch reference, and speed vs the W4 kernels on the
Qwen3-235B TP=2 shapes (weights rotated past the MALL)."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401
from vllm_strix import _C  # noqa: E402
from vllm_strix.w3pack import dequant3, pack_nk3  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
G = 128
S = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731


def rand3(shape, dt=torch.float16):
    q = torch.randint(0, 8, shape, dtype=torch.uint8, device=dev)
    s = (torch.rand(shape[:-1] + (shape[-1] // G,), device=dev) * 0.02 + 0.001).to(dt)
    z = torch.randint(0, 8, shape[:-1] + (shape[-1] // G,), dtype=torch.uint8, device=dev)
    lo, hi = pack_nk3(q)
    return q, s, z, lo, hi


def gemv3(x, lo, hi, s, z, N, K):
    out = torch.empty(N, dtype=x.dtype, device=dev)
    _C.w3_gemv(x.data_ptr(), lo.data_ptr(), hi.data_ptr(), s.data_ptr(), z.data_ptr(), out.data_ptr(), N, K, G,
               x.dtype == torch.bfloat16, S())
    return out


def moe3(x, tw, ids, w13, w2, I, H):
    T, k = ids.shape
    inter = torch.empty(T * k, I, dtype=x.dtype, device=dev)
    out = torch.empty(T, H, dtype=x.dtype, device=dev)
    _C.moe_w3(x.data_ptr(), H, ids.data_ptr(), tw.data_ptr(), 0, T, k, w13[3].data_ptr(), w13[4].data_ptr(),
              w13[1].data_ptr(), w13[2].data_ptr(), w2[3].data_ptr(), w2[4].data_ptr(), w2[1].data_ptr(),
              w2[2].data_ptr(), inter.data_ptr(), out.data_ptr(), H, I, H, G, x.dtype == torch.bfloat16, S())
    return out


def check(name, got, want, tol):
    err = (got.float() - want).abs().max().item() / (want.abs().max().item() + 1e-6)
    ok = err < tol
    print(f"{'OK ' if ok else 'BAD'} {name}: rel err {err:.2e}", flush=True)
    return ok


def main():
    ok = True
    for dt in (torch.float16, torch.bfloat16):
        for N, K in ((4608, 4096), (4096, 768), (128, 4096)):
            q, s, z, lo, hi = rand3((N, K), dt)
            x = torch.randn(K, device=dev).to(dt)
            want = dequant3(q, s, z, G) @ x.float()
            ok &= check(f"w3_gemv {dt} {N}x{K}", gemv3(x, lo, hi, s, z, N, K), want, 1e-2 if dt == torch.float16 else 3e-2)
        E, H, I, k = 8, 1024, 768, 4
        w13 = rand3((E, 2 * I, H), dt)
        w2 = rand3((E, H, I), dt)
        for T in (1, 3, 64):
            x = torch.randn(T, H, device=dev).to(dt)
            ids = torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(T)]).int()
            tw = torch.softmax(torch.randn(T, k, device=dev), -1)
            W13 = dequant3(w13[0], w13[1], w13[2], G)
            W2 = dequant3(w2[0], w2[1], w2[2], G)
            want = torch.zeros(T, H, device=dev)
            for t in range(T):
                for j in range(k):
                    e = int(ids[t, j])
                    gu = W13[e] @ x[t].float()
                    g = gu[:I].to(dt).float()
                    u = gu[I:].to(dt).float()
                    a = (g / (1 + torch.exp(-g)) * u).to(dt).float()
                    want[t] += tw[t, j] * (W2[e] @ a)
            tol = 2e-2 if dt == torch.float16 else 5e-2
            if T <= 3:
                ok &= check(f"moe_w3 {dt} T{T}", moe3(x, tw, ids, w13, w2, I, H), want, tol)
            got = torch.ops.strix.moe_wmma(x, tw, ids, w13[3], w13[1], w13[2], w2[3], w2[1], w2[2], None, E, 3, 2, G,
                                           128, 128, -1, w13[4], w2[4])
            ok &= check(f"moe_wmma bfmt3 {dt} T{T}", got, want, tol)
    print("ALL OK" if ok else "FAILURES", flush=True)

    def t(fns, it=300):
        for f in fns[:10]:
            f()
        torch.cuda.synchronize()
        a = time.perf_counter()
        for i in range(it):
            fns[i % len(fns)]()
        torch.cuda.synchronize()
        return (time.perf_counter() - a) / it * 1e6

    # MoE decode, Qwen3-235B TP=2 shard: W3 vs W4
    E, H, I, k = 128, 4096, 768, 8
    x = torch.randn(1, H, device=dev).half()
    tw = torch.softmax(torch.randn(1, k, device=dev), -1)
    sets = [torch.randperm(E, device=dev)[:k].view(1, k).int() for _ in range(64)]
    w13 = rand3((E, 2 * I, H))
    w2 = rand3((E, H, I))
    b3 = k * ((2 * I * H + H * I) * 3 / 8 + (2 * I * H + H * I) / G * 3)
    for gl in (32, 16):
        for dl in (8, 4, 16):
            os.environ["VLLM_STRIX_W3_GU_LPR"] = str(gl)
            os.environ["VLLM_STRIX_W3_DN_LPR"] = str(dl)
            us = t([lambda ids=ids: moe3(x, tw, ids, w13, w2, I, H) for ids in sets])
            print(f"moe_w3 T1 gu LPR{gl} dn LPR{dl}: {us:.1f} us  {b3 / us / 1e3:.0f} GB/s", flush=True)
    os.environ.pop("VLLM_STRIX_W3_GU_LPR")
    os.environ.pop("VLLM_STRIX_W3_DN_LPR")
    del w13, w2
    w13_4 = (torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev),
             (torch.rand(E, 2 * I, H // G, device=dev) * 0.02).half(),
             torch.randint(0, 256, (E, I, H // G), dtype=torch.uint8, device=dev))
    w2_4 = (torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev),
            (torch.rand(E, H, I // G, device=dev) * 0.02).half(),
            torch.randint(0, 256, (E, H // 2, I // G), dtype=torch.uint8, device=dev))
    us4 = t([lambda ids=ids: torch.ops.strix.moe_w4(x, tw, ids, *w13_4, *w2_4, None, 1, G, 0) for ids in sets])
    b4 = k * ((2 * I * H + H * I) / 2 + (2 * I * H + H * I) / G * 2.5)
    print(f"moe_w4 T1 (reference): {us4:.1f} us  {b4 / us4 / 1e3:.0f} GB/s", flush=True)
    for N, K in ((4608, 4096), (4096, 4096)):
        ws = [rand3((N, K)) for _ in range(24)]
        xx = torch.randn(K, device=dev).half()
        us = t([lambda w=w: gemv3(xx, w[3], w[4], w[1], w[2], N, K) for w in ws])
        print(f"w3_gemv {N}x{K}: {us:.1f} us  {N * K * (3 / 8 + 3 / G) / us / 1e3:.0f} GB/s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
