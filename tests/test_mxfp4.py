# SPDX-License-Identifier: Apache-2.0
"""MXFP4 MoE decode kernels (csrc/kernels/mxfp4.hip) against a torch reference built on
tests/ds41_ref_kernels.py (the DeepSeek-V4.1 reference semantics). GPU test: run in a model-test window.

  python tests/test_mxfp4.py            # correctness (all codes, DeepSeek shapes) + decode bandwidth
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_ref_kernels as R  # noqa: E402
from vllm_strix import _C  # noqa: E402

dev = "cuda"


def stream():
    return torch.cuda.current_stream().cuda_stream


def test_codes():
    """Every byte (two E2M1 codes) under several E8M0 scales, through mx_dequant."""
    w = torch.arange(256, dtype=torch.uint8).repeat(4, 1)  # [4, 256] -> K = 512
    sc = torch.tensor([127, 110, 140, 1], dtype=torch.uint8).repeat_interleave(16).view(4, 16)
    ref = R.dequant_fp4(w.view(torch.float4_e2m1fn_x2), sc.view(torch.float8_e8m0fnu))
    wd, sd = w.to(dev), sc.to(dev)  # keep the device copies alive until the kernel has run
    for bf in (False, True):
        out = torch.empty(4, 512, dtype=torch.bfloat16 if bf else torch.float16, device=dev)
        _C.mx_dequant(wd.data_ptr(), sd.data_ptr(), 4, 512, out.data_ptr(), bf, stream())
        torch.cuda.synchronize()
        exp = ref.to(out.dtype)
        assert torch.equal(out.cpu(), exp), (bf, (out.cpu().float() - exp.float()).abs().max())
    print("codes: all 16 E2M1 codes x 4 scales exact (f16 and bf16 out)")


def make(E, I, H, gen):
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=gen)
    s13 = torch.randint(118, 124, (E, 2 * I, H // 32), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=gen)
    s2 = torch.randint(118, 124, (E, H, I // 32), dtype=torch.uint8, generator=gen)
    return w13, s13, w2, s2


def reference(x, ids, tw, w13, s13, w2, s2, I, limit):
    T, K = ids.shape
    out = torch.zeros(T, x.shape[1])
    for t in range(T):
        for s in range(K):
            e = int(ids[t, s])
            W = R.dequant_fp4(w13[e].view(torch.float4_e2m1fn_x2), s13[e].view(torch.float8_e8m0fnu))
            gu = W @ x[t].float()
            g = gu[:I].bfloat16().float()
            u = gu[I:].bfloat16().float()
            u = u.clamp(-limit, limit)
            g = g.clamp(max=limit)
            a = (torch.nn.functional.silu(g) * u * tw[t, s]).bfloat16().float()
            W2 = R.dequant_fp4(w2[e].view(torch.float4_e2m1fn_x2), s2[e].view(torch.float8_e8m0fnu))
            out[t] += W2 @ a
    return out


def run(x, ids, tw, w13, s13, w2, s2, I, H, limit, out_fmt=2):
    T, K = ids.shape
    inter = torch.empty(T * K, I, dtype=torch.float16, device=dev)
    out = torch.empty(T, H, dtype={0: torch.float16, 1: torch.bfloat16, 2: torch.float32}[out_fmt], device=dev)
    _C.moe_mxfp4(x.data_ptr(), x.stride(0), x.dtype == torch.bfloat16, ids.data_ptr(), tw.data_ptr(), 0, T, K,
                 w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(), inter.data_ptr(), out.data_ptr(),
                 out.stride(0), out_fmt, I, H, limit, True, stream())
    return out


def test_moe():
    gen = torch.Generator().manual_seed(0)
    H, E, K, limit = 5120, 8, 6, 10.0
    for I in (1056, 1248):
        w13, s13, w2, s2 = make(E, I, H, gen)
        for T in (1, 3):
            x = (torch.randn(T, H, generator=gen) * 0.5).bfloat16()
            ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).int()
            tw = torch.rand(T, K, generator=gen) * 0.5
            ref = reference(x, ids, tw, w13, s13, w2, s2, I, limit)
            g = [t.to(dev) for t in (x, ids, tw, w13, s13, w2, s2)]
            out = run(*g, I, H, limit).cpu()
            rel = ((out - ref).norm() / ref.norm()).item()
            cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), 0).item()
            print(f"moe I={I} T={T}: rel err {rel:.2e}, cos {cos:.8f}")
            assert rel < 2e-3, rel


def bench():
    """Decode bandwidth with all 384 experts of one rank's share resident (cold weights per call)."""
    gen = torch.Generator().manual_seed(1)
    H, E, K = 5120, 384, 6
    for I in (1056, 1248):
        w13, s13, w2, s2 = (t.to(dev) for t in make(E, I, H, gen))
        x = torch.randn(1, H, device=dev).bfloat16()
        tw = torch.rand(1, K, device=dev)
        per_call = K * (2 * I * H // 2 + 2 * I * H // 32 + H * I // 2 + H * I // 32)
        ids_all = [torch.randperm(E, generator=gen)[:K].int().view(1, K).to(dev) for _ in range(64)]
        for _ in range(5):
            run(x, ids_all[0], tw, w13, s13, w2, s2, I, H, 10.0, 1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 200
        for i in range(n):
            run(x, ids_all[i % 64], tw, w13, s13, w2, s2, I, H, 10.0, 1)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        print(f"bench I={I}: {dt * 1e6:.0f} us/call (T=1, top-6), {per_call / dt / 1e9:.0f} GB/s of expert bytes")
        del w13, s13, w2, s2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    test_codes()
    test_moe()
    bench()
