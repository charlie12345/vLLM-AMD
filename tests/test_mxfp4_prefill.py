# SPDX-License-Identifier: Apache-2.0
"""MXFP4 MoE prefill: WMMA grouped GEMM (moe_wmma bfmt 5) vs the per-expert dequant reference, + timing."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mxfp4 as T  # noqa: E402
import vllm_strix.ops as ops  # noqa: E402

gen = torch.Generator().manual_seed(0)
H, K = 5120, 6
for E, I, Tn in ((32, 1056, 256), (32, 1248, 300)):
    w13, s13, w2, s2 = (t.cuda() for t in T.make(E, I, H, gen))
    x = (torch.randn(Tn, H, generator=gen) * 0.5).bfloat16().cuda()
    ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(Tn)]).int().cuda()
    tw = (torch.rand(Tn, K, generator=gen) * 0.5).cuda()
    ops.MX_WMMA = False
    ref = ops._moe_mxfp4(x, tw, ids, w13, s13, w2, s2, None, 10.0).float()
    ops.MX_WMMA = True
    out = ops._moe_mxfp4(x, tw, ids, w13, s13, w2, s2, None, 10.0).float()
    rel = ((out - ref).norm() / ref.norm()).item()
    print(f"E={E} I={I} T={Tn}: WMMA vs reference rel err {rel:.2e}")
    assert rel < 2e-2, rel
for I in (1056, 1248):
    E = 384
    w13, s13, w2, s2 = (t.cuda() for t in T.make(E, I, H, gen))
    for Tn in (2048, 8192):
        x = (torch.randn(Tn, H, generator=gen) * 0.5).bfloat16().cuda()
        ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(Tn)]).int().cuda()
        tw = torch.rand(Tn, K, generator=gen).cuda()
        for _ in range(2):
            ops._moe_mxfp4(x, tw, ids, w13, s13, w2, s2, None, 10.0)
        flops = 2 * Tn * K * 3 * H * I
        for cfg in (0, 1):
            ops.MX_GU_CFG = cfg
            ops._moe_mxfp4(x, tw, ids, w13, s13, w2, s2, None, 10.0)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(3):
                ops._moe_mxfp4(x, tw, ids, w13, s13, w2, s2, None, 10.0)
            torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 3
            print(f"I={I} T={Tn} gate_up cfg {cfg}: {dt * 1e3:.1f} ms per layer ({flops / dt / 1e12:.1f} TFLOP/s), "
                  f"x40 = {dt * 40:.2f} s -> {Tn / (dt * 40):.0f} tok/s MoE-only")
        ops.MX_GU_CFG = 1
    del w13, s13, w2, s2
    torch.cuda.empty_cache()
