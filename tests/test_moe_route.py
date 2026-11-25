# SPDX-License-Identifier: Apache-2.0
"""Fused-routing MoE decode (strix::moe_w4_route) vs vLLM fused_topk + strix::moe_w4, and timing."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
E, H, I, G, K = 128, 4096, 768, 128, 8


def make(N, Kd):
    return (torch.randint(0, 256, (E, N, Kd // 2), dtype=torch.uint8, device=dev),
            (torch.rand(E, N, Kd // G, device=dev) * 0.02 + 0.001).half(),
            torch.randint(0, 256, (E, N // 2, Kd // G), dtype=torch.uint8, device=dev))


def main():
    w13, s13, z13 = make(2 * I, H)
    w2, s2, z2 = make(H, I)
    ok = True
    for T in (1, 2, 4):
        for ldt in (torch.float16, torch.float32):
            for renorm in (False, True):
                x = torch.randn(T, H, device=dev).half()
                lg = (torch.randn(T, E, device=dev) * 2).to(ldt)
                tw, ids, _ = fused_topk(x, lg, K, renorm, scoring_func="softmax")
                want = torch.ops.strix.moe_w4(x, tw, ids, w13, s13, z13, w2, s2, z2, None, 1, G, 0).float()
                got = torch.ops.strix.moe_w4_route(x, lg, K, renorm, w13, s13, z13, w2, s2, z2, None, 1, G, 0).float()
                err = (got - want).abs().max().item() / (want.abs().max().item() + 1e-6)
                good = err < 1e-2
                ok &= good
                print(f"{'OK ' if good else 'BAD'} route T{T} {ldt} renorm={renorm}: rel err {err:.1e}")
    print("ALL OK" if ok else "FAILURES")
    x = torch.randn(1, H, device=dev).half()
    lgs = [torch.randn(1, E, device=dev).half() for _ in range(64)]

    def t(fn, it=300):
        for i in range(10):
            fn(lgs[i % 64])
        torch.cuda.synchronize()
        a = time.perf_counter()
        for i in range(it):
            fn(lgs[i % 64])
        torch.cuda.synchronize()
        return (time.perf_counter() - a) / it * 1e6

    def sep(lg):
        tw, ids, _ = fused_topk(x, lg, K, False, scoring_func="softmax")
        return torch.ops.strix.moe_w4(x, tw, ids, w13, s13, z13, w2, s2, z2, None, 1, G, 0)

    fused = lambda lg: torch.ops.strix.moe_w4_route(x, lg, K, False, w13, s13, z13, w2, s2, z2, None, 1, G, 0)  # noqa
    print(f"T=1: topk + moe_w4 {t(sep):.1f} us, fused routing {t(fused):.1f} us (eager, incl. op overhead)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
