# SPDX-License-Identifier: Apache-2.0
"""Does DPM (clock ramp) slow memory-bound kernels when the GPU has short idle gaps (decode-like)? Times the
MXFP4 MoE decode kernel per call with CUDA events, back-to-back vs with a CPU-side gap after each call."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mxfp4 as T  # noqa: E402

gen = torch.Generator().manual_seed(1)
H, E, K, I = 5120, 384, 6, 1056
w13, s13, w2, s2 = (t.to("cuda") for t in T.make(E, I, H, gen))
x = torch.randn(1, H, device="cuda").bfloat16()
tw = torch.rand(1, K, device="cuda")
ids = [torch.randperm(E, generator=gen)[:K].int().view(1, K).cuda() for _ in range(64)]
for gap_us in (0, 50, 200, 1000):
    ts = []
    for i in range(120):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        T.run(x, ids[i % 64], tw, w13, s13, w2, s2, I, H, 10.0, 1)
        b.record()
        if gap_us:
            b.synchronize()
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) * 1e6 < gap_us:
                pass
        ts.append((a, b))
    torch.cuda.synchronize()
    d = sorted(a.elapsed_time(b) * 1000 for a, b in ts[20:])
    print(f"gap {gap_us:5d} us: median {d[len(d) // 2]:.0f} us, p90 {d[int(len(d) * 0.9)]:.0f} us per MoE call")
