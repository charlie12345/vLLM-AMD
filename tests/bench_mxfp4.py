# SPDX-License-Identifier: Apache-2.0
"""Sweep the MXFP4 MoE decode launch shape (mx_set_config) at DeepSeek-V4.1 per-rank shapes. GPU: window."""
import itertools
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mxfp4 as T  # noqa: E402
from vllm_strix import _C  # noqa: E402

GU = [(4, 4), (8, 2), (8, 4), (8, 8), (16, 2), (16, 4)]
DN = [(4, 2), (4, 4), (8, 2), (8, 4), (16, 2), (16, 4), (32, 2)]
WAVES = [0, 8]


def main():
    gen = torch.Generator().manual_seed(1)
    H, E, K = 5120, 384, 6
    res = {}
    for I in (1056, 1248):
        w13, s13, w2, s2 = (t.to("cuda") for t in T.make(E, I, H, gen))
        x = torch.randn(1, H, device="cuda").bfloat16()
        tw = torch.rand(1, K, device="cuda")
        ids = [torch.randperm(E, generator=gen)[:K].int().view(1, K).cuda() for _ in range(64)]
        per_call = K * (2 * I * H // 2 + 2 * I * H // 32 + H * I // 2 + H * I // 32)
        base = None
        for gu, dn, wv in itertools.product(GU, DN, WAVES):
            _C.mx_set_config(gu[0], gu[1], dn[0], dn[1], wv)
            out = T.run(x, ids[0], tw, w13, s13, w2, s2, I, H, 10.0, 2)
            if base is None:
                base = out.clone()
            assert torch.allclose(out, base, rtol=1e-4, atol=1e-3), (gu, dn, wv)
            for _ in range(3):
                T.run(x, ids[0], tw, w13, s13, w2, s2, I, H, 10.0, 1)
            torch.cuda.synchronize()
            n = 150
            t0 = time.perf_counter()
            for i in range(n):
                T.run(x, ids[i % 64], tw, w13, s13, w2, s2, I, H, 10.0, 1)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n
            res.setdefault((gu, dn, wv), {})[I] = dt
        del w13, s13, w2, s2
        torch.cuda.empty_cache()
    rows = sorted(res.items(), key=lambda kv: kv[1][1248])
    for (gu, dn, wv), d in rows[:12]:
        print(f"gu{gu} dn{dn} waves{wv or 'K'}: I1056 {d[1056]*1e6:.0f} us  I1248 {d[1248]*1e6:.0f} us")
    d0 = res[((8, 4), (8, 4), 8)]
    print(f"old default gu(8,4) dn(8,4) waves8: {d0[1056]*1e6:.0f} / {d0[1248]*1e6:.0f} us")


if __name__ == "__main__":
    main()
