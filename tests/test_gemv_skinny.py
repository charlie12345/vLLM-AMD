# SPDX-License-Identifier: Apache-2.0
"""strix::gemv_skinny vs torch (fp32 reference) at DeepSeek-V4.1 decode shapes, plus timing vs torch/hipBLASLt."""
import time

import torch

import vllm_strix.ops  # noqa: F401


def t(fn, n=200):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


torch.manual_seed(0)
for name, N, K, xd, wd in (("hc_fn", 24, 20480, torch.float32, torch.float32), ("router", 384, 5120, torch.bfloat16, torch.float32),
                           ("router_bf16w", 384, 5120, torch.bfloat16, torch.bfloat16)):
    w = torch.randn(N, K, device="cuda").to(wd)
    for M in (1, 2, 6):
        x = torch.randn(M, K, device="cuda").to(xd)
        ref = x.double() @ w.double().t()
        out = torch.ops.strix.gemv_skinny(x, w, False)
        rel = ((out.double() - ref).norm() / ref.norm()).item()
        assert rel < 1e-5, (name, M, rel)
    x = torch.randn(1, K, device="cuda").to(xd)
    ours = t(lambda: torch.ops.strix.gemv_skinny(x, w, False))
    base = t(lambda: x.float() @ w.float().t())
    print(f"{name} {N}x{K}: ok; M=1 strix {ours:.1f} us vs torch {base:.1f} us")
