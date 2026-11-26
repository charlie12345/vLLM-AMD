# SPDX-License-Identifier: Apache-2.0
"""strix::w8_linear with DeepSeek-V4.1 MXFP8 blocks (FP8-E4M3 + E8M0 per 32x32, smode 2 bn=bk=32) vs a torch
reference with unquantised activations; decode GEMV and the dequant+GEMM path. GPU: model-test window."""
import time

import torch

import vllm_strix.ops  # noqa: F401


def ref(x, w, s):
    N, K = w.shape
    wd = (w.float().view(N // 32, 32, K // 32, 32) * s.view(N // 32, 1, K // 32, 1)).view(N, K)
    return x.float() @ wd.t()


def main():
    torch.manual_seed(0)
    for N, K in ((1792, 5120), (16384, 1280), (5120, 4096), (2304, 5120), (5120, 1152)):
        w = (torch.randn(N, K, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        e = torch.randint(118, 124, (N // 32, K // 32), device="cuda", dtype=torch.int32)
        s = torch.ldexp(torch.ones(e.shape, device="cuda"), e - 127)
        for M in (1, 6, 64):
            x = torch.randn(M, K, device="cuda").bfloat16()
            out = torch.ops.strix.w8_linear(x, w, 0, s, 2, 32, 32, None)
            r = ref(x, w, s)
            rel = ((out.float() - r).norm() / r.norm()).item()
            assert rel < 5e-3, (N, K, M, rel)
        x1 = torch.randn(1, K, device="cuda").bfloat16()
        for _ in range(5):
            torch.ops.strix.w8_linear(x1, w, 0, s, 2, 32, 32, None)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            torch.ops.strix.w8_linear(x1, w, 0, s, 2, 32, 32, None)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 200
        print(f"N={N} K={K}: ok (rel<5e-3 at M=1,6,64); M=1 {dt * 1e6:.0f} us, {N * K / dt / 1e9:.0f} GB/s")


if __name__ == "__main__":
    main()
