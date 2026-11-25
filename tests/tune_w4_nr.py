# SPDX-License-Identifier: Apache-2.0
"""Single-token dense W4 GEMV: rows per lane group (NR 1/2/4) on the Qwen3-235B TP=2 shapes, f16,
AWQ zero points (zmode 2), weights rotated past the MALL. Checks NR outputs against NR=1."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401

dev = "cuda"
G = 128


def make(N, K):
    return (torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev),
            (torch.rand(N, K // G, device=dev) * 0.02 + 0.001).half(),
            torch.randint(0, 16, (N, K // G), dtype=torch.uint8, device=dev))


def t(fns, it=400):
    for f in fns[:10]:
        f()
    torch.cuda.synchronize()
    a = time.perf_counter()
    for i in range(it):
        fns[i % len(fns)]()
    torch.cuda.synchronize()
    return (time.perf_counter() - a) / it * 1e6


def main():
    for N, K in ((4608, 4096), (4096, 4096), (128, 4096), (1536, 4096)):
        nbytes = N * K // 2 + N * (K // G) * 3
        ws = [make(N, K) for _ in range(max(2, (256 << 20) // nbytes + 1))]
        x = torch.randn(1, K, device=dev).half()
        call = lambda w: torch.ops.strix.w4_linear(x, w[0], w[1], w[2], 2, G, None)  # noqa: E731
        os.environ["VLLM_STRIX_W4_NR_DYN"] = "1"
        ref = call(ws[0]).float()
        line = f"{N:5d}x{K}:"
        for nr in (1, 2, 4):
            os.environ["VLLM_STRIX_W4_NR_DYN"] = str(nr)
            err = (call(ws[0]).float() - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
            us = t([lambda w=w: call(w) for w in ws])
            line += f"  NR{nr} {us:6.1f} us {nbytes / us / 1e3:5.0f} GB/s{'' if err < 1e-3 else ' BAD'}"
        print(line, flush=True)
    os.environ.pop("VLLM_STRIX_W4_NR_DYN")


if __name__ == "__main__":
    main()
