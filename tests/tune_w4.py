# SPDX-License-Identifier: Apache-2.0
"""Sweep single-token W4 GEMV variants (lanes per row, loads in flight, non-temporal) against a
pure streaming-read roofline. Weights rotate through >=256 MiB so the MALL serves nothing."""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401
from vllm_strix import _C  # noqa: E402

dev = "cuda"
VARIANTS = [840, 841, 880, 881, 1640, 1641, 1680, 1681, 3220, 3221, 3240, 3241, 440, 480, 820, 1620]


def timeit(fns, it=300):
    for i in range(20):
        fns[i % len(fns)]()
    torch.cuda.synchronize()
    a = time.perf_counter()
    for i in range(it):
        fns[i % len(fns)]()
    torch.cuda.synchronize()
    return (time.perf_counter() - a) / it * 1e6


def main():
    s = torch.cuda.current_stream().cuda_stream
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    print("roofline: streaming read of 64 MiB buffers (rotating 8)")
    bufs = [torch.empty(64 << 20, dtype=torch.uint8, device=dev).random_(0, 255) for _ in range(8)]
    for blocks in (80, 160, 320, 640, 1280, 2560):
        for nt in (False, True):
            us = timeit([lambda b=b: _C.read_bw(b.data_ptr(), b.numel(), sink.data_ptr(), blocks, nt, s) for b in bufs], 100)
            print(f"  blocks {blocks:5d} nt={int(nt)}: {(64 << 20) / us / 1e3:6.1f} GB/s")
    del bufs
    for (N, K) in ((4608, 4096), (4096, 4096), (12288, 4096), (1536, 4096), (4096, 1536)):
        G = 128
        nbytes = N * K // 2 + N * (K // G) * 3
        copies = max(2, (256 << 20) // nbytes + 1)
        ws = []
        for _ in range(copies):
            w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
            sc = (torch.rand(N, K // G, device=dev) * 0.01).half()
            z = torch.randint(0, 16, (N, K // G), dtype=torch.uint8, device=dev)
            ws.append((w, sc, z))
        x = torch.randn(1, K, device=dev).half()
        out = torch.empty(N, dtype=torch.half, device=dev)
        ref = torch.ops.strix.w4_linear(x, ws[0][0], ws[0][1], ws[0][2], 2, G, None)
        res = []
        for v in VARIANTS:
            _C.w4_tune(v, x.data_ptr(), ws[0][0].data_ptr(), ws[0][1].data_ptr(), ws[0][2].data_ptr(), out.data_ptr(), N, K, G, s)
            torch.cuda.synchronize()
            ok = torch.allclose(out.float(), ref.float().flatten(), rtol=1e-2, atol=1e-2)
            us = timeit([lambda w=w: _C.w4_tune(v, x.data_ptr(), w[0].data_ptr(), w[1].data_ptr(), w[2].data_ptr(),
                                                    out.data_ptr(), N, K, G, s) for w in ws])
            res.append((us, v, ok))
        cur = timeit([lambda w=w: torch.ops.strix.w4_linear(x, w[0], w[1], w[2], 2, G, None) for w in ws])
        res.sort()
        print(f"\n{N}x{K} ({nbytes / 1e6:.1f} MB): current kernel {cur:.1f} us = {nbytes / cur / 1e3:.0f} GB/s")
        for us, v, ok in res[:6]:
            print(f"  variant {v:5d} (LPR {v // 100}, inflight {(v // 10) % 10}, nt {v % 10}): {us:7.1f} us "
                  f"{nbytes / us / 1e3:6.0f} GB/s {'ok' if ok else 'MISMATCH'}")
        # dense fp16 reference: torch matmul on an fp16 matrix of the same bytes
        wf = [torch.randn(N, K // 4, device=dev).half() for _ in range(max(2, (256 << 20) // (N * K // 2) + 1))]
        xf = torch.randn(1, K // 4, device=dev).half()
        usf = timeit([lambda w=w: torch.nn.functional.linear(xf, w) for w in wf])
        print(f"  fp16 F.linear with the same weight bytes ({N}x{K // 4}): {usf:.1f} us = {N * K // 2 / usf / 1e3:.0f} GB/s")
        del ws, wf


if __name__ == "__main__":
    main()
