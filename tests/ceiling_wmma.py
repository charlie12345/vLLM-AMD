# SPDX-License-Identifier: Apache-2.0
"""Where does the WMMA MoE kernel top out? Dense case (1 expert, all rows valid) vs hipBLASLt on
the same shapes, per tile config and per format."""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vllm_strix import _C  # noqa: E402

dev = "cuda"


def t(fn, it=10):
    fn()
    torch.cuda.synchronize()
    a = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - a) / it * 1e6


def main():
    s = torch.cuda.current_stream().cuda_stream
    for (M, N, K) in ((8192, 1536, 4096), (8192, 4096, 768), (4096, 4096, 4096)):
        flops = 2 * M * N * K
        a16 = torch.randn(M, K, device=dev).half()
        b16 = torch.randn(N, K, device=dev).half()
        us = t(lambda: torch.nn.functional.linear(a16, b16))
        print(f"\nM{M} N{N} K{K}: hipBLASLt f16 {us / 1e3:.2f} ms = {flops / us / 1e6:.1f} TFLOP/s")
        ab = a16.bfloat16()
        bb = b16.bfloat16()
        us = t(lambda: torch.nn.functional.linear(ab, bb))
        print(f"  hipBLASLt bf16 {us / 1e3:.2f} ms = {flops / us / 1e6:.1f} TFLOP/s")
        for cfg in (0, 3, 6, 7, 8):
            bm = _C.moe_wmma_bm(cfg)
            sid = torch.arange(M, device=dev, dtype=torch.int32)
            eid = torch.zeros(M // bm, device=dev, dtype=torch.int32)
            ntp = torch.tensor([M], device=dev, dtype=torch.int32)
            out = torch.empty(M, N, device=dev, dtype=torch.half)
            for fmt in (0, 1):
                if fmt == 0:
                    w = torch.randint(0, 256, (1, N, K // 2), dtype=torch.uint8, device=dev)
                    sc = (torch.rand(1, N, K // 128, device=dev) * 0.01).half()
                else:
                    w = torch.randint(0, 256, (1, N, K), dtype=torch.uint8, device=dev)
                    sc = torch.rand(1, N // 128, K // 128, device=dev) * 0.01
                for bf in (False, True):
                    x = a16 if not bf else ab
                    o = out if not bf else out.bfloat16()
                    us = t(lambda: _C.moe_wmma(x.data_ptr(), K, sid.data_ptr(), eid.data_ptr(), ntp.data_ptr(), M // bm,
                                               M, 1, w.data_ptr(), sc.data_ptr(), 0, fmt, 0, 128, 128, 128, 0,
                                               o.data_ptr(), N, N, K, bf, cfg, s))
                    print(f"  strix cfg{cfg} fmt{fmt} {'bf16' if bf else 'f16 '}: {us / 1e3:6.2f} ms = {flops / us / 1e6:5.1f} TFLOP/s")


if __name__ == "__main__":
    main()
