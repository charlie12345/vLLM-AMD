# SPDX-License-Identifier: Apache-2.0
"""w8_gemv (FP8 E4M3, 32x32 block scales) bandwidth at decode/verify row counts M = 1..8, for one _C build.
Usage: python tests/bench_w8_mt.py /path/to/_C.so [out.pt]  (writes outputs for a cross-build equality check)"""
import importlib.util
import sys
import time

import torch

spec = importlib.util.spec_from_file_location("_C", sys.argv[1])
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
torch.manual_seed(0)
dev = "cuda"
stream = torch.cuda.current_stream().cuda_stream
shapes = {"wq_b": (16384, 1280), "wo_b": (5120, 8192), "wo_a_grp": (1024, 4096), "engram_wkv": (12800, 6144),
          "shared_gu": (2304, 5120), "wq_a": (1280, 5120)}
PAD = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # bytes of row padding for K % 2048 == 0 (needs the ldw build)
outs = {}
for name, (N, K) in shapes.items():
    pad = PAD if K % 2048 == 0 else 0
    w = (torch.randn(N, K + pad, device=dev) * 0.5).to(torch.float8_e4m3fn)[:, :K]
    sc = torch.rand(N // 32, K // 32, device=dev) * 0.01 + 0.001
    for M in (1, 2, 4, 5, 6, 8):
        x = torch.randn(M, K, device=dev).bfloat16()
        out = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
        args = (x.data_ptr(), x.stride(0), w.data_ptr(), 0, sc.data_ptr(), 2, 32, 32, 0, out.data_ptr(), N, M, N, K, True,
                stream) + ((w.stride(0),) if PAD else ())
        C.w8_gemv(*args)
        torch.cuda.synchronize()
        n = 200
        t0 = time.perf_counter()
        for _ in range(n):
            C.w8_gemv(*args)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        outs[(name, M)] = out.cpu()
        print(f"{name:10s} pad={pad:3d} N={N:5d} K={K:5d} M={M}: {dt * 1e6:7.1f} us  {N * K / dt / 1e9:6.1f} GB/s", flush=True)
if len(sys.argv) > 2:
    torch.save(outs, sys.argv[2])
