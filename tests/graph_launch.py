# SPDX-License-Identifier: Apache-2.0
"""Per-kernel cost of a replayed CUDA/HIP graph of small dependent kernels (decode-like chain):
1000 kernels on 16 KiB tensors, captured once, replayed 50 times. Prints us per kernel."""
import time

import torch

x = torch.zeros(8192, device="cuda", dtype=torch.float16)
y = torch.zeros_like(x)
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    for _ in range(3):
        y.add_(x)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for i in range(500):
            y.add_(x)
            x.mul_(1.0)
for _ in range(5):
    g.replay()
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(50):
    g.replay()
torch.cuda.synchronize()
print(f"{(time.perf_counter() - t) / 50 / 1000 * 1e6:.2f} us per kernel")
