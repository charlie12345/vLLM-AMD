# SPDX-License-Identifier: Apache-2.0
import torch
from torch.profiler import profile, ProfilerActivity
import vllm_strix.ops  # noqa: F401
torch.manual_seed(0)
H, T = 5120, 4000
fn = (torch.randn(24, 4 * H, device="cuda") * 0.02).float(); sc = torch.tensor([0.9, 1.1, 0.7], device="cuda"); base = torch.randn(24, device="cuda")
w = torch.ones(H, device="cuda").bfloat16(); res = torch.randn(T, 4, H, device="cuda").bfloat16(); sub = torch.randn(T, H, device="cuda").bfloat16()
pp = torch.rand(T, 4, 1, device="cuda"); cp = torch.softmax(torch.randn(T, 4, 4, device="cuda"), -1); pm = torch.rand(T, 4, device="cuda")
f = lambda: torch.ops.strix.mhc_seam(res, sub, pp, cp, fn, pm, sc, base, w, 1e-20, 1e-6, 1e-6, 2.0, 1e-20, 20, True)
for _ in range(3): f()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(5): f()
    torch.cuda.synchronize()
for e in p.key_averages():
    if e.device_time_total > 0: print(round(e.device_time_total / 5 / 1000, 2), "ms/call", e.key[:140])
