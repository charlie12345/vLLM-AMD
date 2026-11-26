# SPDX-License-Identifier: Apache-2.0
"""strix::mhc_seam vs vLLM's torch mHC reference (post + delayed pre + RMSNorm) at DeepSeek-V4.1 shapes."""
import time

import torch
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_delayed_torch

import vllm_strix.ops  # noqa: F401


def rmsnorm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


torch.manual_seed(0)
H, eps = 5120, 1e-20
fn = (torch.randn(24, 4 * H, device="cuda") * 0.02).float()
sc = torch.tensor([0.9, 1.1, 0.7], device="cuda")
base = torch.randn(24, device="cuda") * 0.5
w = (1 + 0.1 * torch.randn(H, device="cuda")).bfloat16()
for T in (1, 3, 6, 40, 300, 4000):
    res = torch.randn(T, 4, H, device="cuda").bfloat16()
    sub = torch.randn(T, H, device="cuda").bfloat16()
    post_prev = torch.rand(T, 4, 1, device="cuda") * 2
    comb_prev = torch.softmax(torch.randn(T, 4, 4, device="cuda"), -1)
    pre_mix = torch.sigmoid(torch.randn(T, 4, device="cuda"))
    r_res = mhc_post_torch(sub, res, post_prev, comb_prev)
    r_post, r_comb, r_li, r_pre = mhc_pre_delayed_torch(r_res, fn, sc, base, eps, 1e-6, 1e-6, 2.0, 20, pre_mix=pre_mix)
    r_li = rmsnorm(r_li, w, eps)
    o_res, o_post, o_comb, o_li, o_pre = torch.ops.strix.mhc_seam(res, sub, post_prev, comb_prev, fn, pre_mix, sc, base, w,
                                                                 eps, 1e-6, 1e-6, 2.0, eps, 20, True)
    d = lambda a, b: ((a.float() - b.float()).abs().max().item())  # noqa: E731
    print(f"T={T}: res {d(o_res, r_res):.2e} post {d(o_post.unsqueeze(-1), r_post):.2e} comb {d(o_comb, r_comb):.2e} "
          f"pre {d(o_pre, r_pre):.2e} li {d(o_li, r_li):.2e} (li max {r_li.float().abs().max().item():.1f})")
    assert torch.equal(o_res, r_res) or d(o_res, r_res) < 0.05
    if T == 4000:
        def tm2(f, n=10):
            f(); torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(n): f()
            torch.cuda.synchronize(); return (time.perf_counter() - t0) / n * 1e3
        a = tm2(lambda: torch.ops.strix.mhc_seam(res, sub, post_prev, comb_prev, fn, pre_mix, sc, base, w, eps, 1e-6, 1e-6, 2.0, eps, 20, True))
        b = tm2(lambda: rmsnorm(mhc_pre_delayed_torch(mhc_post_torch(sub, res, post_prev, comb_prev), fn, sc, base, eps, 1e-6, 1e-6, 2.0, 20, pre_mix=pre_mix)[2], w, eps))
        print(f"T=4000 seam: strix {a:.2f} ms vs torch reference {b:.2f} ms")
    m = lambda a, b: ((a.float() - b.float()).abs().mean().item())  # noqa: E731
    print(f"      mean: res {m(o_res, r_res):.2e} post {m(o_post.unsqueeze(-1), r_post):.2e} li {m(o_li, r_li):.2e}; "
          f"res ulp-flips {(o_res != r_res).float().mean().item():.2e}")
    # bf16 rounding-order flips in the post-mixed residual propagate into the O(1) coefficients
    assert d(o_comb, r_comb) < 1e-3 and d(o_pre, r_pre) < 1e-3 and d(o_post.unsqueeze(-1), r_post) < 1e-3
    assert m(o_li, r_li) < 1e-3
res = torch.randn(1, 4, H, device="cuda").bfloat16(); sub = torch.randn(1, H, device="cuda").bfloat16()
pp = torch.rand(1, 4, 1, device="cuda"); cp = torch.softmax(torch.randn(1, 4, 4, device="cuda"), -1); pm = torch.rand(1, 4, device="cuda")


def tm(f, n=300):
    for _ in range(5):
        f()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / n * 1e6


ours = tm(lambda: torch.ops.strix.mhc_seam(res, sub, pp, cp, fn, pm, sc, base, w, eps, 1e-6, 1e-6, 2.0, eps, 20, True))
ref = tm(lambda: rmsnorm(mhc_pre_delayed_torch(mhc_post_torch(sub, res, pp, cp), fn, sc, base, eps, 1e-6, 1e-6, 2.0, 20, pre_mix=pm)[2], w, eps))
print(f"T=1 seam: strix {ours:.1f} us vs torch reference {ref:.1f} us (eager, incl. launches)")

# standalone post (do_mix=False, MHCPostOp): must equal the fused seam's post-mixed residual bit for bit
dummy = torch.empty(0, dtype=torch.float32, device="cuda")
for T in (1, 5, 64, 2048):
    res = torch.randn(T, 4, H, device="cuda").bfloat16(); sub = torch.randn(T, H, device="cuda").bfloat16()
    pp = torch.rand(T, 4, 1, device="cuda") * 2; cp = torch.softmax(torch.randn(T, 4, 4, device="cuda"), -1)
    o_post = torch.ops.strix.mhc_seam(res, sub, pp, cp, dummy, None, dummy, dummy, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0, False)[0]
    o_seam = torch.ops.strix.mhc_seam(res, sub, pp, cp, fn, None, sc, base, w, eps, 1e-6, 1e-6, 2.0, eps, 20, True)[0]
    r = mhc_post_torch(sub, res, pp, cp)
    print(f"post T={T}: equal-to-seam {torch.equal(o_post, o_seam)}, max diff vs torch {(o_post.float() - r.float()).abs().max().item():.2e}")
    assert torch.equal(o_post, o_seam)
    if T == 2048:
        t = tm(lambda: torch.ops.strix.mhc_seam(res, sub, pp, cp, dummy, None, dummy, dummy, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0, False), 50)
        print(f"post T=2048: {t:.0f} us ({(T * H * 2 * 9) / t / 1e3:.0f} GB/s)")
