# SPDX-License-Identifier: Apache-2.0
"""W3 bias mode (MLX affine: w = s*q + b): MLX bitstream -> NK3 converter, moe_w3 decode and moe_wmma
bfmt 4 prefill vs a torch reference; f16 and bf16."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401
from vllm_strix import _C  # noqa: E402
from vllm_strix.mlx3 import mlx_codes, mlx_to_nk3  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
G = 64


def mlx_pack(q):
    """codes [..., K] -> MLX words [..., K*3/32] int32 (little-endian 3-bit bitstream)."""
    lead, K = q.shape[:-1], q.shape[-1]
    c = q.to(torch.int32).reshape(*lead, K // 8, 8)
    v = (c << (torch.arange(8, device=q.device, dtype=torch.int32) * 3)).sum(-1)
    b = torch.stack([(v >> s) & 255 for s in (0, 8, 16)], -1).to(torch.uint8).reshape(*lead, K * 3 // 8)
    return b.contiguous().view(torch.int32)


def make(shape, dt):
    q = torch.randint(0, 8, shape, dtype=torch.uint8, device=dev)
    s = (torch.rand(shape[:-1] + (shape[-1] // G,), device=dev) * 0.02 + 0.001).to(torch.bfloat16)
    b = (torch.randn(shape[:-1] + (shape[-1] // G,), device=dev) * 0.03).to(torch.bfloat16)
    words = mlx_pack(q)
    assert torch.equal(mlx_codes(words, shape[-1]), q), "mlx_codes round trip"
    lo, hi, s16, b16 = mlx_to_nk3(words, s, b, shape[-1], dt)
    deq = (q.float().reshape(*shape[:-1], -1, G) * s16.float()[..., None] + b16.float()[..., None]).reshape(shape)
    return lo, hi, s16, b16, deq


def check(name, got, want, tol):
    err = (got.float() - want).abs().max().item() / (want.abs().max().item() + 1e-6)
    ok = err < tol
    print(f"{'OK ' if ok else 'BAD'} {name}: rel err {err:.2e}", flush=True)
    return ok


def main():
    ok = True
    S = torch.cuda.current_stream().cuda_stream
    E, H, I, k = 8, 1024, 768, 4
    for dt in (torch.float16, torch.bfloat16):
        lo13, hi13, s13, b13, W13 = make((E, 2 * I, H), dt)
        lo2, hi2, s2, b2, W2 = make((E, H, I), dt)
        dummy_z = torch.zeros(1, dtype=torch.uint8, device=dev)
        for T in (1, 3, 64):
            x = torch.randn(T, H, device=dev).to(dt)
            ids = torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(T)]).int()
            tw = torch.softmax(torch.randn(T, k, device=dev), -1)
            want = torch.zeros(T, H, device=dev)
            for t in range(T):
                for j in range(k):
                    e = int(ids[t, j])
                    gu = W13[e] @ x[t].float()
                    g, u = gu[:I].to(dt).float(), gu[I:].to(dt).float()
                    a = (g / (1 + torch.exp(-g)) * u).to(dt).float()
                    want[t] += tw[t, j] * (W2[e] @ a)
            tol = 2e-2 if dt == torch.float16 else 5e-2
            if T <= 3:
                inter = torch.empty(T * k, I, dtype=dt, device=dev)
                out = torch.empty(T, H, dtype=dt, device=dev)
                _C.moe_w3(x.data_ptr(), H, ids.data_ptr(), tw.data_ptr(), 0, T, k, lo13.data_ptr(), hi13.data_ptr(),
                          s13.data_ptr(), dummy_z.data_ptr(), lo2.data_ptr(), hi2.data_ptr(), s2.data_ptr(),
                          dummy_z.data_ptr(), inter.data_ptr(), out.data_ptr(), H, I, H, G, dt == torch.bfloat16, S,
                          b13=b13.data_ptr(), b2=b2.data_ptr())
                ok &= check(f"moe_w3 bias {dt} T{T}", out, want, tol)
            got = torch.ops.strix.moe_wmma(x, tw, ids, lo13, s13, None, lo2, s2, None, None, E, 4, 0, G, 128, 128, -1,
                                           hi13, hi2, b13, b2)
            ok &= check(f"moe_wmma bfmt4 {dt} T{T}", got, want, tol)
    print("ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
