# SPDX-License-Identifier: Apache-2.0
"""vllm_strix.ds41.dense4: FP8 (32x32 E8M0 blocks) -> INT4 g128 requantisation, served by strix::w4_linear.
Checks the packed layout against the kernel (w4_dequant == our own dequant), GEMV/GEMM vs F.linear on the
dequantised weight, and the requantisation error vs the FP8 source. GPU: window."""
import torch

import vllm_strix.ops  # noqa: F401
from vllm_strix import _C
from vllm_strix.ds41 import dense4

torch.manual_seed(0)
dev = "cuda"
for N, K, bn in ((1280, 5120, 32), (4096, 1280, 32), (5120, 2304, 32), (512, 5120, 1)):
    w = (torch.randn(N, K, device=dev) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
    srows = N // bn if bn > 1 else N
    s = torch.ldexp(torch.ones(srows, K // 32, device=dev), torch.randint(-9, -5, (srows, K // 32), device=dev))
    ref = dense4.fp8_block_to_f32(w, s, bn, slice(0, N))
    w4, z4, s4 = dense4.requantize(w, s, bn)
    deq = torch.empty(N, K, dtype=torch.bfloat16, device=dev)
    _C.w4_dequant(w4.data_ptr(), s4.data_ptr(), z4.data_ptr(), 2, deq.data_ptr(), N, K, 128, True,
                  torch.cuda.current_stream().cuda_stream)
    q = torch.stack([w4 & 15, w4 >> 4], -1).view(N, K).float()
    mine = ((q.view(N, K // 128, 128) - z4.float().unsqueeze(-1)) * s4.float().unsqueeze(-1)).view(N, K)
    layout = (deq.float() - mine.bfloat16().float()).abs().max().item()
    rel = ((mine - ref).norm() / ref.norm()).item()
    for M in (1, 5, 64):
        x = torch.randn(M, K, device=dev).bfloat16()
        out = torch.ops.strix.w4_linear(x, w4, s4, z4, 2, 128, None)
        exp = torch.nn.functional.linear(x.float(), deq.float())
        e = ((out.float() - exp).norm() / exp.norm()).item()
        assert e < 1e-2, (N, K, M, e)
    print(f"N={N} K={K} bn={bn}: layout max diff {layout:.2e}, requant rel err {rel:.4f}, w4_linear vs dequant ok")
    assert layout < 1e-2 and rel < 0.16, (layout, rel)  # Gaussian data: 4-bit g128 RTN ~0.12; KLD is the real gate
print("dense4 ok")
