# SPDX-License-Identifier: Apache-2.0
"""NK3 packing (3-bit codes -> low 2-bit plane + high 1-bit plane) for csrc/kernels/w3.hip, and an
int4 -> int3 RTN requantiser for AWQ-style groups (per-group asymmetric, scale + u8 zero)."""
from __future__ import annotations

import torch


def pack_nk3(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q: [..., K] integer codes 0..7 (K % 32 == 0). Returns lo [..., K/4] and hi [..., K/8] uint8."""
    K = q.shape[-1]
    lead = q.shape[:-1]
    q = q.to(torch.int64)
    # lo: per 16 weights one u32; weight 2p -> bits 2p, weight 2p+1 -> bits 16 + 2p
    q16 = (q & 3).reshape(*lead, K // 16, 8, 2)
    sh = torch.arange(8, device=q.device, dtype=torch.int64) * 2
    lo = ((q16[..., 0] << sh) | (q16[..., 1] << (sh + 16))).sum(-1)
    # hi: per 32 weights one u32; weight 2p -> bit p, weight 2p+1 -> bit 16 + p
    q32 = ((q >> 2) & 1).reshape(*lead, K // 32, 16, 2)
    sh2 = torch.arange(16, device=q.device, dtype=torch.int64)
    hi = ((q32[..., 0] << sh2) | (q32[..., 1] << (sh2 + 16))).sum(-1)
    lo = lo.to(torch.int32).contiguous().view(torch.uint8).reshape(*lead, K // 4)
    hi = hi.to(torch.int32).contiguous().view(torch.uint8).reshape(*lead, K // 8)
    return lo, hi


SHRINK = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)


def requant3(w: torch.Tensor, G: int, dtype=torch.float16, shrink=SHRINK):
    """w: [..., K] float weights -> (codes 0..7 uint8, scales [..., K/G], zeros [..., K/G] uint8):
    asymmetric RTN per group of G with a clipping search (the group's min/max range shrunk by each
    factor in `shrink`, lowest squared error kept). Perplexity proxy (Qwen3-4B MLP weights,
    bf16 2.81): plain min/max g128 7.93, g64 5.84; clipped g128 5.64, g64 5.35."""
    K = w.shape[-1]
    wg = w.float().reshape(*w.shape[:-1], K // G, G)
    mn0 = wg.amin(-1)
    mx0 = wg.amax(-1)
    best = None
    for f in shrink:
        mn, mx = mn0 * f, mx0 * f
        s = ((mx - mn) / 7.0).clamp(min=1e-8)
        z = torch.round(-mn / s).clamp(0, 7)
        q = torch.round(wg / s[..., None] + z[..., None]).clamp(0, 7)
        err = ((q - z[..., None]) * s[..., None] - wg).pow(2).sum(-1)
        if best is None:
            best = [q, s, z, err]
        else:
            m = err < best[3]
            best = [torch.where(m[..., None], q, best[0]), torch.where(m, s, best[1]), torch.where(m, z, best[2]),
                    torch.where(m, err, best[3])]
    q, s, z, _ = best
    return (q.reshape(w.shape).to(torch.uint8), s.to(dtype), z.to(torch.uint8))


def dequant3(q: torch.Tensor, s: torch.Tensor, z: torch.Tensor, G: int) -> torch.Tensor:
    K = q.shape[-1]
    qg = q.float().reshape(*q.shape[:-1], K // G, G)
    return ((qg - z.float()[..., None]) * s.float()[..., None]).reshape(q.shape)
