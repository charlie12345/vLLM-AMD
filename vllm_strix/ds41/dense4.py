# SPDX-License-Identifier: Apache-2.0
"""Opt-in 4-bit dense weights for DeepSeek-V4.1 on gfx1151 (VLLM_STRIX_DS41_DENSE4=1). LOSSY.

The MXFP8 dense projections (wq_a, wq_b, wkv, wo_a, wo_b, shared expert) are ~6.5 GB of the ~7.5 GB each rank
streams per decode token. With this switch they are requantised at load, from the FP8 weights and their E8M0
32x32 block scales, to asymmetric INT4 with one bf16 scale and one integer zero point per 128 input columns
(~4.19 bits per weight), and served by strix::w4_linear (the W4A16 GEMV / dequant+GEMM kernels).

Each group's range is chosen by a small clipping search (shrink the [min, max] range by up to 20%, keep the
lowest squared error), i.e. round-to-nearest without calibration data. The routed experts stay MXFP4 as
released. Gate this on a KLD comparison against the FP8 weights (tests/kld_client.py).

VLLM_STRIX_DS41_DENSE4: 0 off (default); 1 target model dense layers; all = also the DSpark drafter (mtp.*).
VLLM_STRIX_DS41_DENSE4_SKIP: comma-separated substrings of layer prefixes to keep in FP8 (e.g. "wq_a,wkv").
"""
from __future__ import annotations

import os

import torch

GROUP = 128
_SHRINK = (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.80)


def mode() -> str:
    return os.environ.get("VLLM_STRIX_DS41_DENSE4", "0")


def wanted(prefix: str, K: int) -> bool:
    m = mode()
    if m == "0" or K % GROUP != 0:
        return False
    if m != "all" and (prefix.startswith("mtp.") or ".mtp." in prefix or "mtp" in prefix.split(".")[:2]):
        return False
    skip = [s for s in os.environ.get("VLLM_STRIX_DS41_DENSE4_SKIP", "").split(",") if s]
    return not any(s in prefix for s in skip)


def fp8_block_to_f32(w: torch.Tensor, s: torch.Tensor, bn: int, rows: slice) -> torch.Tensor:
    """FP8 rows [rows] with f32 block scales s [N/bn][K/32] -> f32 [n][K]."""
    wr = w[rows].float()
    n, K = wr.shape
    sr = s[rows.start // bn:(rows.stop + bn - 1) // bn] if bn > 1 else s[rows]
    sx = sr.repeat_interleave(bn, dim=0)[:n] if bn > 1 else sr
    return wr * sx.repeat_interleave(32, dim=1)


@torch.no_grad()
def quantize_rows(W: torch.Tensor):
    """f32 [n][K] -> (uint8 [n][K/2] nibbles (low = even k), uint8 zeros [n][K/G], f32 scales [n][K/G])."""
    n, K = W.shape
    g = W.view(n, K // GROUP, GROUP)
    lo0, hi0 = g.amin(-1), g.amax(-1)
    best_err = torch.full(lo0.shape, float("inf"), device=W.device)
    best_s = torch.ones_like(lo0)
    best_z = torch.zeros_like(lo0)
    for f in _SHRINK:
        lo, hi = lo0 * f, hi0 * f
        s = ((hi - lo) / 15.0).clamp_min(1e-12)
        s = s.bfloat16().float()  # the kernel reads bf16 scales
        z = torch.round(-lo / s).clamp(0, 15)
        q = torch.clamp(torch.round(g / s.unsqueeze(-1)) + z.unsqueeze(-1), 0, 15)
        err = ((q - z.unsqueeze(-1)) * s.unsqueeze(-1) - g).square().sum(-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
        best_z = torch.where(better, z, best_z)
    q = torch.clamp(torch.round(g / best_s.unsqueeze(-1)) + best_z.unsqueeze(-1), 0, 15).to(torch.uint8).view(n, K)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return packed, best_z.to(torch.uint8).contiguous(), best_s.contiguous()


@torch.no_grad()
def requantize(w: torch.Tensor, s: torch.Tensor, bn: int, chunk_rows: int = 2048):
    """FP8 weight [N][K] + f32 block scales -> (w4 uint8 [N][K/2], zeros uint8 [N][K/G], scales bf16 [N][K/G])."""
    N, K = w.shape
    step = max(bn, (chunk_rows // bn) * bn) if bn > 1 else chunk_rows
    pw, pz, ps = [], [], []
    for r0 in range(0, N, step):
        W = fp8_block_to_f32(w, s, bn, slice(r0, min(N, r0 + step)))
        a, b, c = quantize_rows(W)
        pw.append(a)
        pz.append(b)
        ps.append(c)
    return torch.cat(pw), torch.cat(pz), torch.cat(ps).bfloat16()
