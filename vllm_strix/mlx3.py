# SPDX-License-Identifier: Apache-2.0
"""MLX 3-bit (affine, group 64) expert weights -> NK3 planes + 16-bit scale/bias, for csrc/kernels/w3.hip
(bias mode) and moe_wmma bfmt 4.

MLX layout (verified 2026-11-25 against the AWQ int4 checkpoint of the same model, corr 0.966):
experts stacked per projection, weight [E, N, K*3/32] uint32, each row a little-endian bitstream with
code j at bits 3j..3j+2; scales / biases [E, N, K/64] bf16; w = scale * code + bias."""
from __future__ import annotations

import torch

from vllm_strix.w3pack import pack_nk3


def mlx_codes(words: torch.Tensor, K: int) -> torch.Tensor:
    """words: [..., K*3/32] uint32 (any int32 view) -> codes [..., K] uint8 (0..7). Works on GPU."""
    lead = words.shape[:-1]
    b = words.contiguous().view(torch.uint8).reshape(*lead, K * 3 // 8)  # little-endian bytes
    b = b.reshape(*lead, K // 8, 3).to(torch.int32)                       # 8 codes per 3 bytes
    v = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)                  # 24-bit chunk
    sh = torch.arange(8, device=words.device, dtype=torch.int32) * 3
    return ((v[..., None] >> sh) & 7).reshape(*lead, K).to(torch.uint8)


def mlx_to_nk3(words, scales, biases, K: int, dtype):
    """Returns (lo, hi, s, b): NK3 planes and per-group scale / bias in `dtype`."""
    lo, hi = pack_nk3(mlx_codes(words, K))
    return lo, hi, scales.to(dtype).contiguous(), biases.to(dtype).contiguous()
