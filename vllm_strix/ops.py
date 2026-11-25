# SPDX-License-Identifier: Apache-2.0
"""torch custom ops around the native kernels, so torch.compile treats them as opaque calls."""

from __future__ import annotations

import os

import torch
from torch.library import Library

from vllm.utils.torch_utils import direct_register_custom_op

from vllm_strix import _C

strix_lib = Library("strix", "FRAGMENT")

# Up to this many tokens the W4 GEMV streams the weights (several passes past 16 tokens);
# above it the weights are dequantised once and the GEMM goes to hipBLASLt.
GEMV_MAX_M = int(os.environ.get("VLLM_STRIX_W4_GEMV_MAX_M", "16"))
# MoE decode kernel up to this many tokens; larger batches use vLLM's Triton WNA16 path.
MOE_MAX_T = int(os.environ.get("VLLM_STRIX_MOE_MAX_T", "16"))


def _ptr(t: torch.Tensor | None) -> int:
    return 0 if t is None else t.data_ptr()


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


# ------------------------------------------------------------------------------------------
def _w4_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    zmode: int,
    group: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    K = x.shape[-1]
    N = w.shape[0]
    x2 = x.reshape(-1, K)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    bf16 = x.dtype == torch.bfloat16
    if M <= GEMV_MAX_M:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M > 0:
            _C.w4_gemv(x2.data_ptr(), x2.stride(0), w.data_ptr(), scales.data_ptr(), _ptr(zeros), zmode, _ptr(bias),
                       out.data_ptr(), N, M, N, K, group, bf16, _stream())
    else:
        wd = torch.empty((N, K), dtype=x.dtype, device=x.device)
        _C.w4_dequant(w.data_ptr(), scales.data_ptr(), _ptr(zeros), zmode, wd.data_ptr(), N, K, group, bf16, _stream())
        out = torch.nn.functional.linear(x2, wd, bias)
    return out.reshape(x.shape[:-1] + (N,))


def _w4_linear_fake(x, w, scales, zeros, zmode, group, bias):
    return torch.empty(x.shape[:-1] + (w.shape[0],), dtype=x.dtype, device=x.device)


direct_register_custom_op("w4_linear", _w4_linear, fake_impl=_w4_linear_fake, target_lib=strix_lib)


# ------------------------------------------------------------------------------------------
def _moe_w4(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    z13: torch.Tensor | None,
    w2: torch.Tensor,
    s2: torch.Tensor,
    z2: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    zmode: int,
    group: int,
    act: int,
) -> torch.Tensor:
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = w2.shape[2] * 2
    x = x.contiguous()
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    ids = ids.contiguous()
    tw = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    tw = tw.contiguous()
    emap = None
    if expert_map is not None:
        emap = expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32)
    inter = torch.empty((T * top_k, I), dtype=x.dtype, device=x.device)
    out = torch.empty((T, H), dtype=x.dtype, device=x.device)
    if T == 0:
        return out
    _C.moe_w4(x.data_ptr(), x.stride(0), ids.data_ptr(), tw.data_ptr(), _ptr(emap), T, top_k, w13.data_ptr(),
              s13.data_ptr(), _ptr(z13), w2.data_ptr(), s2.data_ptr(), _ptr(z2), zmode, inter.data_ptr(),
              out.data_ptr(), H, I, H, group, act, x.dtype == torch.bfloat16, _stream())
    return out


def _moe_w4_fake(x, topk_weights, topk_ids, w13, s13, z13, w2, s2, z2, expert_map, zmode, group, act):
    return torch.empty_like(x)


direct_register_custom_op("moe_w4", _moe_w4, fake_impl=_moe_w4_fake, target_lib=strix_lib)


# ------------------------------------------------------------------------------------------
W8_GEMV_MAX_M = int(os.environ.get("VLLM_STRIX_W8_GEMV_MAX_M", "16"))


def _w8_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    fmt: int,
    scale: torch.Tensor,
    smode: int,
    bn: int,
    bk: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """y = x @ dequant(w).T (+ bias). w: [N, K] fp8 e4m3fn (fmt 0) or int8 (fmt 1); scale f32
    per-tensor (smode 0), per-channel (1) or [ceil(N/bn), ceil(K/bk)] blocks (2)."""
    K = x.shape[-1]
    N = w.shape[0]
    x2 = x.reshape(-1, K)
    if x2.stride(-1) != 1 or x2.stride(0) % 8 != 0:
        x2 = x2.contiguous()
    M = x2.shape[0]
    bf16 = x.dtype == torch.bfloat16
    if M <= W8_GEMV_MAX_M:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M > 0:
            _C.w8_gemv(x2.data_ptr(), x2.stride(0), w.data_ptr(), fmt, scale.data_ptr(), smode, bn, bk, _ptr(bias),
                       out.data_ptr(), N, M, N, K, bf16, _stream())
    else:
        wd = torch.empty((N, K), dtype=x.dtype, device=x.device)
        _C.w8_dequant(w.data_ptr(), fmt, scale.data_ptr(), smode, bn, bk, wd.data_ptr(), N, K, bf16, _stream())
        out = torch.nn.functional.linear(x2, wd, bias)
    return out.reshape(x.shape[:-1] + (N,))


def _w8_linear_fake(x, w, fmt, scale, smode, bn, bk, bias):
    return torch.empty(x.shape[:-1] + (w.shape[0],), dtype=x.dtype, device=x.device)


direct_register_custom_op("w8_linear", _w8_linear, fake_impl=_w8_linear_fake, target_lib=strix_lib)


# ------------------------------------------------------------------------------------------
def _moe_fp8(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    expert_map: torch.Tensor | None,
    bn: int,
    bk: int,
) -> torch.Tensor:
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = w2.shape[2]
    x = x.contiguous()
    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    tw = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()
    emap = None if expert_map is None else (expert_map if expert_map.dtype == torch.int32 else expert_map.to(torch.int32))
    inter = torch.empty((T * top_k, I), dtype=x.dtype, device=x.device)
    out = torch.empty((T, H), dtype=x.dtype, device=x.device)
    if T == 0:
        return out
    _C.moe_fp8(x.data_ptr(), x.stride(0), ids.data_ptr(), tw.data_ptr(), _ptr(emap), T, top_k, w13.data_ptr(),
               s13.data_ptr(), w2.data_ptr(), s2.data_ptr(), bn, bk, inter.data_ptr(), out.data_ptr(), H, I, H,
               x.dtype == torch.bfloat16, _stream())
    return out


def _moe_fp8_fake(x, topk_weights, topk_ids, w13, s13, w2, s2, expert_map, bn, bk):
    return torch.empty_like(x)


direct_register_custom_op("moe_fp8", _moe_fp8, fake_impl=_moe_fp8_fake, target_lib=strix_lib)
