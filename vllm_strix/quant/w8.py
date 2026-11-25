# SPDX-License-Identifier: Apache-2.0
"""FP8 (per-tensor, per-channel, 128x128 block) and INT8 (channelwise) linear kernels for
gfx1151, registered at the front of vLLM's ROCm kernel lists so Fp8LinearMethod,
compressed-tensors and friends pick them up without any config override.

Decode (<= VLLM_STRIX_W8_GEMV_MAX_M tokens) streams the 8-bit weights through
torch.ops.strix.w8_linear's GEMV (exact in-register widening, v_dot2 with f32 accumulation);
larger batches dequantise to 16-bit and use hipBLASLt. Activations stay 16-bit: W8A8 checkpoints
run as W8A16, which is more precise than per-token activation quantisation."""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import Fp8BlockScaledMMLinearKernel
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    Int8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import convert_to_channelwise

import vllm_strix.ops  # noqa: F401  (registers torch.ops.strix.*)

logger = init_logger("vllm.strix.w8")


def _supported() -> tuple[bool, str | None]:
    from vllm_strix.platform import _has_gfx1151

    if os.environ.get("VLLM_STRIX_W8", "1") == "0":
        return False, "disabled by VLLM_STRIX_W8=0"
    return (True, None) if _has_gfx1151() else (False, "not a gfx1151 device")


def _nk_weight(layer, w: torch.Tensor) -> torch.Tensor:
    """Return the weight as a contiguous [N, K] tensor (vLLM may hold a transposed (K, N) view)."""
    K = getattr(layer, "input_size_per_partition", None)
    if w.dim() == 2 and K is not None and w.shape[0] == K and w.shape[1] != K:
        w = w.t()
    elif w.dim() == 2 and K is not None and w.shape[1] != K and w.shape[0] != K:
        raise ValueError(f"strix w8: cannot place weight {tuple(w.shape)} with K={K}")
    return w if w.is_contiguous() else w.contiguous()


def _per_channel_scale(layer, s: torch.Tensor, N: int) -> tuple[torch.Tensor, int]:
    s = s.detach().float().reshape(-1)
    if s.numel() == 1:
        return s.contiguous(), 0
    if s.numel() != N:
        s = convert_to_channelwise(s, layer.logical_widths).float().reshape(-1)
    assert s.numel() == N, f"strix w8: scale has {s.numel()} entries for N={N}"
    return s.contiguous(), 1


class StrixFp8Kernel(FP8ScaledMMLinearKernel):
    @classmethod
    def is_supported(cls, compute_capability: int | None = None):
        return _supported()

    @classmethod
    def can_implement(cls, c):
        if c.weight_quant_key.scale.group_shape.is_per_group():
            return False, "block scales go to StrixFp8BlockKernel"
        if c.input_dtype not in (torch.float16, torch.bfloat16):
            return False, f"activation dtype {c.input_dtype}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = _nk_weight(layer, layer.weight.data)
        s, smode = _per_channel_scale(layer, layer.weight_scale, w.shape[0])
        layer.strix_w = w
        layer.strix_s = s
        layer.strix_smode = smode

    def apply_weights(self, layer, x, bias=None):
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w8_linear(x, layer.strix_w, 0, layer.strix_s, layer.strix_smode, 1, 1, bias)


class StrixFp8BlockKernel(Fp8BlockScaledMMLinearKernel):
    @classmethod
    def is_supported(cls, compute_capability: int | None = None):
        return _supported()

    @classmethod
    def can_implement(cls, config):
        gs = config.weight_quant_key.scale.group_shape
        bn, bk = int(gs[0]), int(gs[1])
        if bn <= 0 or bk <= 0 or bk % 16 != 0:
            return False, f"weight block {bn}x{bk}"
        if config.input_dtype not in (torch.float16, torch.bfloat16):
            return False, f"activation dtype {config.input_dtype}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module):
        super().process_weights_after_loading(layer)
        p = self._get_layer_params(layer)
        layer.strix_s = p.block_scale.detach().float().contiguous()

    def apply_weights(self, layer, x, bias=None, **kwargs):
        w = self._get_layer_params(layer).weight
        bn, bk = int(self.weight_group_shape[0]), int(self.weight_group_shape[1])
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w8_linear(x, w, 0, layer.strix_s, 2, bn, bk, bias)

    def apply_block_scaled_mm(self, A, B, As, Bs):  # not used: apply_weights handles everything
        raise NotImplementedError


class StrixInt8Kernel(Int8ScaledMMLinearKernel):
    @classmethod
    def is_supported(cls, compute_capability: int | None = None):
        return _supported()

    @classmethod
    def can_implement(cls, c):
        return True, None  # activations are served at 16 bit: static/dynamic/asymmetric all work

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_name, s_name = self.layer_param_names[0], self.layer_param_names[1]
        w = _nk_weight(layer, getattr(layer, w_name).data)
        s, smode = _per_channel_scale(layer, getattr(layer, s_name), w.shape[0])
        layer.strix_w = w
        layer.strix_s = s
        layer.strix_smode = smode

    def apply_weights(self, layer, x, bias=None):
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w8_linear(x, layer.strix_w, 1, layer.strix_s, layer.strix_smode, 1, 1, bias)


def register() -> None:
    """Put the strix kernels first in vLLM's ROCm kernel lists."""
    import vllm.model_executor.kernels.linear as kl
    from vllm.platforms import PlatformEnum

    for table, cls in ((kl._POSSIBLE_FP8_KERNELS, StrixFp8Kernel), (kl._POSSIBLE_FP8_BLOCK_KERNELS, StrixFp8BlockKernel),
                       (kl._POSSIBLE_INT8_KERNELS, StrixInt8Kernel)):
        lst = table.setdefault(PlatformEnum.ROCM, [])
        if cls not in lst:
            lst.insert(0, cls)
