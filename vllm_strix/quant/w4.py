# SPDX-License-Identifier: Apache-2.0
"""W4A16 (AWQ / GPTQ) on gfx1151 with the vllm-strix decode kernels.

Dense layers: AWQ weights are repacked once at load into the N-major "NK4" layout
(uint8 [N][K/2], scales [N][K/G], one zero byte per group) and served by
torch.ops.strix.w4_linear: a fused-dequant GEMV for decode, dequant + hipBLASLt for prefill.
vLLM's stock AWQ path on ROCm dequantises the whole matrix on every call instead.

MoE layers keep vLLM's MoeWNA16 layout (already N-major), so the Triton kernel still serves
prefill and only small batches switch to torch.ops.strix.moe_w4 (gate_up + SiLU fused, down
projection fused with the top-k weighted sum).
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig, BaseAWQLinearMethod
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Method

import vllm_strix.ops  # noqa: F401  (registers torch.ops.strix.*)

logger = init_logger("vllm.strix." + __name__.rsplit(".", 1)[-1])

_AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _enabled() -> bool:
    return os.environ.get("VLLM_STRIX_QUANT", "1") != "0"


def _unpack_awq(packed: torch.Tensor) -> torch.Tensor:
    """AWQ int32 [R, C/8] (AWQ nibble order) -> uint8 [R, C] values 0..15."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    order = torch.tensor(_AWQ_REVERSE_ORDER, dtype=torch.long, device=packed.device)
    v = (packed.unsqueeze(-1) >> shifts) & 0xF
    return v[:, :, order].reshape(packed.shape[0], -1).to(torch.uint8)


def awq_to_nk4(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor):
    """qweight [K, N/8], qzeros [K/G, N/8] (int32, AWQ order), scales [K/G, N]
    -> w uint8 [N, K/2], zeros uint8 [N, K/G], scales [N, K/G]."""
    K = qweight.shape[0]
    rows = []
    step = 4096  # bound the int32 temporaries
    for k0 in range(0, K, step):
        rows.append(_unpack_awq(qweight[k0 : k0 + step]))
    q = torch.cat(rows, dim=0).t().contiguous()  # [N, K]
    w = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    z = _unpack_awq(qzeros).t().contiguous()
    s = scales.t().contiguous()
    return w, z, s


class StrixAWQLinearMethod(BaseAWQLinearMethod):
    """AWQ checkpoint parameters (inherited create_weights), NK4 at run time."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w, z, s = awq_to_nk4(layer.qweight.data, layer.qzeros.data, layer.scales.data)
        K = layer.qweight.shape[0]
        layer.strix_group = K // s.shape[1]
        del layer.qweight, layer.qzeros, layer.scales
        layer.register_parameter("strix_w", torch.nn.Parameter(w, requires_grad=False))
        layer.register_parameter("strix_z", torch.nn.Parameter(z, requires_grad=False))
        layer.register_parameter("strix_s", torch.nn.Parameter(s, requires_grad=False))

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        s = layer.strix_s
        if s.dtype != x.dtype:  # checkpoint scales are f16; keep them in the activation dtype
            s = s.to(x.dtype)
            layer.strix_s.data = s
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w4_linear(x, layer.strix_w, s, layer.strix_z, 2, layer.strix_group, bias)


def _layer_fits(input_size_per_partition: int, group_size: int) -> bool:
    g = input_size_per_partition if group_size == -1 else group_size
    return input_size_per_partition % 32 == 0 and g % 32 == 0 and input_size_per_partition % g == 0


class StrixMoeWNA16Method(MoeWNA16Method):
    """MoeWNA16 (Triton) for prefill, strix decode kernel for small batches."""

    def _fast_ok(self, layer, x: torch.Tensor, shared_experts) -> bool:
        if shared_experts is not None:
            return False
        qc = self.quant_config
        if qc.weight_bits != 4 or getattr(layer, "apply_router_weight_on_input", False):
            return False
        if getattr(layer, "w13_bias", None) is not None or getattr(layer, "w2_bias", None) is not None:
            return False
        act = str(getattr(layer.activation, "value", layer.activation)).lower()
        if act != "silu":
            return False
        if layer.w13_qweight.dtype != torch.uint8 or x.dtype not in (torch.float16, torch.bfloat16):
            return False
        if layer.w13_scales.dtype != x.dtype:
            return False
        H = x.shape[1]
        I = layer.w2_qweight.shape[2] * 2
        g = qc.group_size
        return _layer_fits(H, g) and _layer_fits(I, g)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if not self._fast_ok(layer, x, shared_experts):
            return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        has_zp = self.quant_config.has_zp
        if x.shape[0] > vllm_strix.ops.MOE_MAX_T:
            if not vllm_strix.ops.MOE_WMMA:
                return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
            # prefill: grouped WMMA GEMM with in-register dequant (csrc/kernels/moe_wmma.hip)
            return torch.ops.strix.moe_wmma(
                x, topk_weights, topk_ids, layer.w13_qweight, layer.w13_scales,
                layer.w13_qzeros if has_zp else None, layer.w2_qweight, layer.w2_scales,
                layer.w2_qzeros if has_zp else None, layer.expert_map, layer.global_num_experts, 0,
                1 if has_zp else 0, self.quant_config.group_size, 128, 128, -1)
        return torch.ops.strix.moe_w4(
            x,
            topk_weights,
            topk_ids,
            layer.w13_qweight,
            layer.w13_scales,
            layer.w13_qzeros if has_zp else None,
            layer.w2_qweight,
            layer.w2_scales,
            layer.w2_qzeros if has_zp else None,
            layer.expert_map,
            1 if has_zp else 0,
            self.quant_config.group_size,
            0,
        )


def _upgrade_moe(method):
    if type(method) is MoeWNA16Method:
        method.__class__ = StrixMoeWNA16Method
    return method


@register_quantization_config("strix_awq")
class StrixAWQConfig(AutoAWQConfig):
    @classmethod
    def get_name(cls):
        return "strix_awq"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if not _enabled():
            return None
        method = str(hf_quant_cfg.get("quant_method", "")).lower()
        bits = hf_quant_cfg.get("bits", hf_quant_cfg.get("w_bit", 4))
        if method == "awq" and bits == 4 and user_quant in (None, "awq", "auto_awq", "strix_awq"):
            return "strix_awq"
        return None

    def get_quant_method(self, layer, prefix):
        from vllm_strix.quant.w8 import maybe_lm_head

        method = maybe_lm_head(layer, super().get_quant_method(layer, prefix))
        if isinstance(layer, LinearBase) and type(method).__name__ == "AutoAWQLinearMethod":
            k = getattr(layer, "input_size_per_partition", None)
            if k is None or _layer_fits(k, self.group_size):
                return StrixAWQLinearMethod(self)
            logger.warning_once("strix_awq: %s has an unsupported shape; stock AWQ kernel", prefix)
            return method
        return _upgrade_moe(method)


@register_quantization_config("strix_gptq")
class StrixGPTQConfig(AutoGPTQConfig):
    """GPTQ: dense layers keep vLLM's RDNA hybrid kernel; MoE gets the strix decode path."""

    @classmethod
    def get_name(cls):
        return "strix_gptq"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if not _enabled():
            return None
        method = str(hf_quant_cfg.get("quant_method", "")).lower()
        if method == "gptq" and hf_quant_cfg.get("bits", 4) == 4 and user_quant in (None, "gptq", "auto_gptq", "strix_gptq"):
            return "strix_gptq"
        return None

    def get_quant_method(self, layer, prefix):
        from vllm_strix.quant.w8 import maybe_lm_head

        return _upgrade_moe(maybe_lm_head(layer, super().get_quant_method(layer, prefix)))
