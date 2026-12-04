# SPDX-License-Identifier: Apache-2.0
"""MLX affine 4-bit (q * scale + bias, group_size=64) zero-copy kernels for gfx1151.

MLX packs 8 unsigned 4-bit codes per little-endian uint32 word (`k0 | (k1<<4) | ... | (k7<<28)`)
with per-group BF16/FP16 `scales` and `biases` (`w = q * scale + bias`).

On little-endian hosts, viewing `uint32 [..., N, K//8]` as `uint8 [..., N, K//2]` is bit-for-bit
identical to `strix::w4_linear` / `strix::moe_w4` (`zmode=3`) and `strix::moe_wmma` (`bfmt=7`) —
zero disk conversion, zero bit repacking, zero requantization loss.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.utils import set_weight_attrs

import vllm_strix.ops  # noqa: F401  (registers torch.ops.strix.*)

logger = init_logger("vllm.strix.quant.mlx4")


def _enabled() -> bool:
    return os.environ.get("VLLM_STRIX_QUANT", "1") != "0"


def dequant_mlx4_to_bf16(
    weight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Dequantize MLX 4-bit affine tensor `[..., N, K//8]` uint32/int32 to BF16 `[..., N, K]`."""
    orig_prefix = weight.shape[:-2]
    N, k8 = weight.shape[-2], weight.shape[-1]
    K = k8 * 8
    w2d = weight.reshape(-1, k8)
    s2d = scales.reshape(-1, K // group_size)
    b2d = biases.reshape(-1, K // group_size)
    M = w2d.shape[0]
    if w2d.is_cuda:
        out = torch.empty((M, K), dtype=torch.bfloat16, device=w2d.device)
        s_bf = s2d.to(torch.bfloat16).contiguous()
        b_bf = b2d.to(torch.bfloat16).contiguous()
        vllm_strix.ops._C.w4_dequant(
            w2d.view(torch.uint8).contiguous().data_ptr(),
            s_bf.data_ptr(),
            b_bf.view(torch.uint8).data_ptr(),
            3,
            out.data_ptr(),
            M,
            K,
            group_size,
            True,
            vllm_strix.ops._stream(),
            K // 2,
        )
        return out.reshape(*orig_prefix, N, K)
    # CPU reference fallback
    w_u8 = w2d.view(torch.uint8)
    lo = (w_u8 & 0xF).to(torch.float32)
    hi = ((w_u8 >> 4) & 0xF).to(torch.float32)
    q = torch.stack([lo, hi], dim=-1).reshape(M, K // group_size, group_size)
    out = (q * s2d.float().unsqueeze(-1) + b2d.float().unsqueeze(-1)).to(torch.bfloat16)
    return out.reshape(*orig_prefix, N, K)


class StrixMlx4LinearMethod(LinearMethodBase):
    """Zero-copy MLX 4-bit affine linear executed via strix::w4_linear (zmode=3)."""

    def __init__(self, quant_config: "StrixMlx4Config") -> None:
        self.quant_config = quant_config
        self.group_size = int(quant_config.group_size)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        G = self.group_size
        N = sum(output_partition_sizes)
        K = input_size_per_partition
        if K % G != 0 or K % 8 != 0:
            raise ValueError(
                f"StrixMlx4LinearMethod requires K divisible by group_size={G} and 8, got K={K}"
            )
        weight = torch.nn.Parameter(
            torch.empty((N, K // 8), dtype=torch.int32), requires_grad=False
        )
        scales = torch.nn.Parameter(
            torch.empty((N, K // G), dtype=params_dtype), requires_grad=False
        )
        biases = torch.nn.Parameter(
            torch.empty((N, K // G), dtype=params_dtype), requires_grad=False
        )
        set_weight_attrs(
            weight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "packed_dim": 1,
                "packed_factor": 8,
                **extra_weight_attrs,
            },
        )
        set_weight_attrs(
            scales,
            {
                "input_dim": 1,
                "output_dim": 0,
                "packed_dim": 1,
                "packed_factor": G,
                **extra_weight_attrs,
            },
        )
        set_weight_attrs(
            biases,
            {
                "input_dim": 1,
                "output_dim": 0,
                "packed_dim": 1,
                "packed_factor": G,
                **extra_weight_attrs,
            },
        )
        layer.register_parameter("weight", weight)
        layer.register_parameter("scales", scales)
        layer.register_parameter("biases", biases)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_u8 = layer.weight.data.view(torch.uint8).contiguous()
        N, rb = w_u8.shape
        if os.environ.get("VLLM_STRIX_W4_PAD", "1") != "0" and rb >= 2048 and rb % 1024 == 0:
            wp = torch.empty((N, rb + 128), dtype=torch.uint8, device=w_u8.device)
            wp[:, :rb].copy_(w_u8)
            layer.strix_w = wp[:, :rb]
            layer.weight = torch.nn.Parameter(
                torch.empty((0,), dtype=torch.int32, device=w_u8.device), requires_grad=False
            )
        else:
            layer.strix_w = w_u8
        layer.strix_s = layer.scales.data.contiguous()
        layer.strix_b = layer.biases.data.view(torch.uint8).contiguous()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w4_linear(
            x,
            layer.strix_w,
            layer.strix_s,
            layer.strix_b,
            3,  # zmode=3: MLX affine bf16/fp16 per-group bias
            self.group_size,
            bias,
        )


class StrixMlx4LMHeadMethod(UnquantizedEmbeddingMethod):
    """Zero-copy MLX 4-bit affine ParallelLMHead executed via strix::w4_linear (zmode=3)."""

    def __init__(self, quant_config: "StrixMlx4Config") -> None:
        super().__init__()
        self.quant_config = quant_config
        self.group_size = int(quant_config.group_size)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        G = self.group_size
        V = sum(output_partition_sizes)
        H = input_size_per_partition
        weight = torch.nn.Parameter(
            torch.zeros((V, H // 8), dtype=torch.int32), requires_grad=False
        )
        scales = torch.nn.Parameter(
            torch.zeros((V, H // G), dtype=params_dtype), requires_grad=False
        )
        biases = torch.nn.Parameter(
            torch.zeros((V, H // G), dtype=params_dtype), requires_grad=False
        )
        set_weight_attrs(
            weight,
            {"output_dim": 0, "packed_dim": 1, "packed_factor": 8, **extra_weight_attrs},
        )
        set_weight_attrs(
            scales,
            {"output_dim": 0, "packed_dim": 1, "packed_factor": G, **extra_weight_attrs},
        )
        set_weight_attrs(
            biases,
            {"output_dim": 0, "packed_dim": 1, "packed_factor": G, **extra_weight_attrs},
        )
        layer.register_parameter("weight", weight)
        layer.register_parameter("scales", scales)
        layer.register_parameter("biases", biases)
        layer._strix_params_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.data
        w_u8 = w.view(torch.uint8).contiguous()
        V, rb = w_u8.shape
        if os.environ.get("VLLM_STRIX_W4_PAD", "1") != "0" and rb >= 2048 and rb % 1024 == 0:
            wp = torch.empty((V, rb + 128), dtype=torch.uint8, device=w_u8.device)
            wp[:, :rb].copy_(w_u8)
            layer.strix_w = wp[:, :rb]
        else:
            layer.strix_w = w_u8
        layer.strix_s = layer.scales.data.contiguous()
        layer.strix_b = layer.biases.data.view(torch.uint8).contiguous()
        pdt = getattr(layer, "_strix_params_dtype", layer.scales.dtype)
        # Keep a 0-element BF16/FP16 dummy `weight` so metadata checks (lm_head.weight.dtype) pass.
        layer.weight = torch.nn.Parameter(
            torch.empty((0,), dtype=pdt, device=w.device), requires_grad=False
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w4_linear(
            x,
            layer.strix_w,
            layer.strix_s,
            layer.strix_b,
            3,  # zmode=3: MLX affine bias
            self.group_size,
            bias,
        )


class StrixMlx4MoEMethod(FusedMoEMethodBase):
    """Zero-copy MLX 4-bit affine routed experts via strix::moe_w4 (zmode=3) / moe_wmma (bfmt=7)."""

    def __init__(
        self, quant_config: "StrixMlx4Config", moe: FusedMoEConfig
    ) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.group_size = int(quant_config.group_size)
        if self.group_size <= 0 or self.group_size % 32 != 0:
            raise ValueError(
                f"StrixMlx4MoEMethod requires group_size % 32 == 0, got {self.group_size}"
            )

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        G = self.group_size
        if hidden_size % G != 0 or intermediate_size_per_partition % G != 0:
            raise ValueError(
                f"StrixMlx4MoEMethod requires H={hidden_size} and I_tp={intermediate_size_per_partition} "
                f"divisible by group_size={G}"
            )
        w13_n = 2 * intermediate_size_per_partition
        w13_weight = torch.nn.Parameter(
            torch.empty((num_experts, w13_n, hidden_size // 8), dtype=torch.int32),
            requires_grad=False,
        )
        w13_scales = torch.nn.Parameter(
            torch.empty((num_experts, w13_n, hidden_size // G), dtype=params_dtype),
            requires_grad=False,
        )
        w13_biases = torch.nn.Parameter(
            torch.empty((num_experts, w13_n, hidden_size // G), dtype=params_dtype),
            requires_grad=False,
        )
        w2_weight = torch.nn.Parameter(
            torch.empty((num_experts, hidden_size, intermediate_size_per_partition // 8), dtype=torch.int32),
            requires_grad=False,
        )
        w2_scales = torch.nn.Parameter(
            torch.empty((num_experts, hidden_size, intermediate_size_per_partition // G), dtype=params_dtype),
            requires_grad=False,
        )
        w2_biases = torch.nn.Parameter(
            torch.empty((num_experts, hidden_size, intermediate_size_per_partition // G), dtype=params_dtype),
            requires_grad=False,
        )

        # Register standard parameter names so load_weights / state_dict stay clean.
        layer.register_parameter("w13_weight", w13_weight)
        layer.register_parameter("w13_scales", w13_scales)
        layer.register_parameter("w13_biases", w13_biases)
        layer.register_parameter("w2_weight", w2_weight)
        layer.register_parameter("w2_scales", w2_scales)
        layer.register_parameter("w2_biases", w2_biases)
        layer._strix_mlx4_i_tp = intermediate_size_per_partition
        layer._strix_mlx4_h = hidden_size
        layer._strix_mlx4_g = G

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.strix_w13 = layer.w13_weight.data.view(torch.uint8).contiguous()
        layer.strix_s13 = layer.w13_scales.data.contiguous()
        layer.strix_b13 = layer.w13_biases.data.contiguous()
        layer.strix_b13_u8 = layer.strix_b13.view(torch.uint8)
        layer.strix_w2 = layer.w2_weight.data.view(torch.uint8).contiguous()
        layer.strix_s2 = layer.w2_scales.data.contiguous()
        layer.strix_b2 = layer.w2_biases.data.contiguous()
        layer.strix_b2_u8 = layer.strix_b2.view(torch.uint8)
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: torch.nn.Module | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if getattr(layer, "apply_router_weight_on_input", False):
            raise NotImplementedError(
                "StrixMlx4MoEMethod does not support apply_router_weight_on_input"
            )
        G = self.group_size
        if x.shape[0] > vllm_strix.ops.MOE_MAX_T:
            return torch.ops.strix.moe_wmma(
                x,
                topk_weights,
                topk_ids,
                layer.strix_w13,
                layer.strix_s13,
                None,
                layer.strix_w2,
                layer.strix_s2,
                None,
                layer.expert_map,
                layer.global_num_experts,
                7,  # bfmt=7: MLX int4 NK4 + per-group float bias
                3,  # zmode=3: MLX affine bias
                G,
                128,
                128,
                -1,
                None,
                None,
                layer.strix_b13,
                layer.strix_b2,
                0.0,
                0.0,
                0.0,
            )
        return torch.ops.strix.moe_w4(
            x,
            topk_weights,
            topk_ids,
            layer.strix_w13,
            layer.strix_s13,
            layer.strix_b13_u8,
            layer.strix_w2,
            layer.strix_s2,
            layer.strix_b2_u8,
            layer.expert_map,
            3,  # zmode=3: MLX affine bias
            G,
            0,  # act=0: SiLU
        )


@register_quantization_config("strix_mlx4")
class StrixMlx4Config(QuantizationConfig):
    """ROCm gfx1151 quantization config for MLX 4-bit affine checkpoints."""

    def __init__(
        self,
        group_size: int = 64,
        bits: int = 4,
        ignored_layers: list[str] | None = None,
        full_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.ignored_layers = list(ignored_layers or [])
        self.full_config = dict(full_config or {})

    @classmethod
    def get_name(cls):
        return "strix_mlx4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "StrixMlx4Config":
        return cls(
            group_size=int(config.get("group_size", 64)),
            bits=int(config.get("bits", 4)),
            ignored_layers=list(
                config.get("ignored_layers")
                or config.get("modules_to_not_convert")
                or config.get("ignore")
                or []
            ),
            full_config=config,
        )

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        if not _enabled():
            return None
        from vllm_strix.platform import _has_gfx1151

        if not _has_gfx1151():
            return None
        qm = str(hf_quant_cfg.get("quant_method", "")).lower()
        mode = str(hf_quant_cfg.get("mode", "")).lower()
        if mode == "mxfp4":
            return None
        if qm in ("strix_mlx4", "mlx", "mlx4"):
            return "strix_mlx4"
        if (
            not qm
            and int(hf_quant_cfg.get("bits", 0)) == 4
            and int(hf_quant_cfg.get("group_size", 0)) in (32, 64, 128)
            and user_quant in (None, "strix_mlx4")
        ):
            return "strix_mlx4"
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        # Unquantized / BF16-reconstructed modules (router is `.mlp.gate`, NOT `.mlp.gate_up_proj`!)
        if (
            ".indexer." in prefix
            or prefix.endswith(".mlp.gate")
            or "kv_b_proj" in prefix
            or "embed_tokens" in prefix
        ):
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None
        if any(prefix == ig or prefix.endswith(ig) for ig in self.ignored_layers):
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None
        if isinstance(layer, ParallelLMHead):
            return StrixMlx4LMHeadMethod(self)
        if isinstance(layer, LinearBase):
            if layer.input_size_per_partition % self.group_size != 0:
                return UnquantizedLinearMethod()
            return StrixMlx4LinearMethod(self)
        if isinstance(layer, RoutedExperts) or (
            layer.__class__.__name__ == "FusedMoE" and hasattr(layer, "moe_config")
        ):
            return StrixMlx4MoEMethod(self, layer.moe_config)
        return None
