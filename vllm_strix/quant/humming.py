# SPDX-License-Identifier: Apache-2.0
"""Humming W4A16 (uint4 symmetric, group_size=64) MoE on gfx1151 via strix::moe_w4 / moe_wmma.

Humming packs 8 unsigned 4-bit codes per int32 word in little-endian order
(`k0 | (k1<<4) | ... | (k7<<28)`) with symmetric zero point `8` and signed
BF16/FP16 per-group scales (`allow_negative_scale=True` lets `-8` cover the
larger-magnitude tail without a zero-point tensor).

On little-endian hosts, viewing Humming's `int32 [E, N, K//8]` weight as
`uint8 [E, N, K//2]` is bit-for-bit identical to `strix::moe_w4` / `moe_wmma`
NK4 layout (`byte j = k_{2j} | (k_{2j+1} << 4)`), and `zmode=0` computes
`(q - 8) * float(scale)` directly with signed 16-bit scales — zero bit repacking,
zero requantization loss, and zero extra VRAM.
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
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs

import vllm_strix.ops  # noqa: F401  (registers torch.ops.strix.*)

logger = init_logger("vllm.strix.quant.humming")


def _enabled() -> bool:
    return os.environ.get("VLLM_STRIX_QUANT", "1") != "0"


class StrixHummingMoEMethod(FusedMoEMethodBase):
    """Humming uint4 W4A16 routed experts executed by strix::moe_w4 / moe_wmma."""

    def __init__(
        self, quant_config: "StrixHummingConfig", moe: FusedMoEConfig
    ) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.group_size = int(quant_config.group_size)
        if self.group_size <= 0 or self.group_size % 32 != 0:
            raise ValueError(
                f"StrixHummingMoEMethod requires group_size % 32 == 0, got {self.group_size}"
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
                "StrixHummingMoEMethod requires hidden_size and "
                f"intermediate_size_per_partition divisible by group_size={G}, "
                f"got hidden_size={hidden_size}, intermediate_tp={intermediate_size_per_partition}"
            )
        if hidden_size % 8 != 0 or intermediate_size_per_partition % 8 != 0:
            raise ValueError(
                "StrixHummingMoEMethod requires K divisible by 8 for uint4 int32 packing"
            )

        w13_n = 2 * intermediate_size_per_partition
        w13_weight = torch.nn.Parameter(
            torch.empty(
                (num_experts, w13_n, hidden_size // 8), dtype=torch.int32
            ),
            requires_grad=False,
        )
        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                (num_experts, w13_n, hidden_size // G), dtype=params_dtype
            ),
            requires_grad=False,
        )
        w2_weight = torch.nn.Parameter(
            torch.empty(
                (num_experts, hidden_size, intermediate_size_per_partition // 8),
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                (num_experts, hidden_size, intermediate_size_per_partition // G),
                dtype=params_dtype,
            ),
            requires_grad=False,
        )

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        def humming_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
            return_success: bool = False,
        ):
            local_expert_id = expert_id
            expert_map = getattr(layer, "expert_map", None)
            if expert_map is not None:
                local_expert_id = int(expert_map[expert_id].item())
                if local_expert_id == -1:
                    return True if return_success else None

            if shard_id in ("w1", "w3"):
                # [I_full, K_packed_or_groups] -> shard dim 0 across TP
                n_full = loaded_weight.shape[0]
                if n_full % tp_size != 0:
                    raise ValueError(
                        f"Humming {weight_name}: dim0={n_full} not divisible by tp={tp_size}"
                    )
                n_shard = n_full // tp_size
                src = loaded_weight.narrow(0, tp_rank * n_shard, n_shard)
                offset = 0 if shard_id == "w1" else intermediate_size_per_partition
                dst = param.data[local_expert_id].narrow(0, offset, n_shard)
                dst.copy_(src)
            elif shard_id == "w2":
                # [H, I_packed_or_groups] -> shard dim 1 across TP
                k_full = loaded_weight.shape[1]
                if k_full % tp_size != 0:
                    raise ValueError(
                        f"Humming {weight_name}: dim1={k_full} not divisible by tp={tp_size}"
                    )
                k_shard = k_full // tp_size
                src = loaded_weight.narrow(1, tp_rank * k_shard, k_shard)
                dst = param.data[local_expert_id]
                dst.copy_(src)
            else:
                raise ValueError(f"Unexpected shard_id={shard_id!r} for {weight_name}")
            return True if return_success else None

        attrs = {"weight_loader": humming_weight_loader}
        for name, param in (
            ("w13_weight", w13_weight),
            ("w13_weight_scale", w13_weight_scale),
            ("w2_weight", w2_weight),
            ("w2_weight_scale", w2_weight_scale),
        ):
            layer.register_parameter(name, param)
            set_weight_attrs(param, attrs)

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        # Zero-copy view: little-endian int32 [E, N, K//8] -> NK4 uint8 [E, N, K//2].
        layer.strix_w13 = layer.w13_weight.data.contiguous().view(torch.uint8)
        layer.strix_s13 = layer.w13_weight_scale.data.contiguous()
        layer.strix_w2 = layer.w2_weight.data.contiguous().view(torch.uint8)
        layer.strix_s2 = layer.w2_weight_scale.data.contiguous()
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        if getattr(layer, "apply_router_weight_on_input", False):
            raise NotImplementedError(
                "StrixHummingMoEMethod does not support apply_router_weight_on_input"
            )
        act = str(getattr(layer.activation, "value", layer.activation)).lower()
        if act != "silu":
            raise NotImplementedError(
                f"StrixHummingMoEMethod only supports silu activation, got {act!r}"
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
                0,  # bfmt=0: int4 NK4
                0,  # zmode=0: symmetric zero-point 8
                G,
                128,
                128,
                -1,
            )
        return torch.ops.strix.moe_w4(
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
            0,  # zmode=0: symmetric zero-point 8
            G,
            0,  # act=0: SiLU
        )


@register_quantization_config("strix_humming")
class StrixHummingConfig(QuantizationConfig):
    """ROCm gfx1151 quantization config for Humming W4A16 (uint4) MoE checkpoints."""

    def __init__(
        self,
        group_size: int = 64,
        b_dtype: str = "uint4",
        ignored_layers: list[str] | None = None,
        full_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.group_size = int(group_size)
        self.b_dtype = str(b_dtype)
        self.ignored_layers = list(ignored_layers or [])
        self.full_config = dict(full_config or {})

    @classmethod
    def get_name(cls):
        return "strix_humming"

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
    def from_config(cls, config: dict[str, Any]) -> "StrixHummingConfig":
        group_size = (
            config.get("group_size")
            or config.get("weight_scale_group_size")
            or 64
        )
        b_dtype = config.get("b_dtype") or config.get("weight_dtype") or "uint4"
        ignored = (
            config.get("ignored_layers")
            or config.get("ignore")
            or config.get("modules_to_not_convert")
            or []
        )
        return cls(
            group_size=group_size,
            b_dtype=b_dtype,
            ignored_layers=ignored,
            full_config=config,
        )

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg: dict[str, Any], user_quant: str | None, hf_config=None
    ) -> str | None:
        if not _enabled():
            return None
        if str(hf_quant_cfg.get("quant_method", "")).lower() != "humming":
            return None
        b_dtype = str(
            hf_quant_cfg.get("b_dtype")
            or hf_quant_cfg.get("weight_dtype")
            or ""
        ).lower()
        if b_dtype not in ("uint4", "int4"):
            return None
        if user_quant not in (None, "humming", "strix_humming"):
            return None
        return "strix_humming"

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            for pat in self.ignored_layers:
                if pat and pat in prefix:
                    return None
            return StrixHummingMoEMethod(self, layer.moe_config)
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None
