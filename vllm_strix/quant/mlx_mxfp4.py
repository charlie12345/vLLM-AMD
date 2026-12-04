# SPDX-License-Identifier: Apache-2.0
"""MLX mixed MXFP4-experts + affine 8-bit/4-bit dense quantization for gfx1151.

Supports MLX checkpoints such as `pipenetwork/Kimi-K3.1-Pro-REAP80-code-MLX-mxfp4-q8`
(and `-q4`):
  - Routed MoE experts: bit-exact MXFP4 (E2M1 uint8 + E8M0/32 uint8), executed via
    `torch.ops.strix.moe_mxfp4` (native decode, dedup, and WMMA prefill with SiTU-GLU).
  - Non-expert linear projections & `lm_head`: MLX affine 8-bit (`uint8 * scale + bias`,
    group_size=64) executed via `torch.ops.strix.w8_affine_linear` (zero-copy `U32 -> U8`),
    or MLX affine 4-bit via `StrixMlx4LinearMethod` (`zmode=3`).
"""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEConfig, RoutedExperts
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
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import set_weight_attrs

import vllm_strix.ops  # noqa: F401
from vllm_strix.ds41.moe import StrixDs41MoEMethod
from vllm_strix.quant.mlx4 import (
    StrixMlx4Config,
    StrixMlx4LMHeadMethod,
    StrixMlx4LinearMethod,
    dequant_mlx4_to_bf16,
)

logger = init_logger("vllm.strix.quant.mlx_mxfp4")


def _enabled() -> bool:
    return os.environ.get("VLLM_STRIX_QUANT", "1") != "0"


def dequant_mlx8_to_bf16(
    weight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Dequantize MLX 8-bit affine tensor `[..., N, K//4]` uint32/int32 to BF16 `[..., N, K]`."""
    orig_prefix = weight.shape[:-2]
    N, k4 = weight.shape[-2], weight.shape[-1]
    K = k4 * 4
    w2d = weight.reshape(-1, k4)
    s2d = scales.reshape(-1, K // group_size)
    b2d = biases.reshape(-1, K // group_size)
    M = w2d.shape[0]
    if w2d.is_cuda and K % 16 == 0 and group_size % 16 == 0 and K % group_size == 0:
        out = torch.empty((M, K), dtype=torch.bfloat16, device=w2d.device)
        w_u8 = w2d.view(torch.uint8).contiguous()
        s_bf = s2d.to(torch.bfloat16).contiguous()
        b_bf = b2d.to(torch.bfloat16).contiguous()
        vllm_strix.ops._C.w8_affine_dequant(
            w_u8.data_ptr(),
            s_bf.data_ptr(),
            b_bf.data_ptr(),
            out.data_ptr(),
            M,
            K,
            group_size,
            True,
            vllm_strix.ops._stream(),
            K,
        )
        return out.reshape(*orig_prefix, N, K)
    w_u8 = w2d.view(torch.uint8).to(torch.float32).reshape(M, K // group_size, group_size)
    out = (w_u8 * s2d.float().unsqueeze(-1) + b2d.float().unsqueeze(-1)).to(torch.bfloat16)
    return out.reshape(*orig_prefix, N, K)


def dequant_mlx6_to_bf16(
    weight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int = 64,
) -> torch.Tensor:
    """Dequantize MLX 6-bit affine tensor `[..., N, K*3//16]` uint32/int32 to BF16 `[..., N, K]`."""
    orig_prefix = weight.shape[:-2]
    N, k_u32 = weight.shape[-2], weight.shape[-1]
    assert (k_u32 * 16) % 3 == 0, f"Invalid MLX 6-bit packed width {k_u32}"
    K = (k_u32 * 16) // 3
    w2d = weight.reshape(-1, k_u32).contiguous()
    s2d = scales.reshape(-1, K // group_size).to(torch.bfloat16).contiguous()
    b2d = biases.reshape(-1, K // group_size).to(torch.bfloat16).contiguous()
    M = w2d.shape[0]
    if w2d.is_cuda and K % 16 == 0 and group_size % 16 == 0 and K % group_size == 0:
        out = torch.empty((M, K), dtype=torch.bfloat16, device=w2d.device)
        vllm_strix.ops._C.w6_affine_dequant(
            w2d.data_ptr(),
            s2d.data_ptr(),
            b2d.data_ptr(),
            out.data_ptr(),
            M,
            K,
            group_size,
            True,
            vllm_strix.ops._stream(),
            w2d.stride(0) * w2d.element_size(),
        )
        return out.reshape(*orig_prefix, N, K)
    # Exact CPU fallback matching ml-explore/mlx quantized.h (4 x 6-bit codes per 3 bytes)
    raw = w2d.view(torch.uint8).reshape(M, K // 4, 3).to(torch.int32)
    b0, b1, b2 = raw[..., 0], raw[..., 1], raw[..., 2]
    q0 = b0 & 0x3F
    q1 = (b0 >> 6) | ((b1 & 0x0F) << 2)
    q2 = (b1 >> 4) | ((b2 & 0x03) << 4)
    q3 = b2 >> 2
    q = torch.stack([q0, q1, q2, q3], dim=-1).reshape(M, K // group_size, group_size).float()
    out = (q * s2d.float().unsqueeze(-1) + b2d.float().unsqueeze(-1)).to(torch.bfloat16)
    return out.reshape(*orig_prefix, N, K)


def dequant_mlx_affine_to_bf16(
    weight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int = 8,
    group_size: int = 64,
) -> torch.Tensor:
    if bits == 8:
        return dequant_mlx8_to_bf16(weight, scales, biases, group_size=group_size)
    if bits == 6:
        return dequant_mlx6_to_bf16(weight, scales, biases, group_size=group_size)
    if bits == 4:
        return dequant_mlx4_to_bf16(weight, scales, biases, group_size=group_size)
    raise ValueError(f"Unsupported MLX affine bits={bits} (expected 4, 6, or 8)")


class StrixMlx8LinearMethod(LinearMethodBase):
    """Zero-copy MLX 8-bit affine linear executed via strix::w8_affine_linear."""

    def __init__(self, group_size: int = 64) -> None:
        self.group_size = int(group_size)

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
        if K % G != 0 or K % 4 != 0:
            raise ValueError(
                f"StrixMlx8LinearMethod requires K divisible by group_size={G} and 4, got K={K}"
            )
        weight = torch.nn.Parameter(
            torch.empty((N, K // 4), dtype=torch.int32), requires_grad=False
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
                "packed_factor": 4,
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
        N, K = w_u8.shape
        if os.environ.get("VLLM_STRIX_W8_PAD", "1") != "0" and K >= 2048 and K % 1024 == 0:
            wp = torch.empty((N, K + 128), dtype=torch.uint8, device=w_u8.device)
            wp[:, :K].copy_(w_u8)
            layer.strix_w = wp[:, :K]
            layer.weight = torch.nn.Parameter(
                torch.empty((0,), dtype=torch.int32, device=w_u8.device), requires_grad=False
            )
        else:
            layer.strix_w = w_u8
        layer.strix_s = layer.scales.data.contiguous()
        layer.strix_b = layer.biases.data.contiguous()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w8_affine_linear(
            x,
            layer.strix_w,
            layer.strix_s,
            layer.strix_b,
            self.group_size,
            bias,
        )


class StrixMlx8LMHeadMethod(UnquantizedEmbeddingMethod):
    """Zero-copy MLX 8-bit affine ParallelLMHead executed via strix::w8_affine_linear."""

    def __init__(self, group_size: int = 64) -> None:
        super().__init__()
        self.group_size = int(group_size)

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
            torch.zeros((V, H // 4), dtype=torch.int32), requires_grad=False
        )
        scales = torch.nn.Parameter(
            torch.zeros((V, H // G), dtype=params_dtype), requires_grad=False
        )
        biases = torch.nn.Parameter(
            torch.zeros((V, H // G), dtype=params_dtype), requires_grad=False
        )
        set_weight_attrs(
            weight,
            {"output_dim": 0, "packed_dim": 1, "packed_factor": 4, **extra_weight_attrs},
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
        V, K = w_u8.shape
        if os.environ.get("VLLM_STRIX_W8_PAD", "1") != "0" and K >= 2048 and K % 1024 == 0:
            wp = torch.empty((V, K + 128), dtype=torch.uint8, device=w_u8.device)
            wp[:, :K].copy_(w_u8)
            layer.strix_w = wp[:, :K]
        else:
            layer.strix_w = w_u8
        layer.strix_s = layer.scales.data.contiguous()
        layer.strix_b = layer.biases.data.contiguous()
        pdt = getattr(layer, "_strix_params_dtype", layer.scales.dtype)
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
        return torch.ops.strix.w8_affine_linear(
            x,
            layer.strix_w,
            layer.strix_s,
            layer.strix_b,
            self.group_size,
            bias,
        )


class StrixMlx6LinearMethod(LinearMethodBase):
    """Zero-copy MLX 6-bit affine linear executed via strix::w6_affine_linear."""

    def __init__(self, group_size: int = 64) -> None:
        self.group_size = int(group_size)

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
        if K % G != 0 or K % 16 != 0:
            raise ValueError(
                f"StrixMlx6LinearMethod requires K divisible by group_size={G} and 16, got K={K}"
            )
        weight = torch.nn.Parameter(
            torch.empty((N, (K * 3) // 16), dtype=torch.int32), requires_grad=False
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
        layer.strix_w = layer.weight.data.contiguous()
        layer.strix_s = layer.scales.data.contiguous()
        layer.strix_b = layer.biases.data.contiguous()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w6_affine_linear(
            x,
            layer.strix_w,
            layer.strix_s,
            layer.strix_b,
            self.group_size,
            bias,
        )


class StrixMlx6LMHeadMethod(UnquantizedEmbeddingMethod):
    """Zero-copy MLX 6-bit affine ParallelLMHead executed via strix::w6_affine_linear."""

    def __init__(self, group_size: int = 64) -> None:
        super().__init__()
        self.group_size = int(group_size)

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
            torch.zeros((V, (H * 3) // 16), dtype=torch.int32), requires_grad=False
        )
        scales = torch.nn.Parameter(
            torch.zeros((V, H // G), dtype=params_dtype), requires_grad=False
        )
        biases = torch.nn.Parameter(
            torch.zeros((V, H // G), dtype=params_dtype), requires_grad=False
        )
        set_weight_attrs(weight, {"output_dim": 0, **extra_weight_attrs})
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
        layer.strix_w = layer.weight.data.contiguous()
        layer.strix_s = layer.scales.data.contiguous()
        layer.strix_b = layer.biases.data.contiguous()
        pdt = getattr(layer, "_strix_params_dtype", layer.scales.dtype)
        layer.weight = torch.nn.Parameter(
            torch.empty((0,), dtype=pdt, device=layer.strix_w.device), requires_grad=False
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w6_affine_linear(
            x,
            layer.strix_w,
            layer.strix_s,
            layer.strix_b,
            self.group_size,
            bias,
        )


class StrixMlx6EmbeddingMethod(UnquantizedEmbeddingMethod):
    """Zero-copy MLX 6-bit affine VocabParallelEmbedding (dequantizes only active token rows)."""

    def __init__(self, group_size: int = 64) -> None:
        super().__init__()
        self.group_size = int(group_size)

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
            torch.zeros((V, (H * 3) // 16), dtype=torch.int32), requires_grad=False
        )
        scales = torch.nn.Parameter(
            torch.zeros((V, H // G), dtype=params_dtype), requires_grad=False
        )
        biases = torch.nn.Parameter(
            torch.zeros((V, H // G), dtype=params_dtype), requires_grad=False
        )
        set_weight_attrs(weight, {"output_dim": 0, **extra_weight_attrs})
        set_weight_attrs(scales, {"output_dim": 0, **extra_weight_attrs})
        set_weight_attrs(biases, {"output_dim": 0, **extra_weight_attrs})
        layer.register_parameter("weight", weight)
        layer.register_parameter("scales", scales)
        layer.register_parameter("biases", biases)
        layer.use_fused_embedding = False

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return torch.ops.strix.w6_affine_embedding(
            input_,
            layer.weight,
            layer.scales,
            layer.biases,
            self.group_size,
            layer.embedding_dim,
        )


class StrixMlxMxfp4MoEMethod(StrixDs41MoEMethod):
    """Bit-exact MXFP4 routed experts (E2M1 + E8M0/32) with SwiGLU or SiTU-GLU."""

    def __init__(self, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        self.situ_beta = 0.0
        self.situ_linear_beta = 0.0

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        act = str(getattr(layer.activation, "value", getattr(layer, "activation", ""))).lower()
        if act == "situ":
            self.situ_beta = float(
                getattr(layer, "activation_situ_beta", None)
                or getattr(self.moe, "activation_situ_beta", 4.0)
                or 4.0
            )
            lb = getattr(layer, "activation_situ_linear_beta", None)
            if lb is None:
                lb = getattr(self.moe, "activation_situ_linear_beta", 0.0)
            self.situ_linear_beta = float(lb or 0.0)
        else:
            self.situ_beta = 0.0
            self.situ_linear_beta = 0.0

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: Any = None,
    ) -> torch.Tensor:
        return torch.ops.strix.moe_mxfp4(
            x,
            topk_weights,
            topk_ids,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            layer.expert_map,
            self.limit,
            self.situ_beta,
            self.situ_linear_beta,
        )


@register_quantization_config("strix_mlx_mxfp4")
class StrixMlxMxfp4Config(QuantizationConfig):
    """ROCm gfx1151 quantization config for MLX MXFP4 + affine 8-bit/4-bit checkpoints."""

    def __init__(
        self,
        group_size: int = 32,
        bits: int = 4,
        full_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.full_config = dict(full_config or {})

    @classmethod
    def get_name(cls):
        return "strix_mlx_mxfp4"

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
    def from_config(cls, config: dict[str, Any]) -> "StrixMlxMxfp4Config":
        return cls(
            group_size=int(config.get("group_size", 32)),
            bits=int(config.get("bits", 4)),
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
        if qm == "strix_mlx_mxfp4":
            return "strix_mlx_mxfp4"
        if not qm and mode == "mxfp4" and user_quant in (None, "strix_mlx_mxfp4"):
            return "strix_mlx_mxfp4"
        return None


    def _ensure_full_config(self) -> dict[str, Any]:
        if not self.full_config:
            try:
                from vllm.config import get_current_vllm_config

                hf_cfg = get_current_vllm_config().model_config.hf_config
                q = getattr(hf_cfg, "quantization_config", None) or getattr(hf_cfg, "quantization", None)
                if isinstance(q, dict) and q:
                    self.full_config = dict(q)
            except Exception:
                pass
        return self.full_config

    def _lookup_entry(self, prefix: str) -> dict[str, Any] | None:
        """Resolve per-layer MLX quantization override for a vLLM module prefix."""
        full_cfg = self._ensure_full_config()
        key = prefix
        if key.startswith("language_model."):
            key = key[len("language_model.") :]
        candidates = [key]
        # Map vLLM fused linear names back to MLX checkpoint module keys
        if key.endswith(".in_proj_qkvgfab"):
            candidates.append(key[: -len(".in_proj_qkvgfab")] + ".q_proj")
        elif key.endswith(".fused_qkv_a_proj"):
            candidates.append(key[: -len(".fused_qkv_a_proj")] + ".q_a_proj")
        elif key.endswith(".gate_up_proj"):
            candidates.append(key[: -len(".gate_up_proj")] + ".gate_proj")
        for c in candidates:
            entry = full_cfg.get(c)
            if isinstance(entry, dict):
                return entry
        return None


    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        # Unquantized / BF16-reconstructed modules
        if (
            prefix.startswith("vision_tower.")
            or prefix.startswith("mm_projector.")
            or ".dsa_indexer." in prefix
            or ".indexer." in prefix
            or prefix.endswith(".block_sparse_moe.gate")
            or prefix.endswith(".mlp.gate")
            or "kv_b_proj" in prefix
        ):
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None


        if isinstance(layer, RoutedExperts) or (
            layer.__class__.__name__ == "FusedMoE" and hasattr(layer, "moe_config")
        ):
            return StrixMlxMxfp4MoEMethod(layer.moe_config)

        entry = self._lookup_entry(prefix)
        if isinstance(layer, ParallelLMHead):
            if entry is None:
                return UnquantizedEmbeddingMethod()
            ebits = int(entry.get("bits", 8))
            eg = int(entry.get("group_size", 64))
            if ebits == 8:
                return StrixMlx8LMHeadMethod(group_size=eg)
            if ebits == 6:
                return StrixMlx6LMHeadMethod(group_size=eg)
            if ebits == 4:
                return StrixMlx4LMHeadMethod(StrixMlx4Config(group_size=eg, bits=4))
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, VocabParallelEmbedding):
            if entry is not None and int(entry.get("bits", 8)) == 6:
                eg = int(entry.get("group_size", 64))
                return StrixMlx6EmbeddingMethod(group_size=eg)
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, LinearBase):
            if entry is None:
                return UnquantizedLinearMethod()
            ebits = int(entry.get("bits", 8))
            eg = int(entry.get("group_size", 64))
            k_in = getattr(layer, "input_size_per_partition", None) or getattr(layer, "input_size", 0)
            if k_in % eg != 0:
                return UnquantizedLinearMethod()
            if ebits == 8:
                return StrixMlx8LinearMethod(group_size=eg)
            if ebits == 6:
                return StrixMlx6LinearMethod(group_size=eg)
            if ebits == 4:
                return StrixMlx4LinearMethod(StrixMlx4Config(group_size=eg, bits=4))
            return UnquantizedLinearMethod()

        return None


def patch_mlx_quant_config_discovery() -> None:
    """Promote MLX's top-level `quantization` dict into vLLM's `quantization_config`
    and forbid silent fallback to unquantized BF16 when a checkpoint declares quantization."""
    from functools import wraps

    try:
        from vllm.transformers_utils.model_arch_config_convertor import (
            ModelArchConfigConvertorBase,
        )
    except ImportError:
        return

    orig_norm = ModelArchConfigConvertorBase._normalize_quantization_config
    if not getattr(orig_norm, "_strix_mlx_discover", False):

        @wraps(orig_norm)
        def _norm_with_mlx(self, config):
            qcfg = orig_norm(self, config)
            if qcfg is not None:
                return qcfg
            mlx_q = getattr(config, "quantization", None)
            if isinstance(mlx_q, dict) and ("bits" in mlx_q or "mode" in mlx_q):
                q = dict(mlx_q)
                q.setdefault("quant_method", "")
                if getattr(config, "quantization_config", None) is None:
                    try:
                        config.quantization_config = q
                    except Exception:
                        pass
                return q
            return None

        _norm_with_mlx._strix_mlx_discover = True  # type: ignore[attr-defined]
        ModelArchConfigConvertorBase._normalize_quantization_config = _norm_with_mlx

    # Safety guard: never allow silent BF16 allocation when a checkpoint has quantization metadata.
    try:
        from vllm.config.model import ModelConfig
    except ImportError:
        return

    orig_verify = ModelConfig._verify_quantization
    if not getattr(orig_verify, "_strix_no_silent_bf16", False):

        @wraps(orig_verify)
        def _verify_no_silent_bf16(self):
            orig_verify(self)
            qcfg = getattr(self.model_arch_config, "quantization_config", None)
            if isinstance(qcfg, dict) and qcfg and self.quantization is None:
                raise RuntimeError(
                    "vllm_strix safety abort: checkpoint declares quantization metadata "
                    f"(mode={qcfg.get('mode')!r}, bits={qcfg.get('bits')!r}, "
                    f"quant_method={qcfg.get('quant_method')!r}) but vLLM resolved "
                    "quantization=None (unquantized BF16). Aborting before GPU allocation "
                    "to prevent unified-memory OOM / host freeze."
                )

        _verify_no_silent_bf16._strix_no_silent_bf16 = True  # type: ignore[attr-defined]
        ModelConfig._verify_quantization = _verify_no_silent_bf16


patch_mlx_quant_config_discovery()

