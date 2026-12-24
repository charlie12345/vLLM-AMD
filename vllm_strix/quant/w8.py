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
        from vllm_strix.ds41 import dense4

        super().process_weights_after_loading(layer)
        p = self._get_layer_params(layer)
        bn, bk = int(self.weight_group_shape[0]), int(self.weight_group_shape[1])
        layer.strix_s = p.block_scale.detach().float().contiguous()
        layer.strix_bn = bn
        layer.strix_bk = bk
        layer.strix_w_attr = p.WEIGHT
        w = p.weight.data
        prefix = getattr(layer, "prefix", "")
        pad = os.environ.get("VLLM_STRIX_W8_PAD", "0") == "1"
        if w.dim() == 2 and (dense4.wanted(prefix, w.shape[1]) or (getattr(layer, "_strix_force_int4", False) and w.shape[1] % 128 == 0)):
            N, K = w.shape
            saved = dense4.load_gptq(prefix)
            if saved is not None and saved["w4"].shape[0] == N and saved["w4"].shape[1] * 2 == K:
                w4, z4, s4 = saved["w4"], saved["z4"], saved["s4"]
                kind = "GPTQ"
            else:
                w4, z4, s4 = dense4.requantize(w, layer.strix_s, bn, bk=bk)
                kind = "RTN"
            if (pad or os.environ.get("VLLM_STRIX_W4_PAD", "1") == "1") and w4.shape[1] % 2048 == 0:
                padded = torch.empty((N, w4.shape[1] + 128), dtype=w4.dtype, device=w4.device)
                padded[:, :w4.shape[1]].copy_(w4)
                w4 = padded[:, :w4.shape[1]]
            layer.strix_w4, layer.strix_z4, layer.strix_s4 = w4, z4, s4
            setattr(layer, p.WEIGHT, None)
            layer.strix_s = None
            logger.info("strix block-fp8 dense4: %s %s -> INT4 g128 (%s)", prefix, (N, K), kind)
            return
        if pad and w.dim() == 2 and w.shape[1] % 1024 == 0 and w.is_contiguous():
            # Rows that are a multiple of 1 KiB (1024/2048/4096/8192) alias the same DRAM/MALL
            # channels in decode GEMV (1.35-1.5x faster); both w8_gemv and w8_dequant honour w.stride(0).
            N, K = w.shape
            padded = torch.empty((N, K + 128), dtype=w.dtype, device=w.device)
            padded[:, :K].copy_(w)
            setattr(layer, p.WEIGHT, torch.nn.Parameter(padded[:, :K], requires_grad=False))

    def apply_weights(self, layer, x, bias=None, **kwargs):
        from vllm_strix.ds41 import dense4

        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        c = dense4.calib()
        if c is not None and getattr(layer, getattr(layer, "strix_w_attr", "weight"), None) is not None:
            c.observe(layer, getattr(layer, "prefix", ""), x)
        if getattr(layer, "strix_w4", None) is not None:
            return torch.ops.strix.w4_linear(x, layer.strix_w4, layer.strix_s4, layer.strix_z4, 2, 128, bias)
        w = self._get_layer_params(layer).weight
        bn, bk = int(self.weight_group_shape[0]), int(self.weight_group_shape[1])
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


# ------------------------------------------------------------------------------------------
# FP8 MoE: vLLM's Fp8MoEMethod for prefill, strix block-FP8 decode kernel for small batches.
from vllm.model_executor.layers.quantization import register_quantization_config  # noqa: E402
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod  # noqa: E402


class StrixFp8MoEMethod(Fp8MoEMethod):
    def _fast_ok(self, layer, x, shared_experts) -> bool:
        if (shared_experts is not None and self.mk_can_overlap_shared_experts) or not self.block_quant:
            return False
        if x.shape[0] > vllm_strix.ops.MOE_MAX_T and not vllm_strix.ops.MOE_WMMA:
            return False
        if getattr(layer, "apply_router_weight_on_input", False):
            return False
        if getattr(layer, "w13_bias", None) is not None:
            return False
        if str(getattr(layer.activation, "value", layer.activation)).lower() != "silu":
            return False
        w13, w2 = layer.w13_weight, layer.w2_weight
        if w13.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn or x.dtype not in (torch.float16, torch.bfloat16):
            return False
        E, I2, H = w13.shape
        return w2.shape == (E, H, I2 // 2) and H == x.shape[1] and getattr(self, "weight_block_size", None) is not None

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if not self._fast_ok(layer, x, shared_experts):
            return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        bs = getattr(self, "moe_block_shape", None) or self.weight_block_size
        bn, bk = int(bs[0]), int(bs[1])
        limit = float(getattr(self.moe, "swiglu_limit", 0.0) or 0.0)
        s13 = getattr(layer, "strix_s13", None)
        if s13 is None:  # f32 contiguous copies of the block scales, once
            layer.strix_s13 = layer.w13_weight_scale_inv.detach().float().contiguous()
            layer.strix_s2 = layer.w2_weight_scale_inv.detach().float().contiguous()
            E, I2, H = layer.w13_weight.shape
            I = I2 // 2
            exp_s13 = (E, (I2 + bn - 1) // bn, (H + bk - 1) // bk)
            exp_s2 = (E, (H + bn - 1) // bn, (I + bk - 1) // bk)
            assert tuple(layer.strix_s13.shape) == exp_s13 and tuple(layer.strix_s2.shape) == exp_s2, (
                f"strix_fp8 scale shape mismatch: s13={tuple(layer.strix_s13.shape)} vs {exp_s13}, "
                f"s2={tuple(layer.strix_s2.shape)} vs {exp_s2} (bn={bn}, bk={bk})"
            )
        if x.shape[0] > vllm_strix.ops.MOE_MAX_T:  # prefill: grouped WMMA GEMM
            if bk % 64 != 0:
                return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
            return torch.ops.strix.moe_wmma(x, topk_weights, topk_ids, layer.w13_weight.view(torch.uint8), layer.strix_s13,
                                            None, layer.w2_weight.view(torch.uint8), layer.strix_s2, None, layer.expert_map,
                                            layer.global_num_experts, 1, 0, 128, bn, bk, -1, swiglu_limit=limit)
        return torch.ops.strix.moe_fp8(x, topk_weights, topk_ids, layer.w13_weight.view(torch.uint8), layer.strix_s13,
                                       layer.w2_weight.view(torch.uint8), layer.strix_s2, layer.expert_map, bn, bk, limit)


@register_quantization_config("strix_fp8")
class StrixFp8Config(Fp8Config):
    @classmethod
    def get_name(cls):
        return "strix_fp8"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if os.environ.get("VLLM_STRIX_QUANT", "1") == "0" or not _supported()[0]:
            return None
        # DeepSeek V4/V4.1 (MXFP8 32x32 dense + MXFP4 experts) keep vLLM's own config; vllm_strix.ds41
        # swaps in its kernels there.
        if getattr(hf_config, "model_type", "") in ("deepseek_v4", "deepseek_v41") or "expert_dtype" in hf_quant_cfg:
            return None
        if str(hf_quant_cfg.get("quant_method", "")).lower() == "fp8" and user_quant in (None, "fp8", "strix_fp8"):
            return "strix_fp8"
        return None

    def get_quant_method(self, layer, prefix):
        method = maybe_lm_head(layer, super().get_quant_method(layer, prefix))
        if type(method) is Fp8MoEMethod:
            method.__class__ = StrixFp8MoEMethod
        return method


# ------------------------------------------------------------------------------------------
# INT8 output head (VLLM_STRIX_LMHEAD_W8, default on; =0 keeps the 16-bit head). The head is a pure
# weight stream at decode (Qwen3-235B: 622 MB per TP rank at ~254 GB/s = 2.45 ms/token); per-row
# symmetric INT8 halves the bytes (+2.4% decode measured). Approximate: logits change slightly, so
# check greedy agreement on a real checkpoint and set VLLM_STRIX_LMHEAD_W8=0 for exact logits.
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod  # noqa: E402


class StrixInt8LMHeadMethod(UnquantizedEmbeddingMethod):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        w = layer.weight.data
        N, K = w.shape[0], w.shape[1]
        pad = (w.ndim == 2 and K % 2048 == 0)
        # Chunk along rows to avoid multi-GiB peak FP32 spikes on large vocabularies (e.g. GLM-5.4 155K).
        if pad:
            padded = torch.empty((N, K + 128), dtype=torch.int8, device=w.device)
            q_dst = padded[:, :K]
        else:
            q_dst = torch.empty((N, K), dtype=torch.int8, device=w.device)
        s_dst = torch.empty((N,), dtype=torch.float32, device=w.device)
        chunk = 8192
        for r0 in range(0, N, chunk):
            r1 = min(N, r0 + chunk)
            wf = w[r0:r1].float()
            sc = wf.abs().amax(dim=1).clamp_(min=1e-12).div_(127.0)
            s_dst[r0:r1].copy_(sc)
            wf.div_(sc[:, None]).round_().clamp_(-127.0, 127.0)
            q_dst[r0:r1].copy_(wf.to(torch.int8))
            del wf, sc
        layer.strix_w = q_dst
        layer.strix_s = s_dst
        # Free the original 16-bit lm_head (~662-900 MiB/rank) while keeping a 0-element
        # parameter of the same dtype/device so metadata checks (e.g. DFly2 head.weight.dtype) pass.
        w_dtype, w_dev = w.dtype, w.device
        del w
        layer.weight = torch.nn.Parameter(torch.empty((0,), dtype=w_dtype, device=w_dev), requires_grad=False)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def apply(self, layer, x, bias=None):
        if not hasattr(layer, "strix_w"):
            return super().apply(layer, x, bias)
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w8_linear(x, layer.strix_w.view(torch.uint8), 1, layer.strix_s, 1, 1, 1, bias)


from vllm.model_executor.layers.linear import UnquantizedLinearMethod  # noqa: E402


class StrixOnlineInt8LinearMethod(UnquantizedLinearMethod):
    """Per-channel symmetric INT8 online quantization for large BF16 decode-bound linear layers."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        w = layer.weight.data
        if w.ndim != 2 or w.shape[1] % 16 != 0:
            return
        s = w.float().abs().amax(dim=1).clamp(min=1e-12) / 127.0
        q = torch.round(w.float() / s[:, None]).clamp(-127, 127).to(torch.int8)
        if q.shape[1] % 1024 == 0:
            N, K = q.shape
            padded = torch.empty((N, K + 128), dtype=torch.int8, device=q.device)
            padded[:, :K].copy_(q)
            layer.strix_w = padded[:, :K]
        else:
            layer.strix_w = q.contiguous()
        layer.strix_s = s.contiguous()
        layer.weight = torch.nn.Parameter(
            torch.empty((0,), dtype=w.dtype, device=w.device), requires_grad=False
        )

    def apply(self, layer, x, bias=None):
        if not hasattr(layer, "strix_w"):
            return super().apply(layer, x, bias)
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w8_linear(
            x, layer.strix_w.view(torch.uint8), 1, layer.strix_s, 1, 1, 1, bias
        )


def maybe_lm_head(layer, method):
    """Swap the output head's method for the INT8 one unless VLLM_STRIX_LMHEAD_W8=0 (untied heads only)."""
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    if os.environ.get("VLLM_STRIX_LMHEAD_W8", "1") != "1" or not isinstance(layer, ParallelLMHead):
        return method
    if method is None or type(method) is UnquantizedEmbeddingMethod:
        return StrixInt8LMHeadMethod()
    return method
