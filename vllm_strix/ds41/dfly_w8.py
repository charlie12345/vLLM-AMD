# SPDX-License-Identifier: Apache-2.0
"""Opt-in 8-bit dense weights for the DeepSeek-V4.1 DFly2 drafter (VLLM_STRIX_DFLY_W8=1).

The DFly2 checkpoint keeps its dense projections in BF16 (DFlyQuantConfig maps every LinearBase to
UnquantizedLinearMethod), so each draft step streams twice the bytes of the target's MXFP8 layers. With
this switch they are requantised at load to FP8 E4M3 with one f32 scale per 32x32 block and served by
strix::w8_linear (decode GEMV, dequant + GEMM above 16 rows). The drafter only proposes tokens, so this
can change acceptance but never the verified output. wo_a stays BF16 (DFly2's project_output reads its
weight directly).
"""
from __future__ import annotations

import os

import torch

import vllm_strix.ops  # noqa: F401  (torch.ops.strix.w8_linear)


def _quant_fp8_blocks(w: torch.Tensor):
    N, K = w.shape
    blk = w.float().view(N // 32, 32, K // 32, 32)
    amax = blk.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    s = amax / 448.0
    q = (blk / s[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(N, K)
    return q.contiguous(), s.contiguous()


def patch_dfly_w8() -> None:
    if os.environ.get("VLLM_STRIX_DFLY_W8", "0") != "1":
        return
    try:
        from vllm.models.deepseek_v41.nvidia import dfly as d
    except Exception:  # vLLM without DFly2 (0.34)
        return
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    log = init_logger("vllm.strix.ds41")

    class StrixDFlyW8LinearMethod(UnquantizedLinearMethod):
        def process_weights_after_loading(self, layer) -> None:
            super().process_weights_after_loading(layer)
            if getattr(layer, "strix_w8", None) is not None or getattr(layer, "weight", None) is None:
                return  # already converted by the generic dfly.* patch (patch_dfly_w8_modules)
            w = layer.weight.data
            prefix = getattr(layer, "prefix", "")
            if w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[0] % 32 or w.shape[1] % 32 or "wo_a" in prefix:
                return
            layer.strix_w8, layer.strix_s8 = _quant_fp8_blocks(w)
            layer.weight = None
            log.info("strix dfly w8: %s %s -> FP8 32x32 blocks", prefix, tuple(w.shape))

        def apply(self, layer, x, bias=None):
            if getattr(layer, "strix_w8", None) is None:
                return super().apply(layer, x, bias)
            return torch.ops.strix.w8_linear(x, layer.strix_w8, 0, layer.strix_s8, 2, 32, 32, bias)

    cls = d.DFlyQuantConfig
    if getattr(cls.get_quant_method, "_strix", False):
        return
    orig = cls.get_quant_method

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            return StrixDFlyW8LinearMethod()
        return orig(self, layer, prefix)

    get_quant_method._strix = True
    cls.get_quant_method = get_quant_method


def patch_dfly_w8_modules() -> None:
    """The DFly2 modules (MLA projections, hidden/attentive correction, MTP fusion) are built without a quant config,
    so they get UnquantizedLinearMethod directly and never reach DFlyQuantConfig. With VLLM_STRIX_DFLY_W8=1 quantise
    those too (prefix 'dfly.', except wo_a, which project_output reads as a plain weight)."""
    if os.environ.get("VLLM_STRIX_DFLY_W8", "0") != "1":
        return
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    log = init_logger("vllm.strix.ds41")
    cls = UnquantizedLinearMethod
    if getattr(cls, "_strix_dfly_w8", False):
        return
    orig_pw = cls.process_weights_after_loading
    orig_apply = cls.apply

    def process_weights_after_loading(self, layer) -> None:
        orig_pw(self, layer)
        prefix = getattr(layer, "prefix", "")
        w = getattr(layer, "weight", None)
        # routers (GateLinear) and wo_a read their weight directly instead of calling apply(): leave them BF16
        if (not prefix.startswith("dfly.") or "wo_a" in prefix or prefix.endswith(".gate")
                or type(layer).__name__ == "GateLinear" or w is None or w.dtype != torch.bfloat16
                or w.dim() != 2 or w.shape[0] % 32 or w.shape[1] % 32):
            return
        layer.strix_w8, layer.strix_s8 = _quant_fp8_blocks(w.data)
        layer.weight = None
        log.info("strix dfly w8: %s %s -> FP8 32x32 blocks", prefix, tuple(w.shape))

    def apply(self, layer, x, bias=None):
        if getattr(layer, "strix_w8", None) is not None:
            return torch.ops.strix.w8_linear(x, layer.strix_w8, 0, layer.strix_s8, 2, 32, 32, bias)
        return orig_apply(self, layer, x, bias)

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply
    cls._strix_dfly_w8 = True
