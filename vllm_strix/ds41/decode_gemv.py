# SPDX-License-Identifier: Apache-2.0
"""Decode-time small GEMMs for DeepSeek-V4.1 on gfx1151, routed to strix::gemv_skinny.

At batch <= 8, hipBLASLt runs these with poor kernels on RDNA 3.5 (measured on the 4-layer mini under
full CUDA graphs): the mHC hc_fn projection (24 x 20480, fp32) ~222 us per seam, the MoE router
(384 x 5120, bf16 -> fp32) ~196 us. The skinny GEMV splits K across blocks and accumulates in fp32
like the original (fp32 inputs stay fp32), so results match to rounding order.

mhc_pre_delayed_torch below is adapted from vllm/model_executor/kernels/mhc/torch.py (vLLM project,
Apache-2.0); only the hc_fn projection changes. Also sets the INT8 output head for V4.1, whose
lm_head is built without a quant config (VLLM_STRIX_LMHEAD_W8=0 keeps BF16).
"""
from __future__ import annotations

import os

import torch

import vllm_strix.ops  # noqa: F401  (torch.ops.strix.gemv_skinny)
from vllm_strix.ops import SKINNY_MAX_M


def _mixes(x: torch.Tensor, fn: torch.Tensor) -> torch.Tensor:
    if x.shape[0] <= SKINNY_MAX_M and fn.dtype in (torch.float32, torch.bfloat16):
        return torch.ops.strix.gemv_skinny(x, fn, False)
    return x @ fn.t()


def mhc_pre_delayed_torch(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                          hc_post_mult_value, sinkhorn_repeat, pre_mix=None, x=None):
    hc_mult = residual.shape[1]
    x = (residual.flatten(1) if x is None else x).float()
    mixes = _mixes(x, fn) * torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + hc_pre_eps
    post = torch.sigmoid(mixes[:, hc_mult:2 * hc_mult] * hc_scale[1] + hc_base[hc_mult:2 * hc_mult]) * hc_post_mult_value
    comb = mixes[:, 2 * hc_mult:].view(-1, hc_mult, hc_mult) * hc_scale[2]
    comb = comb + hc_base[2 * hc_mult:].view(1, hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + hc_sinkhorn_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    layer_input = (residual[:, 0] if pre_mix is None
                   else (pre_mix.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype))
    return post.unsqueeze(-1), comb, layer_input, pre


def patch_decode_gemv() -> None:
    if os.environ.get("VLLM_STRIX_DS41_GEMV", "1") != "1":
        return
    import vllm.model_executor.kernels.mhc as mk

    mk.mhc_pre_delayed_torch = mhc_pre_delayed_torch

    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    if not getattr(GateLinear.forward, "_strix", False):
        orig = GateLinear.forward

        def forward(self, x):
            if (x.dim() == 2 and x.shape[0] <= SKINNY_MAX_M and x.dtype == torch.bfloat16
                    and self.weight.dtype in (torch.bfloat16, torch.float32) and getattr(self, "is_unquantized", True)
                    and getattr(self, "bias", None) is None):
                want_bf16 = self.out_dtype == torch.bfloat16 or (self.out_dtype is None
                                                                 and self.weight.dtype == torch.bfloat16)
                out = torch.ops.strix.gemv_skinny(x, self.weight, want_bf16)
                return self._return(out) if hasattr(self, "_return") else (out, None)
            return orig(self, x)

        forward._strix = True
        GateLinear.forward = forward

    # Unquantized BF16 linears at decode/verify batch sizes (compressor wkv/wgate, indexer weights_proj/wk, ...):
    # hipBLASLt picks poor kernels for M <= 8 on gfx1151; strix::gemv_skinny streams the weight once.
    if os.environ.get("VLLM_STRIX_DS41_BF16_SKINNY", "0") == "1":
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        if not getattr(UnquantizedLinearMethod.apply, "_strix", False):
            orig_apply = UnquantizedLinearMethod.apply

            def apply(self, layer, x, bias=None):
                w = layer.weight
                if (bias is None and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and w.dim() == 2
                        and x.shape[-1] == w.shape[1] and w.shape[1] % 256 == 0):
                    x2 = x.reshape(-1, x.shape[-1])
                    if 0 < x2.shape[0] <= SKINNY_MAX_M:
                        return torch.ops.strix.gemv_skinny(x2, w, True).reshape(*x.shape[:-1], w.shape[0])
                return orig_apply(self, layer, x, bias)

            apply._strix = True
            UnquantizedLinearMethod.apply = apply

    from vllm.models.deepseek_v41.amd import model as am

    cls = am.DeepseekV41LLMForCausalLM
    if not getattr(cls.__init__, "_strix", False):
        orig_init = cls.__init__

        def __init__(self, *a, **kw):
            orig_init(self, *a, **kw)
            head = getattr(self, "lm_head", None)
            if head is not None and hasattr(head, "quant_method"):
                from vllm_strix.quant.w8 import maybe_lm_head

                head.quant_method = maybe_lm_head(head, head.quant_method)

        __init__._strix = True
        cls.__init__ = __init__
