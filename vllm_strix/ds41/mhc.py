# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 mHC seams on gfx1151 through strix::mhc_seam (csrc/kernels/mhc.hip) at decode batch sizes.

vLLM picks TileLang mHC kernels written for wave64 on gfx1151, so vllm_strix.ds41 switches to its torch
reference, which costs ~120 small kernels per seam. For T <= VLLM_STRIX_MHC_MAX_T (default 64) and the
usual layout (bf16 streams, 4 copies, fp32 hc_fn, bf16 norm weight) the delayed seam (post-mix, projections,
Sinkhorn, collapse, RMSNorm) and the standalone post run as two fused kernels; anything else stays on the
reference path. VLLM_STRIX_DS41_MHC=0 disables it.
"""
from __future__ import annotations

import os

import torch

import vllm_strix.ops  # noqa: F401
from vllm_strix.ops import MHC_MAX_T


def _ok(residual, fn, norm_weight):
    return (residual.dim() == 3 and residual.shape[1] == 4 and residual.dtype == torch.bfloat16
            and 0 < residual.shape[0] <= MHC_MAX_T and fn.dtype == torch.float32 and fn.is_contiguous()
            and fn.shape == (24, 4 * residual.shape[2])
            and (norm_weight is None or norm_weight.dtype == torch.bfloat16))


def patch_mhc() -> None:
    if os.environ.get("VLLM_STRIX_DS41_MHC", "1") != "1":
        return
    from vllm.model_executor.layers import mhc as m

    pre_cls, post_cls = m.MHCPreDelayedOp, m.MHCPostOp
    if getattr(pre_cls.forward_native, "_strix", False):
        return
    orig_pre, orig_post = pre_cls.forward_native, post_cls.forward_native

    def pre_forward(self, residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
                    sinkhorn_repeat, pre_mix=None, x=None, norm_weight=None, norm_eps=1e-6, sublayer_out=None,
                    post_layer_mix=None, comb_res_mix=None):
        if x is None and _ok(residual, fn, norm_weight) and hc_scale.dtype == torch.float32:
            res_new, post, comb, li, pre = torch.ops.strix.mhc_seam(
                residual, sublayer_out, post_layer_mix, comb_res_mix, fn, pre_mix, hc_scale, hc_base, norm_weight,
                float(rms_eps), float(hc_pre_eps), float(hc_sinkhorn_eps), float(hc_post_mult_value), float(norm_eps),
                int(sinkhorn_repeat), True)
            return (res_new if sublayer_out is not None else residual), post.unsqueeze(-1), comb, li, pre
        return orig_pre(self, residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                        hc_post_mult_value, sinkhorn_repeat, pre_mix, x, norm_weight, norm_eps, sublayer_out,
                        post_layer_mix, comb_res_mix)

    def post_forward(self, x, residual, post_layer_mix, comb_res_mix):
        if (residual.dim() == 3 and residual.shape[1] == 4 and residual.dtype == torch.bfloat16
                and 0 < residual.shape[0] <= MHC_MAX_T and x.dtype == torch.bfloat16):
            dummy = torch.empty(0, dtype=torch.float32, device=x.device)
            res_new, *_ = torch.ops.strix.mhc_seam(residual, x, post_layer_mix, comb_res_mix, dummy, None, dummy, dummy,
                                                   None, 0.0, 0.0, 0.0, 0.0, 0.0, 0, False)
            return res_new
        return orig_post(self, x, residual, post_layer_mix, comb_res_mix)

    pre_forward._strix = True
    pre_cls.forward_native = pre_forward
    post_cls.forward_native = post_forward
