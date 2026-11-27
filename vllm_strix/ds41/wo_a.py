# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 grouped output projection wo_a kept in FP8 (MXFP8 32x32 blocks) on gfx1151.

vLLM's ROCm path dequantises wo_a to a cached BF16 copy (2x the decode bytes, +1.3 GB per rank) and runs
an einsum through hipBLASLt (~164 us per layer at batch 1 on the 4-layer mini). Here wo_a keeps its FP8
bytes (StrixMxfp8LinearMethod) and each of the rank's output groups is one strix::w8_linear call (GEMV at
decode, dequant + GEMM for prefill). The attention output arrives already inverse-rotated (vLLM passes
inverse_rope=False on this backend), so only the projection is replaced. VLLM_STRIX_DS41_WO_A=0 keeps
vLLM's path.
"""
from __future__ import annotations

import os

import torch

import vllm_strix.ops  # noqa: F401
from vllm_strix.ds41 import dense4

ENABLED = os.environ.get("VLLM_STRIX_DS41_WO_A", "1") == "1"


def patch_wo_a() -> None:
    if not ENABLED:
        return
    from vllm.models.deepseek_v41.amd import rocm as r

    cls = r.DeepseekV41ROCMAiterMLAAttention
    if getattr(cls._o_proj, "_strix", False):
        return
    orig = cls._o_proj

    def _o_proj(self, attn_out, positions):
        wo_a = self.wo_a
        if not isinstance(attn_out, torch.Tensor) or (getattr(wo_a, "strix_s", None) is None
                                                      and getattr(wo_a, "strix_w4", None) is None):
            return orig(self, attn_out, positions)
        G, R = self.n_local_groups, self.o_lora_rank
        o = attn_out[:, : self.n_local_heads, :]
        T = o.shape[0]
        og = o.reshape(T, G, -1)
        if getattr(wo_a, "strix_w4", None) is not None:  # VLLM_STRIX_DS41_DENSE4: INT4 g128 rows per group
            w4, s4, z4 = wo_a.strix_w4, wo_a.strix_s4, wo_a.strix_z4
            z = torch.stack([torch.ops.strix.w4_linear(og[:, g], w4[g * R:(g + 1) * R], s4[g * R:(g + 1) * R],
                                                       z4[g * R:(g + 1) * R], 2, 128, None) for g in range(G)], dim=1)
            return self._wo_b_after_wo_a(z.flatten(1))
        c = dense4.calib()
        if c is not None:
            for g in range(G):
                c.observe(wo_a, f"{getattr(wo_a, 'prefix', '')}#g{g}", og[:, g], (g * R, (g + 1) * R))
        bn = wo_a.strix_bn
        w, s = wo_a.weight, wo_a.strix_s
        z = torch.stack([torch.ops.strix.w8_linear(og[:, g], w[g * R:(g + 1) * R], 0, s[g * R // bn:(g + 1) * R // bn],
                                                   2, bn, 32, None) for g in range(G)], dim=1)
        return self._wo_b_after_wo_a(z.flatten(1))

    _o_proj._strix = True
    cls._o_proj = _o_proj
