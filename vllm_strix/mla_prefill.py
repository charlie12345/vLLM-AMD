# SPDX-License-Identifier: Apache-2.0
"""RDNA 3.5 (gfx1151) Triton MLA prefill backend for vLLM's FlashAttnMLAPrefillBackend.

Stock ROCm wheels ship CDNA-only `flash_attn_gpu.varlen_fwd` binaries that abort on gfx1151
(`device kernel image is invalid`). Dense MLA models (BailingMoeV3 / LingSante-3.1-flash,
DeepSeek-V3/R1, etc.) route prefill through `FlashAttnMLAPrefillBackend._flash_attn_varlen_diff_headdims`.

This module patches `_flash_attn_varlen_diff_headdims` on gfx1151 to a native Triton
FlashAttention-2 kernel that natively handles split Q/K head dims (`D_nope=128, D_rope=64`,
`D_v=128`) without zero-padding to 256, supports ragged `cu_seqlens_q`/`cu_seqlens_k`,
causal and unmasked context-chunk modes, and returns natural-log FP32 LSE `[H, T_q]`
matching `triton_merge_attn_states`.

Set `VLLM_STRIX_MLA_PREFILL=0` to disable.
"""

from __future__ import annotations

import logging
import math
import os
from functools import wraps

import torch

logger = logging.getLogger("vllm.strix.mla_prefill")

_PATCHED = False
_TRITON_FN = None


def _get_triton_mla_prefill():
    global _TRITON_FN
    if _TRITON_FN is not None:
        return _TRITON_FN

    import triton
    import triton.language as tl

    @triton.jit
    def _mla_prefill_diff_dim_kernel(
        Q,
        K,
        V,
        Out,
        LSE,
        cu_seqlens_q,
        cu_seqlens_k,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_ot,
        stride_oh,
        stride_lse_h,
        stride_lse_t,
        sm_scale,
        D_NOPE: tl.constexpr,
        D_ROPE: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        RETURN_LSE: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        q_start = tl.load(cu_seqlens_q + pid_b)
        q_end = tl.load(cu_seqlens_q + pid_b + 1)
        q_len = q_end - q_start
        m_start = pid_m * BLOCK_M
        if m_start >= q_len:
            return

        k_start = tl.load(cu_seqlens_k + pid_b)
        k_end = tl.load(cu_seqlens_k + pid_b + 1)
        k_len = k_end - k_start

        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < q_len
        offs_dn = tl.arange(0, D_NOPE)
        offs_dv = tl.arange(0, D_V)

        q_base = Q + (q_start + offs_m[:, None]) * stride_qt + pid_h * stride_qh
        q_nope = tl.load(q_base + offs_dn[None, :], mask=mask_m[:, None], other=0.0)
        if D_ROPE > 0:
            offs_dr = tl.arange(0, D_ROPE)
            q_rope = tl.load(
                q_base + D_NOPE + offs_dr[None, :], mask=mask_m[:, None], other=0.0
            )

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D_V], dtype=tl.float32)

        # Multiply by log2(e) once so online softmax uses fast hardware exp2.
        qk_scale_log2 = sm_scale * 1.4426950408889634
        n_limit = k_len
        if IS_CAUSAL:
            # Standard bottom-right causal mask when q_len <= k_len (or diagonal when q_len == k_len).
            causal_offset = k_len - q_len
            max_m = tl.minimum(m_start + BLOCK_M, q_len)
            n_limit = tl.minimum(k_len, causal_offset + max_m)
        else:
            causal_offset = 0

        for n_start in range(0, n_limit, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < k_len
            k_base = K + (k_start + offs_n[:, None]) * stride_kt + pid_h * stride_kh
            k_nope = tl.load(k_base + offs_dn[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q_nope, tl.trans(k_nope))
            if D_ROPE > 0:
                k_rope = tl.load(
                    k_base + D_NOPE + offs_dr[None, :], mask=mask_n[:, None], other=0.0
                )
                qk += tl.dot(q_rope, tl.trans(k_rope))
            qk = qk * qk_scale_log2

            if IS_CAUSAL:
                valid = mask_n[None, :] & (offs_n[None, :] <= (offs_m[:, None] + causal_offset))
            else:
                valid = mask_n[None, :]
            qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            # Guard all -inf rows (e.g. empty k_len) from NaN.
            safe_m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - safe_m_new))
            p = tl.where(valid, tl.math.exp2(qk - safe_m_new[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_base = V + (k_start + offs_n[:, None]) * stride_vt + pid_h * stride_vh
            v = tl.load(v_base + offs_dv[None, :], mask=mask_n[:, None], other=0.0)
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_val = (acc * inv_l[:, None]).to(Out.dtype.element_ty)
        o_base = Out + (q_start + offs_m[:, None]) * stride_ot + pid_h * stride_oh
        tl.store(o_base + offs_dv[None, :], out_val, mask=mask_m[:, None])

        if RETURN_LSE:
            # Convert base-2 log-sum-exp back to natural log for merge_attn_states.
            lse_val = tl.where(
                l_i > 0.0,
                m_i * 0.6931471805599453 + tl.log(l_i),
                float("-inf"),
            )
            tl.store(
                LSE + pid_h * stride_lse_h + (q_start + offs_m) * stride_lse_t,
                lse_val,
                mask=mask_m,
            )

    def run_triton_mla_prefill(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        softmax_scale: float,
        causal: bool,
        return_softmax_lse: bool,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        total_q, num_heads, d_qk = q.shape
        d_v = v.shape[-1]
        d_nope = 128 if d_qk == 192 else (1 << (d_qk.bit_length() - 1))
        d_rope = d_qk - d_nope
        if d_rope > 0 and (d_rope & (d_rope - 1)) != 0:
            raise ValueError(f"strix mla_prefill: unsupported d_qk={d_qk}")
        if (d_v & (d_v - 1)) != 0:
            raise ValueError(f"strix mla_prefill: unsupported d_v={d_v}")

        if out is None:
            out = torch.empty((total_q, num_heads, d_v), dtype=q.dtype, device=q.device)
        if return_softmax_lse:
            lse = torch.empty((num_heads, total_q), dtype=torch.float32, device=q.device)
        else:
            lse = torch.empty((1, 1), dtype=torch.float32, device=q.device)

        batch_size = int(cu_seqlens_q.shape[0]) - 1
        if total_q > 0 and batch_size > 0 and max_seqlen_q > 0:
            # Benchmarked on gfx1151 (D_nope=128, D_rope=64, D_v=128):
            # BM=64, BN=32, num_warps=4, num_stages=1 is 2.54x faster at 4K causal
            # and 3.65x faster at 4Kx16K context vs BM=64, BN=64, num_stages=2.
            block_m = 64
            block_n = 32
            grid = (triton.cdiv(max_seqlen_q, block_m), num_heads, batch_size)
            _mla_prefill_diff_dim_kernel[grid](
                q,
                k,
                v,
                out,
                lse,
                cu_seqlens_q,
                cu_seqlens_k,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                lse.stride(1),
                float(softmax_scale),
                D_NOPE=d_nope,
                D_ROPE=d_rope,
                D_V=d_v,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                IS_CAUSAL=bool(causal),
                RETURN_LSE=bool(return_softmax_lse),
                num_warps=4,
                num_stages=1,
            )
        if return_softmax_lse:
            return out, lse
        return out

    _TRITON_FN = run_triton_mla_prefill
    return _TRITON_FN


def register() -> None:
    """Patch FlashAttnMLAPrefillBackend on gfx1151 to use our Triton diff-headdim MLA prefill."""
    global _PATCHED
    if _PATCHED or os.environ.get("VLLM_STRIX_MLA_PREFILL", "1") == "0":
        return
    from vllm_strix.platform import _has_gfx1151

    if not _has_gfx1151():
        return
    try:
        from vllm.v1.attention.backends.mla.prefill import flash_attn as fa_mla
    except ImportError:
        return

    cls = fa_mla.FlashAttnPrefillBackend
    if getattr(cls, "_strix_mla_prefill", False):
        _PATCHED = True
        return

    orig_diff = cls._flash_attn_varlen_diff_headdims
    orig_init = cls.__init__

    @wraps(orig_init)
    def _init_gfx1151(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        # Our Triton kernel handles (d_qk=192, d_v=128) natively without padding V to 192.
        self.requires_v_padding = False

    @wraps(orig_diff)
    def _diff_gfx1151(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_softmax_lse: bool = False,
        softmax_scale: float | None = None,
        out: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        **kwargs,
    ):
        assert output_scale is None, "strix mla_prefill: FP8 output_scale not supported"
        scale = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(q.shape[-1]))
        fn = _get_triton_mla_prefill()
        return fn(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=kwargs["cu_seqlens_q"],
            cu_seqlens_k=kwargs["cu_seqlens_k"],
            max_seqlen_q=int(kwargs["max_seqlen_q"]),
            softmax_scale=scale,
            causal=bool(kwargs.get("causal", False)),
            return_softmax_lse=bool(return_softmax_lse),
            out=out,
        )

    cls.__init__ = _init_gfx1151
    cls._flash_attn_varlen_diff_headdims = _diff_gfx1151
    cls._strix_mla_prefill = True
    _PATCHED = True
    logger.info("vllm-strix: patched FlashAttnMLAPrefillBackend with gfx1151 Triton diff-headdim MLA prefill")
