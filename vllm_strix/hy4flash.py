# SPDX-License-Identifier: Apache-2.0
"""ROCm / gfx1151 adapter for Tencent HY4-Flash (`vllm.models.hy_v4_flash`) and its DFly2 drafter.

1. Lifts the two gfx950-only guards (`HYV4FlashAttention.__init__` and
   `HYV4DFlySpeculatorConfig.verify_platform`) on gfx1151 (which already has OCP FP8 E4M3FN).
2. Provides a pure-Triton WMMA ragged sparse MLA kernel with native learnable attention sinks
   for `ROCMAiterMLASparseImpl._forward_mla` when AITER is disabled (`gfx1151`), covering
   `FlashSparseBackend`, `FlashSWABackend`, `HYV4AiterMLASparseBackend` (DFly2), and
   `glm5next` sparse MLA layers.
3. Wires `FlashCompressedIndexer.rocm_fp8_paged_mqa_logits` to `strix::indexer_logits`
   (24-31x WMMA paged FP8 MQA logits on gfx1151).

Cleanly no-ops on vLLM builds that do not ship `vllm.models.hy_v4_flash`.
"""

from __future__ import annotations

import logging
import os
from functools import wraps

import torch

logger = logging.getLogger(__name__)
_REGISTERED = False


def _make_triton_sparse_mla():
    import triton
    import triton.language as tl

    @triton.jit
    def _ragged_sparse_mla_kernel(
        Q,
        KV,
        INDICES,
        INDPTR,
        SINKS,
        OUT,
        LSE,
        stride_qt,
        stride_qh,
        stride_kv,
        stride_ot,
        stride_oh,
        stride_lt,
        scale,
        H: tl.constexpr,
        NOPE_DIM: tl.constexpr,
        ROPE_DIM: tl.constexpr,
        HAS_SINKS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tok = tl.program_id(0)
        hb = tl.program_id(1)
        offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = offs_h < H

        k_start = tl.load(INDPTR + tok)
        k_end = tl.load(INDPTR + tok + 1)

        offs_nope = tl.arange(0, NOPE_DIM)

        # Load Q_nope [BLOCK_H, NOPE_DIM] and optional Q_rope [BLOCK_H, ROPE_DIM] in bf16.
        q_base = Q + tok.to(tl.int64) * stride_qt
        q_nope = tl.load(
            q_base + offs_h[:, None] * stride_qh + offs_nope[None, :],
            mask=h_mask[:, None],
            other=0.0,
        )
        if ROPE_DIM > 0:
            offs_rope = tl.arange(0, ROPE_DIM)
            q_rope = tl.load(
                q_base + offs_h[:, None] * stride_qh + (NOPE_DIM + offs_rope)[None, :],
                mask=h_mask[:, None],
                other=0.0,
            )

        # Online softmax state in fp32 (natural-log space for direct sink compatibility).
        if HAS_SINKS:
            m_i = tl.load(SINKS + offs_h, mask=h_mask, other=float("-inf")).to(tl.float32)
            l_i = tl.where(h_mask, 1.0, 0.0)
        else:
            m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
            l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, NOPE_DIM), dtype=tl.float32)

        k_offs = tl.arange(0, BLOCK_K)
        for k0 in range(k_start, k_end, BLOCK_K):
            kp = k0 + k_offs
            k_mask = kp < k_end
            slots = tl.load(INDICES + kp, mask=k_mask, other=0).to(tl.int64)
            valid = k_mask & (slots >= 0)
            safe_slots = tl.where(valid, slots, 0)

            # KV_nope [BLOCK_K, NOPE_DIM], optional KV_rope [BLOCK_K, ROPE_DIM]
            kv_nope = tl.load(
                KV + safe_slots[:, None] * stride_kv + offs_nope[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            # Scores = (Q_nope @ K_nope^T [+ Q_rope @ K_rope^T]) * scale
            qk = tl.dot(q_nope, tl.trans(kv_nope), out_dtype=tl.float32)
            if ROPE_DIM > 0:
                kv_rope = tl.load(
                    KV + safe_slots[:, None] * stride_kv + (NOPE_DIM + offs_rope)[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                qk = tl.dot(q_rope, tl.trans(kv_rope), acc=qk, out_dtype=tl.float32)
            qk = qk * scale
            qk = tl.where(valid[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            # Guard -inf - (-inf) -> NaN when an entire block is masked.
            alpha = tl.where(m_ij > float("-inf"), tl.exp(m_i - m_ij), 0.0)
            p = tl.where(valid[None, :], tl.exp(qk - m_ij[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(kv_nope.dtype), kv_nope, out_dtype=tl.float32)
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = acc * inv_l[:, None]
        lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))

        o_base = OUT + tok.to(tl.int64) * stride_ot
        tl.store(
            o_base + offs_h[:, None] * stride_oh + offs_nope[None, :],
            out.to(OUT.dtype.element_ty),
            mask=h_mask[:, None],
        )
        tl.store(LSE + tok.to(tl.int64) * stride_lt + offs_h, lse, mask=h_mask)

    def ragged_sparse_mla_bf16(
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        scale: float,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        sinks: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-Triton BF16 ragged sparse MLA with native learnable sinks."""
        num_tokens, num_heads, head_dim = q.shape
        assert head_dim == kv_lora_rank + qk_rope_head_dim
        kv_flat = kv_cache.reshape(-1, head_dim)
        out = torch.empty(
            (num_tokens, num_heads, kv_lora_rank),
            dtype=out_dtype or q.dtype,
            device=q.device,
        )
        lse = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=q.device)
        if num_tokens == 0:
            return out, lse
        has_sinks = sinks is not None
        sinks_t = sinks.float().contiguous() if has_sinks else lse
        indices = (
            paged_kv_indices
            if paged_kv_indices.dtype == torch.int32 and paged_kv_indices.is_contiguous()
            else paged_kv_indices.to(torch.int32).contiguous()
        )
        indptr = (
            paged_kv_indptr
            if paged_kv_indptr.dtype == torch.int32 and paged_kv_indptr.is_contiguous()
            else paged_kv_indptr.to(torch.int32).contiguous()
        )
        block_h = 16
        block_k = 32
        grid = (num_tokens, triton.cdiv(num_heads, block_h))
        _ragged_sparse_mla_kernel[grid](
            q,
            kv_flat,
            indices,
            indptr,
            sinks_t,
            out,
            lse,
            q.stride(0),
            q.stride(1),
            kv_flat.stride(0),
            out.stride(0),
            out.stride(1),
            lse.stride(0),
            float(scale),
            H=num_heads,
            NOPE_DIM=kv_lora_rank,
            ROPE_DIM=qk_rope_head_dim,
            HAS_SINKS=has_sinks,
            BLOCK_H=block_h,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )
        return out, lse

    return ragged_sparse_mla_bf16


_TRITON_SPARSE_MLA = None


def _get_triton_sparse_mla():
    global _TRITON_SPARSE_MLA
    if _TRITON_SPARSE_MLA is None:
        _TRITON_SPARSE_MLA = _make_triton_sparse_mla()
    return _TRITON_SPARSE_MLA


def _patch_sparse_mla_backend() -> None:
    """Route ROCMAiterMLASparseImpl._forward_mla to Triton on gfx1151 (when AITER is off)."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseBackend,
        ROCMAiterMLASparseImpl,
        ROCMAiterMLASparseMetadataBuilder,
    )

    if not getattr(ROCMAiterMLASparseBackend.supports_sink, "_strix_hy4", False):
        @classmethod
        def _supports_sink_gfx1151(cls) -> bool:
            return True

        _supports_sink_gfx1151.__func__._strix_hy4 = True
        ROCMAiterMLASparseBackend.supports_sink = _supports_sink_gfx1151

    # Skip AITER C++ persistent-metadata JIT compilation (module_mla_metadata) when AITER is off.
    if not getattr(ROCMAiterMLASparseMetadataBuilder.__init__, "_strix_hy4", False):
        orig_builder_init = ROCMAiterMLASparseMetadataBuilder.__init__

        @wraps(orig_builder_init)
        def _builder_init_gfx1151(self, *args, **kwargs):
            if rocm_aiter_ops.is_enabled():
                return orig_builder_init(self, *args, **kwargs)
            import aiter

            orig_info = getattr(aiter, "get_mla_metadata_info_v1", None)
            aiter.get_mla_metadata_info_v1 = lambda *a, **kw: ((0, torch.int32),) * 6
            try:
                orig_builder_init(self, *args, **kwargs)
            finally:
                if orig_info is not None:
                    aiter.get_mla_metadata_info_v1 = orig_info
            self._use_persistent_metadata = False

        _builder_init_gfx1151._strix_hy4 = True
        ROCMAiterMLASparseMetadataBuilder.__init__ = _builder_init_gfx1151

    if not getattr(ROCMAiterMLASparseImpl.__init__, "_strix_hy4", False):
        orig_impl_init = ROCMAiterMLASparseImpl.__init__

        @wraps(orig_impl_init)
        def _impl_init_gfx1151(self, *args, **kwargs):
            orig_impl_init(self, *args, **kwargs)
            if not rocm_aiter_ops.is_enabled():
                # gfx1151 has no CDNA flash_attn_gpu.varlen_fwd binary; route short prefills through
                # our native WMMA strix::sparse_mla_bf16 top-k MQA path too.
                self.supports_dense_mha_prefill = False

        _impl_init_gfx1151._strix_hy4 = True
        ROCMAiterMLASparseImpl.__init__ = _impl_init_gfx1151

    if getattr(ROCMAiterMLASparseImpl._forward_mla, "_strix_hy4", False):
        return
    orig_forward_mla = ROCMAiterMLASparseImpl._forward_mla

    @wraps(orig_forward_mla)
    def _forward_mla_gfx1151(self, layer, q, kv_c_and_k_pe_cache, attn_metadata):
        if rocm_aiter_ops.is_enabled():
            return orig_forward_mla(self, layer, q, kv_c_and_k_pe_cache, attn_metadata)
        # q may have been padded by AiterMLAHelper.get_mla_padded_q(self.num_heads, q).
        q_active = q[:, : self.num_heads].contiguous()
        use_hip = (
            os.environ.get("VLLM_STRIX_SPARSE_MLA_HIP", "1") != "0"
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim in (0, 64)
            and q_active.dtype == torch.bfloat16
            and kv_c_and_k_pe_cache.dtype == torch.bfloat16
            and (attn_metadata.attn_out_dtype in (None, torch.bfloat16))
        )

        def _run_mla(q_in):
            if use_hip:
                import vllm_strix.ops  # noqa: F401

                return torch.ops.strix.sparse_mla_bf16(
                    q_in,
                    kv_c_and_k_pe_cache,
                    attn_metadata.paged_kv_indices,
                    attn_metadata.paged_kv_indptr,
                    float(self.scale),
                    self.sinks,
                    0,
                )
            return _get_triton_sparse_mla()(
                q_in,
                kv_c_and_k_pe_cache,
                attn_metadata.paged_kv_indices,
                attn_metadata.paged_kv_indptr,
                self.scale,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                sinks=self.sinks,
                out_dtype=attn_metadata.attn_out_dtype,
            )

        n_indptr = int(attn_metadata.paged_kv_indptr.shape[0]) - 1
        if q_active.shape[0] <= n_indptr:
            return _run_mla(q_active)
        out = torch.zeros(
            (q_active.shape[0], self.num_heads, self.kv_lora_rank),
            dtype=attn_metadata.attn_out_dtype or q_active.dtype,
            device=q_active.device,
        )
        lse = torch.full(
            (q_active.shape[0], self.num_heads),
            float("-inf"),
            dtype=torch.float32,
            device=q_active.device,
        )
        if n_indptr > 0:
            o_act, l_act = _run_mla(q_active[:n_indptr])
            out[:n_indptr].copy_(o_act)
            lse[:n_indptr].copy_(l_act)
        return out, lse

    _forward_mla_gfx1151._strix_hy4 = True
    ROCMAiterMLASparseImpl._forward_mla = _forward_mla_gfx1151


def _patch_hy4_guards() -> None:
    """Lift the gfx950-only checks in HYV4FlashAttention and HYV4DFlySpeculatorConfig."""
    from vllm.models.hy_v4 import dfly_config as hy4_dfly_cfg
    from vllm.models.hy_v4_flash.amd import attention as hy4f_attn
    from vllm.models.hy_v4_flash.amd import compressed_indexer as hy4f_idx
    from vllm.platforms import current_platform
    import vllm.platforms.rocm as rocm_plat

    # 1) HYV4FlashAttention.__init__: bypass the single on_gfx950() check on gfx1151.
    if not getattr(hy4f_attn.HYV4FlashAttention.__init__, "_strix_hy4", False):
        orig_init = hy4f_attn.HYV4FlashAttention.__init__

        @wraps(orig_init)
        def _init_allow_gfx1151(self, *args, **kwargs):
            orig_on_gfx950 = rocm_plat.on_gfx950
            rocm_plat.on_gfx950 = lambda: True
            try:
                return orig_init(self, *args, **kwargs)
            finally:
                rocm_plat.on_gfx950 = orig_on_gfx950

        _init_allow_gfx1151._strix_hy4 = True
        hy4f_attn.HYV4FlashAttention.__init__ = _init_allow_gfx1151

    # 2) HYV4DFlySpeculatorConfig: allow gfx1151 (BF16 KV check preserved) and strix_fp8 alias.
    if not getattr(hy4_dfly_cfg.HYV4DFlySpeculatorConfig.verify_platform, "_strix_hy4", False):
        @classmethod
        def _verify_platform_gfx1151(cls, spec) -> None:
            if not current_platform.is_rocm():
                return
            hy4_dfly_cfg.verify_rocm_dfly_kv_cache_dtype(spec.kv_cache_dtype)

        _verify_platform_gfx1151.__func__._strix_hy4 = True
        hy4_dfly_cfg.HYV4DFlySpeculatorConfig.verify_platform = _verify_platform_gfx1151

    if not getattr(hy4_dfly_cfg.HYV4DFlySpeculatorConfig.adapt_draft_model_config, "_strix_hy4", False):
        orig_adapt = hy4_dfly_cfg.HYV4DFlySpeculatorConfig.adapt_draft_model_config.__func__

        @classmethod
        def _adapt_allow_strix_fp8(cls, spec) -> None:
            target, draft = spec.target_model_config, spec.draft_model_config
            tq, dq = target.quantization, draft.quantization
            if tq == "strix_fp8":
                target.quantization = "fp8"
            if dq == "strix_fp8":
                draft.quantization = "fp8"
            try:
                return orig_adapt(cls, spec)
            finally:
                target.quantization = tq
                draft.quantization = dq

        _adapt_allow_strix_fp8.__func__._strix_hy4 = True
        hy4_dfly_cfg.HYV4DFlySpeculatorConfig.adapt_draft_model_config = _adapt_allow_strix_fp8

    # 2b) HYV4DFlyAttention._resolve_sink_backend: return HYV4AiterMLASparseBackend even with AITER off
    #     (our _forward_mla_gfx1151 Triton kernel handles it with native learnable sinks).
    from vllm.models.hy_v4.amd import dfly as hy4_amd_dfly
    from vllm.models.hy_v4.amd.aiter_mla_sparse import HYV4AiterMLASparseBackend

    if not getattr(hy4_amd_dfly.HYV4DFlyAttention._resolve_sink_backend, "_strix_hy4", False):
        def _resolve_sink_gfx1151(self, kv_cache_dtype: str):
            return HYV4AiterMLASparseBackend

        _resolve_sink_gfx1151._strix_hy4 = True
        hy4_amd_dfly.HYV4DFlyAttention._resolve_sink_backend = _resolve_sink_gfx1151

    # 3) Wire FlashCompressedIndexer's imported rocm_fp8_paged_mqa_logits to strix::indexer_logits.
    from vllm_strix.ds41.patches import patch_indexer_logits
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mla_ops

    patch_indexer_logits()
    hy4f_idx.rocm_fp8_paged_mqa_logits = mla_ops.rocm_fp8_paged_mqa_logits

    # 4) Mark HYV4FlashMoE.routed_expert_up_proj (bias-free ReplicatedLinear) as reduce_commutative
    #    so MoERunner skips 41 redundant pre-transform USB4 all-reduces per step (mathematically exact).
    if os.environ.get("VLLM_STRIX_HY4_COMMUTATIVE_UP", "1") != "0":
        from vllm.models.hy_v4_flash.amd import moe as hy4f_moe

        if not getattr(hy4f_moe.HYV4FlashMoE.__init__, "_strix_hy4", False):
            orig_moe_init = hy4f_moe.HYV4FlashMoE.__init__

            @wraps(orig_moe_init)
            def _moe_init_commutative(self, *args, **kwargs):
                orig_moe_init(self, *args, **kwargs)
                up = getattr(self, "routed_expert_up_proj", None)
                if up is not None and getattr(up, "bias", None) is None:
                    up.reduce_commutative = True

            _moe_init_commutative._strix_hy4 = True
            hy4f_moe.HYV4FlashMoE.__init__ = _moe_init_commutative


def register() -> None:
    """Install ROCm/gfx1151 HY4-Flash patches if `vllm.models.hy_v4_flash` is present."""
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_STRIX_HY4FLASH", "1") == "0":
        return
    try:
        import vllm.models.hy_v4_flash  # noqa: F401
    except ImportError:
        return

    _patch_sparse_mla_backend()
    _patch_hy4_guards()
    _REGISTERED = True
    logger.info("vllm_strix: registered ROCm/gfx1151 HY4-Flash adapter (sparse MLA + sinks + DFly2 + WMMA indexer)")
