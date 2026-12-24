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

import os
from functools import wraps

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.strix.hy4flash")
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


def _patch_compressed_tensors_w4a8() -> None:
    """Wire CompressedTensorsW4A8Fp8 MoE & Linear (HY4.1-Flash-INT4) to gfx1151 W4A16 HIP kernels.

    compressed-tensors pack-quantized symmetric INT4 stores 8 LSB-first uint4b8 nibbles (val = (q-8)*s)
    per int32 along K, which viewed as uint8 [..., N, K//2] is bit-for-bit identical to strix::moe_w4
    (zmode=0), strix::moe_wmma (bfmt=0, zmode=0), and strix::w4_linear (zmode=0) with zero repacking.
    """
    import vllm_strix.ops  # noqa: F401

    # 1) Routed MoE: CompressedTensorsW4A8Fp8MoEMethod -> strix::moe_w4 (decode) / moe_wmma (prefill).
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
            compressed_tensors_moe_w4a8_fp8 as ct_w4a8_moe,
        )
    except ImportError:
        ct_w4a8_moe = None

    if ct_w4a8_moe is not None and not getattr(
        ct_w4a8_moe.CompressedTensorsW4A8Fp8MoEMethod, "_strix_w4a8", False
    ):
        from vllm.model_executor.layers.fused_moe.config import (
            FUSED_MOE_UNQUANTIZED_CONFIG,
        )
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
            CompressedTensorsMoEMethod,
        )
        from vllm.model_executor.utils import move_parameter

        cls = ct_w4a8_moe.CompressedTensorsW4A8Fp8MoEMethod

        def _w4a8_moe_init(self, weight_quant, input_quant, moe, layer_name: str | None = None):
            CompressedTensorsMoEMethod.__init__(self, moe)
            self.weight_quant = weight_quant
            self.input_quant = input_quant
            self.group_size = self.weight_quant.group_size
            self.num_bits = self.weight_quant.num_bits
            self.packed_factor = 32 // self.num_bits
            assert self.weight_quant.symmetric, "Only symmetric quantization is supported for W4A8 MoE"
            assert self.group_size == 128, "Only group size 128 supported for W4A8 MoE"
            self.w4a8_backend = None
            self.moe_kernel = None

        def _w4a8_moe_process(self, layer) -> None:
            move_parameter(layer, "w13_weight_packed", "w13_weight")
            move_parameter(layer, "w2_weight_packed", "w2_weight")
            layer.strix_w13 = layer.w13_weight.data.contiguous().view(torch.uint8)
            layer.strix_w2 = layer.w2_weight.data.contiguous().view(torch.uint8)
            layer.strix_s13 = layer.w13_weight_scale.data.contiguous()
            layer.strix_s2 = layer.w2_weight_scale.data.contiguous()
            self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

        def _w4a8_moe_quant_cfg(self, layer):
            return FUSED_MOE_UNQUANTIZED_CONFIG

        def _w4a8_moe_apply(
            self,
            layer,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts,
            shared_experts_input: torch.Tensor | None,
        ) -> torch.Tensor:
            if getattr(layer, "apply_router_weight_on_input", False):
                raise NotImplementedError("strix w4a8 moe: apply_router_weight_on_input is not supported")
            limit = float(
                getattr(layer, "swiglu_limit", None)
                or getattr(self.moe, "swiglu_limit", 0.0)
                or 0.0
            )
            s13 = layer.strix_s13 if layer.strix_s13.dtype == x.dtype else layer.strix_s13.to(x.dtype)
            s2 = layer.strix_s2 if layer.strix_s2.dtype == x.dtype else layer.strix_s2.to(x.dtype)
            if x.shape[0] > vllm_strix.ops.MOE_MAX_T:
                return torch.ops.strix.moe_wmma(
                    x,
                    topk_weights,
                    topk_ids,
                    layer.strix_w13,
                    s13,
                    None,
                    layer.strix_w2,
                    s2,
                    None,
                    layer.expert_map,
                    layer.global_num_experts,
                    0,  # bfmt=0: int4 NK4
                    0,  # zmode=0: symmetric uint4b8 (zero=8)
                    self.group_size,
                    128,
                    128,
                    -1,
                    swiglu_limit=limit,
                )
            return torch.ops.strix.moe_w4(
                x,
                topk_weights,
                topk_ids,
                layer.strix_w13,
                s13,
                None,
                layer.strix_w2,
                s2,
                None,
                layer.expert_map,
                0,  # zmode=0: symmetric uint4b8 (zero=8)
                self.group_size,
                0,  # act=0: silu
                limit,
            )

        cls.__init__ = _w4a8_moe_init
        cls.process_weights_after_loading = _w4a8_moe_process
        cls.get_fused_moe_quant_config = _w4a8_moe_quant_cfg
        cls.apply = _w4a8_moe_apply
        cls.is_monolithic = property(lambda self: False)
        cls._strix_w4a8 = True
        logger.info("vllm_strix: wired CompressedTensorsW4A8Fp8MoEMethod -> strix::moe_w4 / moe_wmma (zmode=0)")

    # 2) Linear: CompressedTensorsW4A8Fp8 (e.g. DFly2.1 logit_correction) -> strix::w4_linear (zmode=0).
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a8_fp8 as ct_w4a8_lin,
        )
    except ImportError:
        ct_w4a8_lin = None

    if ct_w4a8_lin is not None and not getattr(
        ct_w4a8_lin.CompressedTensorsW4A8Fp8, "_strix_w4a8", False
    ):
        from vllm.distributed.utils import verify_group_size_divides_partition
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_repeat_scales_on_all_ranks,
        )
        from vllm.model_executor.parameter import (
            BasevLLMParameter,
            ChannelQuantScaleParameter,
            GroupQuantScaleParameter,
            PackedvLLMParameter,
        )

        lcls = ct_w4a8_lin.CompressedTensorsW4A8Fp8

        def _w4a8_lin_create(
            self,
            layer: torch.nn.Module,
            output_size: int,
            input_size: int,
            output_partition_sizes: list[int],
            input_size_per_partition: int,
            params_dtype: torch.dtype,
            weight_loader,
            **kwargs,
        ):
            output_size_per_partition = sum(output_partition_sizes)
            group_size = self.group_size if self.group_size != -1 else input_size
            row_parallel = input_size != input_size_per_partition
            partition_scales = not marlin_repeat_scales_on_all_ranks(self.group_size, row_parallel)
            scales_size = input_size // group_size
            if partition_scales:
                verify_group_size_divides_partition(input_size_per_partition, group_size)
                scales_size = input_size_per_partition // group_size

            weight = PackedvLLMParameter(
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
                packed_factor=self.pack_factor,
                packed_dim=1,
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition // self.pack_factor,
                    dtype=torch.int32,
                ),
            )
            weight_scale_args = {
                "weight_loader": weight_loader,
                "data": torch.empty(
                    output_size_per_partition,
                    scales_size,
                    dtype=params_dtype,
                ),
            }
            if not partition_scales:
                weight_scale = ChannelQuantScaleParameter(output_dim=0, **weight_scale_args)
            else:
                weight_scale = GroupQuantScaleParameter(
                    output_dim=0, input_dim=1, **weight_scale_args
                )
            weight_shape = BasevLLMParameter(
                data=torch.empty(2, dtype=torch.int64), weight_loader=weight_loader
            )
            layer.register_parameter("weight_packed", weight)
            layer.register_parameter("weight_scale", weight_scale)
            layer.register_parameter("weight_shape", weight_shape)
            layer.strix_w4a8_group = group_size

        def _w4a8_lin_process(self, layer: torch.nn.Module) -> None:
            layer.strix_w = layer.weight_packed.data.contiguous().view(torch.uint8)
            layer.strix_s = layer.weight_scale.data.contiguous()

        def _w4a8_lin_apply(
            self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
        ) -> torch.Tensor:
            s = layer.strix_s
            if s.dtype != x.dtype:
                s = s.to(x.dtype)
                layer.strix_s = s
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(x.dtype)
            return torch.ops.strix.w4_linear(
                x, layer.strix_w, s, None, 0, layer.strix_w4a8_group, bias
            )

        lcls.create_weights = _w4a8_lin_create
        lcls.process_weights_after_loading = _w4a8_lin_process
        lcls.apply_weights = _w4a8_lin_apply
        lcls._strix_w4a8 = True
        logger.info("vllm_strix: wired CompressedTensorsW4A8Fp8 -> strix::w4_linear (zmode=0)")


def _wrap_row_parallel_pipe_hy41(mod: torch.nn.Module) -> bool:
    """Attach 4-chunk prefill GEMM + USB4 AR overlap to a HY4.1 RowParallelLinear (o_proj / L0 down_proj)."""
    from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod

    if not isinstance(mod, RowParallelLinear):
        return False
    if not (mod.reduce_results and mod.tp_size > 1 and mod.input_is_parallel and mod.bias is None):
        return False
    if getattr(mod, "_strix_ar_pipe", False):
        return False
    orig_forward = mod.forward

    def _piped_forward(input_):
        if hasattr(mod, "strix_w4"):
            out = torch.ops.strix.row_w4_ar(input_, mod.strix_w4, mod.strix_s4, mod.strix_z4, 2, 128, None)
        elif hasattr(mod, "strix_w"):
            out = torch.ops.strix.row_w8_ar(input_, mod.strix_w.view(torch.uint8), 1, mod.strix_s, 1, 1, 1, None)
        elif hasattr(mod, "strix_s") and hasattr(mod, "strix_bn") and hasattr(mod, "strix_bk"):
            w_attr = getattr(mod, "strix_w_attr", "weight")
            w = getattr(mod, w_attr, None)
            if w is not None:
                out = torch.ops.strix.row_w8_ar(input_, w, 0, mod.strix_s, 2, mod.strix_bn, mod.strix_bk, None)
            else:
                return orig_forward(input_)
        elif type(mod.quant_method) is UnquantizedLinearMethod:
            out = torch.ops.strix.row_bf16_ar(input_, mod.weight, None)
        else:
            return orig_forward(input_)
        if not mod.return_bias:
            return out
        return out, None

    mod.forward = _piped_forward
    mod._strix_ar_pipe = True
    return True


def _patch_hy41_adaptive_verification() -> None:
    """Enable DFly2.1 adaptive verification (trained confidence head + dense varlen grid) on HY4.1."""
    try:
        from vllm_strix.glm53_reap import _patch_sparse_mla_adaptive_verification
        from vllm_strix.glm54 import _patch_glm54_adaptive_verification

        _patch_sparse_mla_adaptive_verification()
        _patch_glm54_adaptive_verification()
    except Exception as e:
        logger.debug("vllm_strix: HY4.1 adaptive verification base patch skipped (%s)", e)

    try:
        from vllm.models.hy_v4_flash.common.indexpool_cache import IndexPoolMetadataBuilder

        if not getattr(IndexPoolMetadataBuilder, "_strix_adaptive_ver", False):
            @classmethod  # type: ignore[misc]
            def _get_varlen_max_qlen(cls, vllm_config, kv_cache_spec):
                spec_cfg = vllm_config.speculative_config
                if (
                    spec_cfg is not None
                    and getattr(spec_cfg, "enable_adaptive_verification", False)
                    and vllm_config.parallel_config.decode_context_parallel_size == 1
                ):
                    return 1 + vllm_config.num_speculative_tokens
                return None

            IndexPoolMetadataBuilder.get_varlen_cudagraph_max_query_len = _get_varlen_max_qlen
            IndexPoolMetadataBuilder._strix_adaptive_ver = True  # type: ignore[attr-defined]
            logger.info("vllm_strix: enabled IndexPoolMetadataBuilder varlen cudagraph support for adaptive verification")
    except Exception as e:
        logger.debug("vllm_strix: IndexPoolMetadataBuilder patch skipped (%s)", e)


def _patch_dfly21_sharded_argmax() -> None:
    """TP-sharded local argmax for DFly2.1 logit correction (greedy drafting, bit-exact).

    Eliminates 1.69 MB base_logits all_gather + 7 sequential 242 KB logit_correction.out_proj
    all_gathers over USB4 (3.38 MB -> 7 x 8 B/req), while preserving the trained confidence head.
    """
    if os.environ.get("VLLM_STRIX_DFLY_SHARD_ARGMAX", "1") != "1":
        return
    try:
        from vllm.distributed import get_tp_group
        from vllm.models.hy_v4.common.dfly_speculator import HYV4DFlyQueryModel
    except Exception:
        return
    if getattr(HYV4DFlyQueryModel.forward, "_strix_lc_sharded", False):
        return
    orig_fwd = HYV4DFlyQueryModel.forward

    @wraps(orig_fwd)
    def _query_forward_sharded(self, input_ids, positions, target_hidden, active):
        spec = getattr(self.sample_fn, "__self__", None)
        lc = getattr(self.model.model, "logit_correction", None)
        lm_head = getattr(self.model, "lm_head", None)
        lp = getattr(self.model, "logits_processor", None)
        out_proj = getattr(lc, "out_proj", None) if lc is not None else None
        si = getattr(lm_head, "shard_indices", None) if lm_head is not None else None
        tp_size = int(getattr(lm_head, "tp_size", 1)) if lm_head is not None else 1
        tp_rank = int(getattr(lm_head, "tp_rank", 0)) if lm_head is not None else 0
        local_out_n = int(getattr(out_proj, "output_size_per_partition", -1)) if out_proj is not None else -1
        if not (
            self.use_logit_correction
            and spec is not None
            and getattr(spec, "draft_logits", None) is None
            and getattr(spec, "acceptance_estimator", None) is None
            and lc is not None
            and lm_head is not None
            and lp is not None
            and out_proj is not None
            and si is not None
            and tp_size > 1
            and int(getattr(out_proj, "tp_size", 1)) == tp_size
            and local_out_n == int(si.num_elements_padded)
            and int(si.org_vocab_start_index) == tp_rank * local_out_n
            and getattr(lp, "soft_cap", None) is None
            and float(getattr(lp, "scale", 1.0)) == 1.0
        ):
            logger.warning_once(
                "vllm_strix: DFly2.1 sharded argmax fallback (lc=%s, draft_logits=%s, tp=%d, out_n=%d, si=%s)",
                lc is not None,
                getattr(spec, "draft_logits", None) is not None if spec is not None else None,
                tp_size,
                local_out_n,
                si,
            )
            return orig_fwd(self, input_ids, positions, target_hidden, active)

        batch = active.shape[0]
        embeddings = self.model.embed_input_ids(input_ids)
        blocks = embeddings.view(batch, self.query_width, -1)
        blocks = self.model.model.mtp_fusion(blocks, target_hidden)
        hidden = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=blocks.reshape(embeddings.shape),
        ).view(batch, self.query_width, -1)
        previous = input_ids.view(batch, self.query_width)[:, 0].long()
        slot_offset = 0 if self.sample_from_anchor else 1
        num_steps = self.num_speculative_steps

        step_hiddens = (
            hidden[:, slot_offset : slot_offset + num_steps].transpose(0, 1).contiguous()
        )
        local_base = lp._get_logits(
            step_hiddens.reshape(num_steps * batch, -1), lm_head, None, skip_gather=True
        )
        if local_base is None:
            return orig_fwd(self, input_ids, positions, target_hidden, active)
        local_base = local_base.view(num_steps, batch, -1)

        v_start = int(si.org_vocab_start_index)
        valid_cols = int(si.num_org_elements)
        logger.info_once(
            "vllm_strix: DFly2.1 sharded local argmax ACTIVE (batch=%d, steps=%d, local_v=%d, valid=%d, v_start=%d)",
            batch, num_steps, local_base.shape[-1], valid_cols, v_start,
        )
        tp_group = get_tp_group()
        use_conf = bool(getattr(spec, "use_confidence_head", False))
        conf_with_lc = bool(getattr(spec, "confidence_head_with_lc", False))
        out_bias = out_proj.bias if not getattr(out_proj, "skip_bias_add", False) else None

        for step in range(num_steps):
            slot_hidden = step_hiddens[step]
            prev_embed = self.model.embed_input_ids(previous)
            combined = torch.cat(
                (
                    lc.hidden_norm(slot_hidden),
                    lc.embed_norm(prev_embed.to(slot_hidden.dtype)),
                ),
                -1,
            )
            gate_up, _ = lc.gate_up_proj(combined)
            lc_low, _ = lc.down_proj(lc.act(gate_up))
            if lc.slot_scale is not None:
                lc_low = lc_low * lc.slot_scale[step].to(lc_low.dtype)
            if use_conf:
                spec.draft_token_confidence_probs[:batch, step] = self.model.compute_confidence(
                    slot_hidden, lc_low if conf_with_lc else None
                )
            local_delta = out_proj.quant_method.apply(out_proj, lc_low, out_bias)
            local_logits = local_base[step].add_(local_delta.to(local_base.dtype))
            if valid_cols < local_logits.shape[-1]:
                local_logits = local_logits[..., :valid_cols]
            vals, idx = local_logits.max(dim=-1)
            g_idx = (idx + v_start).to(torch.int32)
            packed = torch.stack((vals.float().view(torch.int32), g_idx), dim=-1).contiguous()
            gathered = tp_group.all_gather(packed, dim=0).view(tp_size, batch, 2)
            g_vals = gathered[..., 0].view(torch.float32)
            g_idxs = gathered[..., 1]
            best = g_vals.argmax(dim=0)
            previous = g_idxs.gather(0, best.unsqueeze(0)).squeeze(0).to(torch.int64)
            self.draft_tokens[:batch, step] = torch.where(active, previous, -1)

        return self.draft_tokens[:batch]

    _query_forward_sharded._strix_lc_sharded = True  # type: ignore[attr-defined]
    HYV4DFlyQueryModel.forward = _query_forward_sharded
    logger.info("vllm_strix: enabled DFly2.1 sharded local argmax with logit_correction (8 B/slot vs 3.38 MB)")


def _patch_hy41_target_and_dfly_opt() -> None:
    """Wire Option B optimizations on HY4.1 target + DFly2.1 drafter:
    - Target W8A16 on unquantized BF16 dense linears (VLLM_STRIX_HY41_DENSE_W8=1) + INT8 lm_head (VLLM_STRIX_LMHEAD_W8=1)
    - Target GateLinear native BF16 via strix::gate_linear (0 KLD, saves 123 MB/rank)
    - Target RowParallelLinear prefill AR pipeline (VLLM_STRIX_PREFILL_AR_PIPE=1) on o_proj & L0 down_proj
    - DFly2.1 drafter INT4 g128 (VLLM_STRIX_HY41_DFLY_W4=layers|all|0, 0 target KLD)
    """
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm_strix.nemochonk import _patch_logits_processor_strix_head
    from vllm_strix.quant.w8 import StrixInt8LMHeadMethod, StrixOnlineInt8LinearMethod

    _patch_logits_processor_strix_head()

    # Keep HYV4Flash GateLinear in checkpoint-native BF16 (accumulates in exact FP32 via strix::gate_linear).
    if os.environ.get("VLLM_STRIX_HY41_GATE_BF16", "1") == "1":
        try:
            from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

            if not getattr(GateLinear.__init__, "_strix_hy41_gate_init", False):
                orig_ginit = GateLinear.__init__

                @wraps(orig_ginit)
                def _gate_init_hy41(self, *args, **kwargs):
                    if kwargs.get("params_dtype") == torch.float32 or (
                        kwargs.get("force_fp32_compute", False) and kwargs.get("params_dtype") is None
                    ):
                        from vllm.config import get_current_vllm_config_or_none

                        vc = get_current_vllm_config_or_none()
                        archs = (vc.model_config.architectures or []) if (vc and vc.model_config) else []
                        if any("HYV4" in a for a in archs):
                            kwargs = dict(kwargs)
                            kwargs["params_dtype"] = torch.bfloat16
                            kwargs["force_fp32_compute"] = False
                    orig_ginit(self, *args, **kwargs)

                _gate_init_hy41._strix_hy41_gate_init = True  # type: ignore[attr-defined]
                GateLinear.__init__ = _gate_init_hy41
        except Exception as e:
            logger.debug("vllm_strix: HY4.1 GateLinear patch skipped (%s)", e)

    # 1) Target model: W8A16 BF16 dense linears + INT8 lm_head + prefill AR pipeline.
    try:
        from vllm.models.hy_v4_flash.amd.model import HYV4FlashForCausalLM

        if not getattr(HYV4FlashForCausalLM.__init__, "_strix_hy41_opt", False):
            orig_init = HYV4FlashForCausalLM.__init__

            @wraps(orig_init)
            def _hy41_init(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                dense_w8 = os.environ.get("VLLM_STRIX_HY41_DENSE_W8", "0") == "1"
                lmhead_w8 = os.environ.get("VLLM_STRIX_LMHEAD_W8", "0") == "1"
                use_pipe = os.environ.get("VLLM_STRIX_PREFILL_AR_PIPE", "1") == "1"
                n_w8 = n_pipe = 0
                lm_swapped = False

                if lmhead_w8 and getattr(self, "lm_head", None) is not None:
                    qm = getattr(self.lm_head, "quant_method", None)
                    if qm is None or type(qm) is UnquantizedEmbeddingMethod:
                        self.lm_head.quant_method = StrixInt8LMHeadMethod()
                        lm_swapped = True

                _W8_SUFFIXES = (
                    ".self_attn.q_a_proj",
                    ".self_attn.kv_a_proj_with_mqa",
                    ".layers.0.self_attn.q_b_proj",
                    ".layers.0.self_attn.linear_gate",
                    ".layers.0.self_attn.o_proj",
                    ".layers.0.mlp.gate_up_proj",
                    ".layers.0.mlp.down_proj",
                    ".mlp.shared_experts.gate_up_proj",
                    ".mlp.shared_experts.down_proj",
                    ".mlp.routed_expert_down_proj",
                    ".mlp.routed_expert_up_proj",
                )
                for name, mod in self.named_modules():
                    if not isinstance(mod, LinearBase):
                        continue
                    low = name.lower()
                    if "visual." in low or "vit." in low or "engram" in low or "indexer" in low or "hc_" in low:
                        continue
                    qm = getattr(mod, "quant_method", None)
                    if dense_w8 and type(qm) is UnquantizedLinearMethod and low.endswith(_W8_SUFFIXES):
                        w = getattr(mod, "weight", None)
                        if w is not None and w.ndim == 2 and w.dtype == torch.bfloat16 and w.shape[1] % 16 == 0:
                            mod.quant_method = StrixOnlineInt8LinearMethod()
                            n_w8 += 1
                    if use_pipe and (low.endswith(".self_attn.o_proj") or low.endswith(".layers.0.mlp.down_proj")):
                        if _wrap_row_parallel_pipe_hy41(mod):
                            n_pipe += 1
                logger.info(
                    "vllm_strix: HY4.1 target opt -> %d W8A16 dense, lm_head_w8=%s, prefill_ar_pipe=%d",
                    n_w8, lm_swapped, n_pipe,
                )

            _hy41_init._strix_hy41_opt = True  # type: ignore[attr-defined]
            HYV4FlashForCausalLM.__init__ = _hy41_init
    except Exception as e:
        logger.debug("vllm_strix: HY4.1 target opt hook skipped (%s)", e)

    # 2) DFly2.1 drafter: optional W8 on BF16 layers (near-lossless) or INT4 g128 (0 target KLD).
    try:
        from vllm.models.hy_v4.amd.dfly import HYV4DFlyForCausalLM

        if not getattr(HYV4DFlyForCausalLM.__init__, "_strix_hy41_dfly_w4", False):
            orig_dinit = HYV4DFlyForCausalLM.__init__

            @wraps(orig_dinit)
            def _dfly_init(self, *args, **kwargs):
                orig_dinit(self, *args, **kwargs)
                mode = os.environ.get("VLLM_STRIX_HY41_DFLY_W4", "0").strip().lower()
                dfly_w8 = os.environ.get("VLLM_STRIX_HY41_DFLY_W8", "0").strip() == "1"
                if mode in ("0", "off", "") and not dfly_w8:
                    return
                if mode in ("0", "off", ""):
                    n_bf16_w8 = 0
                    for name, mod in self.named_modules():
                        if not isinstance(mod, LinearBase):
                            continue
                        low = name.lower()
                        if "kv_b_proj" in low or "confidence_head" in low or "lm_head" in low:
                            continue
                        # Keep tiny logit_correction.down_proj (0.4 MB) BF16; quantize gate_up_proj
                        # (36->18 MB) + out_proj (14.8->7.4 MB) to W8 so both stay 100% MALL L2-hot
                        # across all 7 draft slots (0 target KLD, cos > 0.99996).
                        if "logit_correction.down_proj" in low:
                            continue
                        qm = getattr(mod, "quant_method", None)
                        if type(qm) is UnquantizedLinearMethod:
                            w = getattr(mod, "weight", None)
                            if w is not None and w.ndim == 2 and w.dtype == torch.bfloat16 and w.shape[1] % 16 == 0:
                                mod.quant_method = StrixOnlineInt8LinearMethod()
                                n_bf16_w8 += 1
                    logger.info(
                        "vllm_strix: HY4.1 DFly2.1 drafter W8 (native FP8 preserved) -> %d BF16->W8",
                        n_bf16_w8,
                    )
                    return
                from vllm_strix.glimmer import _make_linear_methods

                StrixOnlineInt4LinearMethod, _, _ = _make_linear_methods()
                n_fp8_w4 = n_bf16_w4 = 0
                for name, mod in self.named_modules():
                    if not isinstance(mod, LinearBase):
                        continue
                    low = name.lower()
                    if "kv_b_proj" in low or "confidence_head" in low or "logit_correction" in low:
                        continue
                    is_lm = low == "lm_head" or low.endswith(".lm_head")
                    if is_lm and mode != "all":
                        continue
                    qm = getattr(mod, "quant_method", None)
                    if type(qm) is UnquantizedLinearMethod:
                        w = getattr(mod, "weight", None)
                        if w is not None and w.ndim == 2 and w.dtype == torch.bfloat16 and w.shape[1] % 128 == 0:
                            mod.quant_method = StrixOnlineInt4LinearMethod()
                            n_bf16_w4 += 1
                    elif qm is not None and (hasattr(mod, "weight_scale") or hasattr(mod, "weight_scale_inv")):
                        # CompressedTensorsW8A8Fp8 -> StrixFp8BlockKernel converts to INT4 g128 after load.
                        mod._strix_force_int4 = True
                        n_fp8_w4 += 1
                logger.info(
                    "vllm_strix: HY4.1 DFly2.1 drafter INT4 (mode=%s, 0 target KLD) -> %d FP8->W4, %d BF16->W4",
                    mode, n_fp8_w4, n_bf16_w4,
                )

            _dfly_init._strix_hy41_dfly_w4 = True  # type: ignore[attr-defined]
            HYV4DFlyForCausalLM.__init__ = _dfly_init
    except Exception as e:
        logger.debug("vllm_strix: HY4.1 DFly W4 hook skipped (%s)", e)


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
    _patch_compressed_tensors_w4a8()
    _patch_hy41_adaptive_verification()
    _patch_dfly21_sharded_argmax()
    _patch_hy41_target_and_dfly_opt()
    try:
        from vllm_strix.hy4_prefill import patch_hy4_prefill

        patch_hy4_prefill()
    except Exception:
        logger.exception("vllm_strix: failed to register hy4_prefill patches")
    _REGISTERED = True
    logger.info("vllm_strix: registered ROCm/gfx1151 HY4-Flash adapter (sparse MLA + sinks + DFly2.1 + W4A8 + WMMA indexer + prefill/decode opt)")
