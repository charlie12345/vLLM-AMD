# SPDX-License-Identifier: Apache-2.0
"""ROCm / gfx1151 adapter for GLM-5.3-Flash (`vllm.models.glm5next`) and CompressedTensors NVFP4 MoE.

1. Routes `CompressedTensorsW4A4Nvfp4MoEMethod` on gfx1151 (where CUDA/FlashInfer NVFP4 backends
   are unavailable) to `strix::moe_nvfp4` (decode GEMV w/ dedup + WMMA `BFMT=6` prefill, native
   `swiglu_limit` clamping, inverted global scale handling).
2. Routes `CompressedTensorsW8A8Fp8MoEMethod` (128x128 block FP8, used by GLM-5.3-Flash layer 45
   MTP experts) on gfx1151 to `strix::moe_fp8` / `strix::moe_wmma` with `swiglu_limit`.
3. Lifts the AITER-only gate in `SparseAttnIndexerKpool.forward_hip` on gfx1151 and ensures
   `strix::indexer_logits` (decode) + Triton WMMA MQA logits (prefill) + `strix::sparse_mla_bf16`
   (`ROPE=0`) are active.

Cleanly no-ops on vLLM builds that do not ship the target modules.
"""

from __future__ import annotations

import logging
import os
from functools import wraps

import torch

logger = logging.getLogger(__name__)
_REGISTERED = False


def _patch_compressed_tensors_nvfp4_moe() -> None:
    """Wire CompressedTensorsW4A4Nvfp4MoEMethod to strix::moe_nvfp4 on gfx1151."""
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
            compressed_tensors_moe_w4a4_nvfp4 as ct_nvfp4,
        )
    except ImportError:
        return

    cls = ct_nvfp4.CompressedTensorsW4A4Nvfp4MoEMethod
    if getattr(cls, "_strix_nvfp4", False):
        return

    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        QuantKey,
        is_dynamic_per_token_outer_scale,
        kNvfp4Dynamic,
    )
    from vllm.model_executor.utils import move_parameter
    import vllm_strix.ops  # noqa: F401

    def _nvfp4_init(
        self,
        moe,
        layer_name: str | None = None,
        use_a16: bool = False,
        activation_key: QuantKey = kNvfp4Dynamic,
    ):
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.group_size = 16
        self.use_a16 = use_a16
        self.activation_key = None if use_a16 else activation_key
        self.per_token_activation = is_dynamic_per_token_outer_scale(self.activation_key)
        self.nvfp4_backend = None
        self.use_global_sf = False
        self.moe_kernel = None

    def _safe_inv_scale(gs: torch.Tensor, name: str) -> torch.Tensor:
        gs_f = gs.float()
        bad = (~torch.isfinite(gs_f)) | (gs_f.abs() <= 1e-12)
        if bool(bad.any()):
            logger.warning_once(
                "strix nvfp4: %s has non-finite/zero global scales (dummy weights?); clamping to 1.0",
                name,
            )
            gs_f = torch.where(bad, torch.ones_like(gs_f), gs_f)
        return (1.0 / gs_f).contiguous()

    def _nvfp4_process_weights(self, layer) -> None:
        move_parameter(layer, "w13_weight_packed", "w13_weight")
        move_parameter(layer, "w2_weight_packed", "w2_weight")

        gs13_raw = layer.w13_weight_global_scale.data
        s13 = layer.w13_weight_scale.data
        if self.moe.is_act_and_mul and gs13_raw.ndim >= 2 and gs13_raw.shape[-1] == 2:
            gs1 = gs13_raw[:, 0].float()
            gs3 = gs13_raw[:, 1].float()
            valid = (
                torch.isfinite(gs1)
                & torch.isfinite(gs3)
                & (gs1.abs() > 1e-12)
                & (gs3.abs() > 1e-12)
            )
            if bool(valid.all()) and not torch.allclose(gs1, gs3):
                # Rescale the half with smaller 1/gs into FP8 block scales so gate & up share one
                # outer scale with zero FP8 overflow (ratios are <= 1.0).
                I = s13.shape[1] // 2
                gs_common = torch.minimum(gs1.abs(), gs3.abs()) * torch.sign(gs1)
                r1 = (gs_common / gs1).unsqueeze(-1).unsqueeze(-1)
                r3 = (gs_common / gs3).unsqueeze(-1).unsqueeze(-1)
                s13_f = s13.float()
                s13_f[:, :I, :] *= r1
                s13_f[:, I:, :] *= r3
                s13 = s13_f.to(torch.float8_e4m3fn)
                gs13_use = gs_common
                logger.info_once(
                    "strix nvfp4: rescaled distinct gate/up global scales into w13_weight_scale"
                )
            else:
                gs13_use = gs1
        else:
            gs13_use = gs13_raw.reshape(-1)

        layer.strix_w13 = layer.w13_weight.data.contiguous()
        layer.strix_s13 = s13.view(torch.uint8).contiguous()
        layer.strix_gs13 = _safe_inv_scale(gs13_use, "w13_weight_global_scale")
        layer.strix_w2 = layer.w2_weight.data.contiguous()
        layer.strix_s2 = layer.w2_weight_scale.data.view(torch.uint8).contiguous()
        layer.strix_gs2 = _safe_inv_scale(
            layer.w2_weight_global_scale.data.reshape(-1), "w2_weight_global_scale"
        )
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def _nvfp4_get_quant_config(self, layer):
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def _nvfp4_apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if getattr(layer, "apply_router_weight_on_input", False):
            raise NotImplementedError(
                "strix nvfp4: apply_router_weight_on_input is not supported"
            )
        limit = float(
            getattr(layer, "swiglu_limit", None)
            or getattr(self.moe, "swiglu_limit", 0.0)
            or 0.0
        )
        return torch.ops.strix.moe_nvfp4(
            x,
            topk_weights,
            topk_ids,
            layer.strix_w13,
            layer.strix_s13,
            layer.strix_gs13,
            layer.strix_w2,
            layer.strix_s2,
            layer.strix_gs2,
            layer.expert_map,
            0.0,
            0.0,
            False,
            limit,
        )

    cls.__init__ = _nvfp4_init
    cls.process_weights_after_loading = _nvfp4_process_weights
    cls.get_fused_moe_quant_config = _nvfp4_get_quant_config
    cls.apply = _nvfp4_apply
    cls._strix_nvfp4 = True
    logger.info("vllm_strix: wired CompressedTensorsW4A4Nvfp4MoEMethod -> strix::moe_nvfp4")


def _patch_compressed_tensors_fp8_moe() -> None:
    """Route block-FP8 CompressedTensorsW8A8Fp8MoEMethod (e.g. GLM-5.3-Flash MTP) to strix::moe_fp8."""
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
            compressed_tensors_moe_w8a8_fp8 as ct_fp8,
        )
    except ImportError:
        return

    cls = ct_fp8.CompressedTensorsW8A8Fp8MoEMethod
    if getattr(cls.apply, "_strix_fp8", False):
        return

    import vllm_strix.ops  # noqa: F401

    orig_apply = cls.apply

    @wraps(orig_apply)
    def _apply_strix_fp8(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if (
            self.block_quant
            and not (shared_experts is not None and self.mk_can_overlap_shared_experts)
            and not getattr(layer, "apply_router_weight_on_input", False)
            and getattr(layer, "w13_bias", None) is None
            and str(getattr(layer.activation, "value", layer.activation)).lower() == "silu"
            and layer.w13_weight.dtype == torch.float8_e4m3fn
            and layer.w2_weight.dtype == torch.float8_e4m3fn
            and x.dtype in (torch.float16, torch.bfloat16)
            and getattr(self, "weight_block_size", None) is not None
        ):
            bn, bk = int(self.weight_block_size[0]), int(self.weight_block_size[1])
            limit = float(
                getattr(layer, "swiglu_limit", None)
                or getattr(self.moe, "swiglu_limit", 0.0)
                or 0.0
            )
            if getattr(layer, "strix_s13", None) is None:
                layer.strix_s13 = layer.w13_weight_scale.detach().float().contiguous()
                layer.strix_s2 = layer.w2_weight_scale.detach().float().contiguous()
            if x.shape[0] > vllm_strix.ops.MOE_MAX_T:
                if vllm_strix.ops.MOE_WMMA and bk % 64 == 0:
                    return torch.ops.strix.moe_wmma(
                        x,
                        topk_weights,
                        topk_ids,
                        layer.w13_weight.view(torch.uint8),
                        layer.strix_s13,
                        None,
                        layer.w2_weight.view(torch.uint8),
                        layer.strix_s2,
                        None,
                        layer.expert_map,
                        layer.global_num_experts,
                        1,
                        0,
                        128,
                        bn,
                        bk,
                        -1,
                        swiglu_limit=limit,
                    )
            else:
                return torch.ops.strix.moe_fp8(
                    x,
                    topk_weights,
                    topk_ids,
                    layer.w13_weight.view(torch.uint8),
                    layer.strix_s13,
                    layer.w2_weight.view(torch.uint8),
                    layer.strix_s2,
                    layer.expert_map,
                    bn,
                    bk,
                    limit,
                )
        return orig_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

    _apply_strix_fp8._strix_fp8 = True
    cls.apply = _apply_strix_fp8


def _patch_glm5next_indexer() -> None:
    """Lift AITER-only gate in GLM-5.3-Flash kpool indexer and wire strix indexer/MLA kernels."""
    try:
        from vllm.models.glm5next.amd import sparse_indexer as glm_si
    except ImportError:
        return

    from vllm_strix.ds41.patches import patch_indexer_logits
    from vllm_strix.hy4flash import _patch_sparse_mla_backend

    patch_indexer_logits()
    _patch_sparse_mla_backend()

    cls = glm_si.SparseAttnIndexerKpool
    if getattr(cls.forward_hip, "_strix_glm53", False):
        return

    from vllm.utils.torch_utils import _encode_layer_name

    def _forward_hip_gfx1151(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        gate_score: torch.Tensor | None = None,
        compress_ape: torch.Tensor | None = None,
        index_kpool: int = 1,
        positions: torch.Tensor | None = None,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        if index_kpool <= 1:
            return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
                hidden_states,
                _encode_layer_name(self.k_cache.prefix),
                self.k_cache.kv_cache,
                q_quant,
                k,
                weights,
                self.quant_block_size,
                self.scale_fmt,
                self.topk_tokens,
                self.head_dim,
                self.max_pool_len,
                self.max_total_seq_len,
                self.topk_indices_buffer,
                skip_k_cache_insert=self.skip_k_cache_insert,
            )
        return glm_si.sparse_attn_indexer_kpool(
            hidden_states,
            self.k_cache.prefix,
            self.k_cache.kv_cache,
            q_quant,
            None,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_pool_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            self.use_fp4_cache,
            gate_score,
            compress_ape,
            index_kpool,
            positions,
            self.tail_cache.kv_cache if self.tail_cache is not None else None,
            self.tail_cache.prefix if self.tail_cache is not None else None,
            self.topk_backend,
        )

    _forward_hip_gfx1151._strix_glm53 = True
    cls.forward_hip = _forward_hip_gfx1151


def _patch_glm5next_ignore_mapper() -> None:
    """Normalize `forget_gate.f_[ab]_proj` in compressed-tensors ignore lists (RedHatAI NVFP4).

    `llm-compressor` emits `model.language_model.layers.N.self_attn.forget_gate.f_a_proj` in
    `quantization_config.ignore`, while vLLM's `Glm5Next` fuses `in_proj_qkvbfg_a` from
    `[..., f_a_proj, g_a_proj]`. Stripping `forget_gate.` aligns all 6 shards.
    """
    try:
        import re
        from vllm.model_executor.models.utils import WeightsMapper
        from vllm.models.glm5next.common import model as glm_model
    except ImportError:
        return

    cls = getattr(glm_model, "Glm5NextForConditionalGeneration", None)
    if cls is None or getattr(cls, "_strix_forget_gate_mapper", False):
        return
    cls.hf_to_vllm_mapper = cls.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_regex={
            re.compile(r"\.self_attn\.forget_gate\.(f_[ab]_proj)$"): r".self_attn.\1",
        }
    )
    cls._strix_forget_gate_mapper = True


def _patch_tilelang_mhc_warmup() -> None:
    """Skip wave64 TileLang MHC JIT warmup on gfx1151 (wave32)."""
    try:
        from vllm.model_executor.kernels.mhc import tilelang_kernels as tl_mhc
    except ImportError:
        return

    for name in (
        "_HC_PRENORM_GEMM_TILELANG_KERNEL",
        "_MHC_FUSED_TILELANG_KERNEL",
        "_MHC_POST_TILELANG_KERNEL",
        "_MHC_PRE_BIG_FUSE_TILELANG_KERNEL",
    ):
        k = getattr(tl_mhc, name, None)
        if k is not None and not getattr(k, "_strix_no_warmup", False):
            k.register_warmup = lambda *args, **kwargs: None
            k._strix_no_warmup = True


def _patch_glm5next_mhc() -> None:
    """Route MHCPreOp and MHCFusedPostPreOp on gfx1151 through strix::mhc_seam (immediate=True).

    Replaces ~150 tiny PyTorch fallback kernels per seam (~92 ms/step on GLM-5.3-Flash) with
    2 fused HIP kernels (partial + Sinkhorn/collapse/RMSNorm finish), bit-accurate to mhc_pre_torch.
    """
    if os.environ.get("VLLM_STRIX_GLM53_MHC", "1") == "0":
        return
    try:
        from vllm.model_executor.layers import mhc as mhc_mod
    except ImportError:
        return

    import vllm_strix.ops  # noqa: F401
    from vllm_strix.ops import MHC_MAX_T

    def _mhc_ok(residual, fn, hc_scale, hc_base, norm_weight) -> bool:
        return (
            residual.dim() == 3
            and residual.shape[1] == 4
            and residual.dtype == torch.bfloat16
            and 0 < residual.shape[0] <= MHC_MAX_T
            and fn.dtype == torch.float32
            and fn.is_contiguous()
            and fn.shape == (24, 4 * residual.shape[2])
            and hc_scale.dtype == torch.float32
            and hc_base.dtype == torch.float32
            and (norm_weight is None or norm_weight.dtype == torch.bfloat16)
        )

    pre_cls = getattr(mhc_mod, "MHCPreOp", None)
    if pre_cls is not None and not getattr(pre_cls.forward_hip, "_strix_glm53", False):
        orig_pre = pre_cls.forward_hip

        @wraps(orig_pre)
        def _pre_hip(
            self,
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            n_splits=1,
            norm_weight=None,
            norm_eps=0.0,
        ):
            if _mhc_ok(residual, fn, hc_scale, hc_base, norm_weight):
                _, post, comb, li, _ = torch.ops.strix.mhc_seam(
                    residual,
                    None,
                    None,
                    None,
                    fn,
                    None,
                    hc_scale,
                    hc_base,
                    norm_weight,
                    float(rms_eps),
                    float(hc_pre_eps),
                    float(hc_sinkhorn_eps),
                    float(hc_post_mult_value),
                    float(norm_eps),
                    int(sinkhorn_repeat),
                    True,
                    True,
                )
                return post.unsqueeze(-1), comb, li
            return orig_pre(
                self,
                residual,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                n_splits,
                norm_weight,
                norm_eps,
            )

        _pre_hip._strix_glm53 = True
        pre_cls.forward_hip = _pre_hip

    fused_cls = getattr(mhc_mod, "MHCFusedPostPreOp", None)
    if fused_cls is not None and not getattr(fused_cls.forward_hip, "_strix_glm53", False):
        orig_fused = fused_cls.forward_hip

        @wraps(orig_fused)
        def _fused_hip(
            self,
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            n_splits=1,
            tile_n=1,
            norm_weight=None,
            norm_eps=0.0,
        ):
            if x.dtype == torch.bfloat16 and _mhc_ok(residual, fn, hc_scale, hc_base, norm_weight):
                res_new, post, comb, li, _ = torch.ops.strix.mhc_seam(
                    residual,
                    x,
                    post_layer_mix,
                    comb_res_mix,
                    fn,
                    None,
                    hc_scale,
                    hc_base,
                    norm_weight,
                    float(rms_eps),
                    float(hc_pre_eps),
                    float(hc_sinkhorn_eps),
                    float(hc_post_mult_value),
                    float(norm_eps),
                    int(sinkhorn_repeat),
                    True,
                    True,
                )
                return res_new, post.unsqueeze(-1), comb, li
            return orig_fused(
                self,
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
                n_splits,
                tile_n,
                norm_weight,
                norm_eps,
            )

        _fused_hip._strix_glm53 = True
        fused_cls.forward_hip = _fused_hip


def register() -> None:
    """Install ROCm/gfx1151 CompressedTensors NVFP4/FP8 MoE and GLM-5.3-Flash patches."""
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_STRIX_GLM53", "1") == "0":
        return
    _patch_compressed_tensors_nvfp4_moe()
    _patch_compressed_tensors_fp8_moe()
    _patch_glm5next_indexer()
    _patch_glm5next_ignore_mapper()
    _patch_tilelang_mhc_warmup()
    _patch_glm5next_mhc()
    _REGISTERED = True
    logger.info("vllm_strix: registered ROCm/gfx1151 GLM-5.3-Flash + NVFP4 MoE adapter")
