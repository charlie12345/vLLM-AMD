# SPDX-License-Identifier: Apache-2.0
"""ROCm / gfx1151 adapter for Inkling 2 (NVFP4 + MXFP8 experts, Triton kernels, DSpark).

Patches the NVIDIA-only guards, PTX inline-asm helpers, GDC PDL intrinsics, FlashInfer
RMSNorms, and Humming/SM100 expert dispatch in `vllm.models.inkling2` so Inkling 2 Small
(and its built-in DSpark drafter) runs natively on AMD Strix Halo using `strix::moe_nvfp4`
(decode + WMMA prefill) and `strix::moe_wmma` (MXFP8).

Cleanly no-ops on vLLM builds that do not ship `vllm.models.inkling2`.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)
_REGISTERED = False


def _patch_triton_rocm() -> None:
    """Make Triton's CUDA GDC intrinsics and launch_pdl kwarg safe no-ops on ROCm."""
    import triton.language as tl
    import triton.language.core as tl_core
    import triton.language.extra.cuda as tl_cuda
    from triton.language.extra.cuda import gdc as tl_gdc
    from triton.language.extra.hip import libdevice as hip_libdevice
    from vllm.triton_utils import tldevice

    for mod in (hip_libdevice, tldevice):
        if not hasattr(mod, "div_rn"):
            mod.div_rn = tl.div_rn

    if not getattr(tl_gdc, "_strix_noop", False):
        @tl_core.extern
        def _gdc_noop(_semantic=None):
            return None

        tl_gdc.gdc_wait = _gdc_noop
        tl_gdc.gdc_launch_dependents = _gdc_noop
        tl_cuda.gdc_wait = _gdc_noop
        tl_cuda.gdc_launch_dependents = _gdc_noop
        tl_gdc._strix_noop = True

    try:
        from triton.runtime.jit import JITFunction

        if not getattr(JITFunction, "_strix_pdl_patched", False):
            orig_run = JITFunction.run

            def _run_strip_pdl(self, *args, **kwargs):
                if "launch_pdl" in kwargs and "launch_pdl" not in getattr(self, "arg_names", ()):
                    kwargs.pop("launch_pdl", None)
                if getattr(self, "__name__", "") == "_rel_attention_kernel" and kwargs.get("BLOCK_N", 0) > 64:
                    kwargs["BLOCK_N"] = 64
                return orig_run(self, *args, **kwargs)

            JITFunction.run = _run_strip_pdl
            JITFunction._strix_pdl_patched = True
    except Exception:
        pass


def _e8m0_to_f32(scales_u8: torch.Tensor) -> torch.Tensor:
    """Exact E8M0 uint8 exponent bytes -> float32 powers of two (2^(e - 127))."""
    bits = scales_u8.to(torch.int32) << 23
    return bits.view(torch.float32)


def _situ_interleaved(
    c1: torch.Tensor,
    gammas: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    g = c1[:, 0::2].float()
    u = c1[:, 1::2].float()
    sig = torch.sigmoid(g)
    if gate_cap > 0.0:
        g = gate_cap * torch.tanh(g / gate_cap)
    if up_cap > 0.0:
        u = up_cap * torch.tanh(u / up_cap)
    return (((g * sig) * u) * gammas.view(-1, 1)).to(out_dtype).contiguous()


def _mxfp8_experts_down(
    x: torch.Tensor,
    ids: torch.Tensor,
    gammas: torch.Tensor,
    w13: torch.Tensor,
    s13_f32: torch.Tensor,
    w2: torch.Tensor,
    s2_f32: torch.Tensor,
    num_experts: int,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """MXFP8 experts via strix::moe_wmma (bfmt=1, bn=1, bk=32, cfg=0) -> per-slot [T*topk, H]."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm_strix import _C
    from vllm_strix.ops import _stream

    T, H = x.shape
    topk = ids.shape[1]
    nv = T * topk
    N13 = w13.shape[1]
    I = N13 // 2
    x = x.contiguous()
    ids32 = (ids if ids.dtype == torch.int32 else ids.to(torch.int32)).contiguous()
    # cfg 0 = 64x128x32 (BK=32 matches MXFP8 group size bk=32)
    cfg = 0
    bm = _C.moe_wmma_bm(cfg)
    sorted_ids, expert_ids, ntp = moe_align_block_size(
        ids32, bm, num_experts, ignore_invalid_experts=True
    )[:3]
    sorted_ids = sorted_ids.to(torch.int32) if sorted_ids.dtype != torch.int32 else sorted_ids
    expert_ids = expert_ids.to(torch.int32) if expert_ids.dtype != torch.int32 else expert_ids
    ntp = ntp.to(torch.int32) if ntp.dtype != torch.int32 else ntp
    blocks = sorted_ids.numel() // bm
    s = _stream()
    bf16 = x.dtype == torch.bfloat16
    c1 = torch.empty((nv, N13), dtype=x.dtype, device=x.device)
    _C.moe_wmma(
        x.data_ptr(), x.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(),
        ntp.data_ptr(), blocks, nv, topk, w13.data_ptr(), s13_f32.data_ptr(),
        0, 1, 0, 0, 1, 32, 0, c1.data_ptr(), c1.stride(0), N13, H, bf16, cfg, s, 0, 0,
    )
    inter = _situ_interleaved(c1, gammas, gate_cap, up_cap, x.dtype)
    del c1
    c3 = torch.empty((nv, H), dtype=x.dtype, device=x.device)
    _C.moe_wmma(
        inter.data_ptr(), inter.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(),
        ntp.data_ptr(), blocks, nv, 1, w2.data_ptr(), s2_f32.data_ptr(),
        0, 1, 0, 0, 1, 32, 0, c3.data_ptr(), c3.stride(0), H, I, bf16, cfg, s, 0, 0,
    )
    return c3


def _nvfp4_experts_down(
    x: torch.Tensor,
    ids: torch.Tensor,
    gammas: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    gs13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    gs2: torch.Tensor,
    num_experts: int,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Uncombined per-slot NVFP4 down rows [T*topk, H] (for reduce=False / seq-parallel push)."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm_strix import _C
    from vllm_strix.ops import MX_GU_CFG, _stream, moe_wmma_cfg

    T, H = x.shape
    topk = ids.shape[1]
    nv = T * topk
    N13 = w13.shape[1]
    I = N13 // 2
    x = x.contiguous()
    ids32 = (ids if ids.dtype == torch.int32 else ids.to(torch.int32)).contiguous()
    kgran = 64 if (H % 64 == 0 and I % 64 == 0) else 32
    cfg = moe_wmma_cfg(T, topk, num_experts, kgran)
    bm = _C.moe_wmma_bm(cfg)
    sorted_ids, expert_ids, ntp = moe_align_block_size(
        ids32, bm, num_experts, ignore_invalid_experts=True
    )[:3]
    sorted_ids = sorted_ids.to(torch.int32) if sorted_ids.dtype != torch.int32 else sorted_ids
    expert_ids = expert_ids.to(torch.int32) if expert_ids.dtype != torch.int32 else expert_ids
    ntp = ntp.to(torch.int32) if ntp.dtype != torch.int32 else ntp
    blocks = sorted_ids.numel() // bm
    s = _stream()
    c1 = torch.empty((nv, N13), dtype=x.dtype, device=x.device)
    cg = MX_GU_CFG if (cfg == 0 and H % 64 == 0) else cfg
    _C.moe_wmma(
        x.data_ptr(), x.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(),
        ntp.data_ptr(), blocks, nv, topk, w13.data_ptr(), s13.view(torch.uint8).data_ptr(),
        0, 6, 0, 16, 0, 0, 0, c1.data_ptr(), c1.stride(0), N13, H, True, cg, s, 0, gs13.data_ptr(),
    )
    inter = _situ_interleaved(c1, gammas, gate_cap, up_cap, x.dtype)
    del c1
    c3 = torch.empty((nv, H), dtype=x.dtype, device=x.device)
    _C.moe_wmma(
        inter.data_ptr(), inter.stride(0), sorted_ids.data_ptr(), expert_ids.data_ptr(),
        ntp.data_ptr(), blocks, nv, 1, w2.data_ptr(), s2.view(torch.uint8).data_ptr(),
        0, 6, 0, 16, 0, 0, 0, c3.data_ptr(), c3.stride(0), H, I, True, cfg, s, 0, gs2.data_ptr(),
    )
    return c3


def _patch_ops() -> None:
    """Replace PTX inline-asm helpers and FlashInfer/TMA calls with portable ROCm Triton/PyTorch."""
    from vllm.triton_utils import tl, triton

    from vllm.models.inkling2.nvidia import dspark as ink_dspark
    from vllm.models.inkling2.nvidia.ops import (
        activation as ink_act,
        attention as ink_attn,
        attention_sm90 as ink_attn_sm90,
        linear as ink_linear,
        norm as ink_norm,
        vision as ink_vision,
    )

    @triton.jit
    def _rocm_rsqrt(x):
        return tl.rsqrt(x)

    ink_norm.rsqrt = _rocm_rsqrt

    @triton.jit
    def _rocm_sigmoid(x):
        return tl.sigmoid(x)

    @triton.jit
    def _rocm_softcap(x, CAP: tl.constexpr):
        if CAP > 0:
            x = CAP * tl.math.tanh(x / CAP)
        return x

    ink_act._sigmoid_approx = _rocm_sigmoid
    ink_act._softcap = _rocm_softcap

    @triton.jit
    def _rocm_ex2(x):
        return tl.exp2(x)

    @triton.jit
    def _rocm_lg2(x):
        return tl.log2(x)

    ink_attn._sigmoid = _rocm_sigmoid
    ink_attn._ex2 = _rocm_ex2
    ink_attn._lg2 = _rocm_lg2

    @triton.jit
    def _rocm_load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
        cols = tl.arange(0, D)
        vals = tl.load(ptr + offsets[:, None] + cols[None, :], mask=mask[:, None], other=0)
        return vals.to(dtype)

    ink_attn_sm90._load_fp8_kv = _rocm_load_fp8_kv

    @triton.jit
    def _rocm_bf16(x):
        return x.to(tl.bfloat16).to(tl.float32)

    ink_vision._bf16 = _rocm_bf16

    # Replace Hopper TMA / PTX-prefetch k_group_partials with skinny GEMV (decode) / F.linear (prefill).
    def _rocm_k_group_partials(
        x: torch.Tensor,
        weight: torch.Tensor,
        out_dtype: torch.dtype = torch.float32,
        launch_dependents: bool = False,
    ) -> torch.Tensor:
        x = x.contiguous()
        weight = weight.contiguous()
        if x.shape[0] <= 8 and weight.shape[0] <= 1024 and x.shape[1] % 256 == 0:
            out = torch.ops.strix.gemv_skinny(x, weight, out_dtype == torch.bfloat16)
            return out.to(out_dtype).unsqueeze(0)
        out = torch.nn.functional.linear(x, weight)
        return out.to(out_dtype).unsqueeze(0)

    ink_linear.is_flashinfer_autotuning = lambda: True
    ink_linear.k_group_partials = _rocm_k_group_partials
    # Also update already-imported references in moe_sm90 / moe.
    from vllm.models.inkling2.nvidia.ops import moe_sm90 as ink_moe_sm90

    ink_moe_sm90.k_group_partials = _rocm_k_group_partials

    # Replace FlashInfer RMSNorm in DSpark drafter with portable RMSNorm.
    def _rocm_dspark_rmsnorm_forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor:
        if residual is None:
            return ink_norm.rms_norm(x, self.weight, self.eps)
        summed = residual.float() + x.float()
        residual.copy_(summed.to(residual.dtype))
        var = summed.pow(2).mean(dim=-1, keepdim=True)
        normed = summed * torch.rsqrt(var + self.eps) * self.weight.float()
        x.copy_(normed.to(x.dtype))
        return x

    ink_dspark._RMSNorm.forward = _rocm_dspark_rmsnorm_forward

    # Replace CUDA-only vllm_flash_attn in vision encoder with ROCm SDPA per packed image.
    from vllm.models.inkling2.nvidia import vision as ink_vis_mod

    def _rocm_vision_attn_forward(self, hidden: torch.Tensor, metadata) -> torch.Tensor:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        qkv = self.qkv_proj(hidden)
        ink_vis_mod.apply_rotary_qk_(qkv, metadata.meta, self.num_heads)
        q, k, v = qkv.view(-1, 3, self.num_heads, self.head_dim).unbind(1)
        out = torch.empty_like(q)
        scale = self.head_dim**-0.5
        cu = metadata.cu_seqlens.tolist()
        with sdpa_kernel(SDPBackend.MATH):
            for s, e in zip(cu[:-1], cu[1:]):
                if e <= s:
                    continue
                qs = q[s:e].transpose(0, 1).unsqueeze(0).contiguous()
                ks = k[s:e].transpose(0, 1).unsqueeze(0).contiguous()
                vs = v[s:e].transpose(0, 1).unsqueeze(0).contiguous()
                os_ = torch.nn.functional.scaled_dot_product_attention(
                    qs, ks, vs, is_causal=False, scale=scale
                )
                out[s:e].copy_(os_[0].transpose(0, 1))
        return self.out_proj(out.reshape(hidden.shape))

    ink_vis_mod.Inkling2VisionAttention.forward = _rocm_vision_attn_forward

    # Replace CUDA-only torch.ops._C.inkling2_conv_mix with the exact pure-Triton short_conv + attn_res fallback.
    from vllm.models.inkling2.nvidia import sconv as ink_sconv_mod
    from vllm.models.inkling2.nvidia.ops import conv_mix as ink_conv_mix_mod

    def _rocm_conv_mix(
        x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start,
        stream_offset, stream_width, conv_out, residual, addend, stack, last, queries,
        norm_weight, norm_eps, eps=1e-6, sp=None, halo=0, prefix_align=0,
    ):
        assert sp is None, "vllm_strix inkling2: NVLink seq-parallel not used on ROCm"
        ink_conv_mix_mod.short_conv(
            x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
            query_start, stream_offset, stream_width, addend, residual, conv_out,
        )
        return ink_conv_mix_mod.attn_res(
            stack,
            conv_out if last is None else last,
            None if last is None else conv_out,
            queries,
            norm_weight,
            norm_eps,
            True,
            eps,
        )

    ink_conv_mix_mod.conv_mix = _rocm_conv_mix
    ink_sconv_mod.fused_conv_mix = _rocm_conv_mix


def _patch_quant_and_experts() -> None:
    """Allow Inkling2QuantConfig on ROCm and route Inkling2Experts to strix NVFP4 / MXFP8 kernels."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.inkling2.nvidia import moe as ink_moe
    from vllm.models.inkling2.nvidia.ops.moe import combine_push
    from vllm.models.inkling2.quant_config import Inkling2QuantConfig
    from vllm_strix import _C
    from vllm_strix.ops import _stream

    from vllm.platforms import current_platform
    from vllm.platforms.rocm import RocmPlatform

    for cls in (type(current_platform), RocmPlatform):
        sq = getattr(cls, "supported_quantization", None)
        if isinstance(sq, list) and "inkling2" not in sq:
            sq.append("inkling2")
    Inkling2QuantConfig.get_min_capability = classmethod(lambda cls: 0)

    def _rocm_process_weights(self) -> None:
        if self.nvfp4:
            amax13, den13 = self.scales("w13")
            amax2, den2 = self.scales("w2")
            self._strix_gs13 = (amax13.data / den13.data).float().contiguous()
            self._strix_gs2 = (amax2.data / den2.data).float().contiguous()
            self._strix_s13_u8 = self.w13_weight_scale.data.view(torch.uint8).contiguous()
            self._strix_s2_u8 = self.w2_weight_scale.data.view(torch.uint8).contiguous()
        else:
            # MXFP8: E8M0 uint8 -> float32 once at load, free original uint8 scales.
            self._strix_s13_f32 = _e8m0_to_f32(self.w13_weight_scale.data).contiguous()
            self._strix_s2_f32 = _e8m0_to_f32(self.w2_weight_scale.data).contiguous()
            self.w13_weight_scale.data = self.w13_weight_scale.data.new_empty((0,))
            self.w2_weight_scale.data = self.w2_weight_scale.data.new_empty((0,))
        self._strix_ready = True

    def _rocm_experts_forward(
        self,
        x: torch.Tensor,
        routing,
        quantized,
        plan,
        reduce: bool = True,
        push=None,
    ):
        assert getattr(self, "_strix_ready", False), "process_weights_after_loading not called"
        ids, gammas, src2dst = routing
        T, H = x.shape
        if self.nvfp4:
            if reduce and push is None:
                out = torch.ops.strix.moe_nvfp4(
                    x,
                    gammas.view(T, self.topk),
                    ids,
                    self.w13_weight,
                    self._strix_s13_u8,
                    self._strix_gs13,
                    self.w2_weight,
                    self._strix_s2_u8,
                    self._strix_gs2,
                    None,
                    float(self.gate_cap),
                    float(self.up_cap),
                    True,
                )
                return out if self.ep_size == 1 else tensor_model_parallel_all_reduce(out)
            down = _nvfp4_experts_down(
                x, ids, gammas, self.w13_weight, self._strix_s13_u8, self._strix_gs13,
                self.w2_weight, self._strix_s2_u8, self._strix_gs2,
                self.num_experts, float(self.gate_cap), float(self.up_cap),
            )
        else:
            down = _mxfp8_experts_down(
                x, ids, gammas, self.w13_weight, self._strix_s13_f32,
                self.w2_weight, self._strix_s2_f32,
                self.num_experts, float(self.gate_cap), float(self.up_cap),
            )
        if push is not None:
            combine_push(down, src2dst, self.topk, push)
            return None
        if not reduce:
            return down, src2dst
        if x.dtype == torch.bfloat16 and H % 8 == 0:
            out = torch.empty((T, H), dtype=x.dtype, device=x.device)
            _C.moe_combine_bf16(down.data_ptr(), out.data_ptr(), T, self.topk, H, _stream())
        else:
            out = down.view(T, self.topk, H).sum(dim=1, dtype=torch.float32).to(x.dtype)
        return out if self.ep_size == 1 else tensor_model_parallel_all_reduce(out)

    ink_moe.Inkling2Experts.process_weights_after_loading = _rocm_process_weights
    ink_moe.Inkling2Experts.forward = _rocm_experts_forward


def _patch_dflash2() -> None:
    """Align vLLM's generic DFlash2 speculator with Inkling-2 target semantics (per incoai/Inkling-2-Mini-DFlash2):
      1. Inkling2 target_layer_ids ([5, 23, 41, 48]) are exact visit indices ending at num_layer_visits, NOT +1.
      2. Share target embed_norm alongside embed_tokens (Inkling2 normalizes token embeddings via embed_norm).
      3. Honor dflash_config.selector_softcap_mode == 'after_correction' (softcap after CandidateSelector).
      4. Limit candidate_logits_processor.org_vocab_size to target's unpadded vocab_size (200058 vs 201024).
    """
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator as df_spec
        from vllm.v1.worker.gpu.spec_decode.dflash import utils as df_utils
        from vllm.v1.worker.gpu.spec_decode.eagle import eagle3_utils
    except ImportError:
        return

    if not getattr(eagle3_utils.get_eagle3_aux_layers_from_config, "_strix_inkling2", False):
        orig_get_aux = eagle3_utils.get_eagle3_aux_layers_from_config

        def _inkling2_get_aux(spec_config):
            res = orig_get_aux(spec_config)
            if res is None or not (spec_config and spec_config.draft_model_config and spec_config.target_model_config):
                return res
            tcfg = spec_config.target_model_config.hf_text_config
            if "inkling2" not in str(getattr(tcfg, "model_type", "")).lower():
                return res
            dcfg = getattr(spec_config.draft_model_config.hf_config, "dflash_config", None)
            if isinstance(dcfg, dict) and dcfg.get("target_layer_ids"):
                raw_ids = tuple(int(i) for i in dcfg["target_layer_ids"])
                n_visits = int(getattr(tcfg, "num_layer_visits", 0) or 0)
                if n_visits > 0 and raw_ids[-1] == n_visits:
                    return raw_ids
            return res

        _inkling2_get_aux._strix_inkling2 = True
        eagle3_utils.get_eagle3_aux_layers_from_config = _inkling2_get_aux
        df_spec.get_eagle3_aux_layers_from_config = _inkling2_get_aux

    class _InklingNormedEmbed(torch.nn.Module):
        def __init__(self, embed_tokens: torch.nn.Module, embed_norm: torch.nn.Module) -> None:
            super().__init__()
            self.embed_tokens = embed_tokens
            self.embed_norm = embed_norm

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.embed_norm(self.embed_tokens(input_ids))

    if not getattr(df_utils.load_dflash_model, "_strix_inkling2", False):
        orig_load_dflash = df_utils.load_dflash_model

        def _inkling2_load_dflash(target_model, vllm_config):
            dflash_model = orig_load_dflash(target_model, vllm_config)
            tlm = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
            t_inner = getattr(tlm, "model", tlm)
            t_cfg = getattr(tlm, "text_config", None) or getattr(t_inner, "config", None)
            if "inkling2" not in type(tlm).__name__.lower():
                return dflash_model

            # 1. Apply target embed_norm on shared embed_tokens (matches Inkling2DSparkModel.attach_target)
            if (
                os.environ.get("VLLM_STRIX_INKLING_DFLASH_EMBED_NORM", "1") == "1"
                and hasattr(t_inner, "embed_norm")
                and getattr(dflash_model.model, "embed_tokens", None) is getattr(t_inner, "embed_tokens", None)
            ):
                dflash_model.model.embed_tokens = _InklingNormedEmbed(
                    t_inner.embed_tokens, t_inner.embed_norm
                )

            # 2. Restrict candidate logits to target's unpadded vocab_size (200058, not padded 201024)
            clp = getattr(dflash_model, "candidate_logits_processor", None)
            if clp is not None and t_cfg is not None:
                valid_v = int(getattr(t_cfg, "vocab_size", 0) or 0)
                if valid_v > 0 and valid_v < clp.org_vocab_size:
                    clp.org_vocab_size = valid_v

            # 3. Honor selector_softcap_mode == "after_correction" (softcap after CandidateSelector)
            dcfg = getattr(dflash_model.config, "dflash_config", None) or {}
            cap = float(dcfg.get("final_logit_softcapping") or 0.0)
            if cap > 0.0 and dcfg.get("selector_softcap_mode") == "after_correction":
                if clp is not None:
                    clp.soft_cap = None
                sel = getattr(dflash_model.model, "candidate_selector", None)
                if sel is not None and not getattr(sel, "_strix_post_softcap", False):
                    orig_sel_fwd = sel.forward

                    def _sel_post_softcap(*args, **kwargs):
                        scores = orig_sel_fwd(*args, **kwargs)
                        return cap * torch.tanh(scores / cap)

                    sel.forward = _sel_post_softcap
                    sel._strix_post_softcap = True

            logger.info(
                "vllm_strix: configured Inkling2 DFlash2 (embed_norm=%s, valid_vocab=%s, softcap_mode=%s)",
                isinstance(getattr(dflash_model.model, "embed_tokens", None), _InklingNormedEmbed),
                getattr(clp, "org_vocab_size", None),
                dcfg.get("selector_softcap_mode", "before_correction"),
            )
            return dflash_model

        _inkling2_load_dflash._strix_inkling2 = True
        df_utils.load_dflash_model = _inkling2_load_dflash
        df_spec.load_dflash_model = _inkling2_load_dflash


def register() -> None:
    """Install ROCm/gfx1151 Inkling 2 patches if `vllm.models.inkling2` is present."""
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_STRIX_INKLING2", "1") == "0":
        return
    try:
        import vllm.models.inkling2  # noqa: F401
    except ImportError:
        return
    import vllm_strix.ops  # noqa: F401

    _patch_triton_rocm()
    _patch_ops()
    _patch_quant_and_experts()
    _patch_dflash2()
    _REGISTERED = True
    logger.info("vllm_strix: registered ROCm/gfx1151 Inkling 2 adapter (NVFP4 + MXFP8 + DSpark + DFlash2)")
