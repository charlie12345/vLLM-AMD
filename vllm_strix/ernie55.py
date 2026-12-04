# SPDX-License-Identifier: Apache-2.0
"""ROCm / gfx1151 adapter for Baidu ERNIE 5.5 Flash (`baidu/vLLM-ERNIE`).

Bridges `vllm_ernie.models.ernie5_5` (written for NVIDIA FlashInfer/FlashMLA/DeepGEMM/TileLang)
onto vllm-strix's native RDNA 3.5 kernels:

1. **HCA Attention (`Ernie5_5HCAROCmAttention`)**: swaps `DeepseekV4FlashInferMLAAttention` /
   `DeepseekV4FlashMLAAttention` for `DeepseekV4ROCMAiterMLAAttention`, keeps ERNIE's `o_gate`
   and `VHAPostMix`, and runs grouped `wo_a` directly through `strix::w8_grouped_linear` when
   `wo_a` is 128x128 block FP8 (or `rocm_inv_rope_einsum(..., inverse_rope=False)` when BF16).
2. **MLA-DSA Attention (`Ernie5_5DSAAttention` + `Ernie5_5Indexer`)**: swaps
   `Ernie5_5FlashMLASparseBackend` for `ROCMAiterMLASparseBackend` (routed by `hy4flash` to
   `strix::sparse_mla_bf16` with native learnable sinks), replaces CUDA-only `hadacore_transform`
   with cached orthonormal Sylvester Hadamard matmul, keeps FP8 indexer cache (for `strix::indexer_logits`),
   and lets `SparseAttnIndexer.forward_hip` accept `(q, None)` tuples.
3. **mHC**: replaces TileLang mHC kernels with `strix::mhc_seam` (using ERNIE's outside-sqrt
   RMS `1 / (sqrt(mean) + rms_eps)` via negative `rms_eps`, `immediate=True`) with exact PyTorch
   fallback for `T > MHC_MAX_T`, plus exact PyTorch `hc_head_fused` and disabled TileLang warmup.
4. **MXFP4 Routed Experts + SiTU-GLU**: hooks `Fp8Config.get_quant_method` when `store_dtype == "mxfp4"`
   to return `StrixErnie55MoEMethod` (`strix::moe_mxfp4` decode/dedup + `strix::moe_wmma` prefill
   with native `SituAndMul` activation).
5. **DSpark & ECHO (MTP)**: wires `_insert_context_kv` to `deepseek_v4.amd.dspark._insert_context_kv`
   and swaps mHC/HCA helpers inside `dspark.py` and `mtp.py`.

Set `VLLM_STRIX_ERNIE55=0` to disable. Cleanly no-ops if `vllm_ernie` is not installed.
"""

from __future__ import annotations

import logging
import math
import os
from functools import wraps

import torch
import torch.nn.functional as F

logger = logging.getLogger("vllm.strix.ernie55")

_REGISTERED = False
_MODEL_PATCHED = False
_HADAMARD_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _sylvester_hadamard(dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (dim, device, dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is not None:
        return mat
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"hadamard_rows requires power-of-two dim, got {dim}")
    h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h * (1.0 / math.sqrt(dim))).to(device=device, dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def hadamard_rows_rocm(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard transform per row (drop-in for ops.hadacore_transform)."""
    dim = x.shape[-1]
    h = _sylvester_hadamard(dim, x.device, x.dtype)
    return x @ h


# ---------------------------------------------------------------------------------------------
# Exact ERNIE-5.5 mHC ops (outside-sqrt RMS: 1 / (sqrt(mean) + rms_eps)) on strix::mhc_seam.
# ---------------------------------------------------------------------------------------------
def _mhc_pre_ref(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    outer_shape = residual.shape[:-2]
    hc_mult, hidden_size = residual.shape[-2], residual.shape[-1]
    res_flat = residual.reshape(-1, hc_mult, hidden_size)
    num_tokens = res_flat.shape[0]
    x = res_flat.reshape(num_tokens, -1).float()
    mixes = (x @ fn.t()) / (x.square().mean(dim=-1, keepdim=True).sqrt() + rms_eps)
    pre_mix = torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult])
    post = mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1]
    post_mix = torch.sigmoid(post + hc_base[hc_mult : 2 * hc_mult]) * hc_post_mult_value
    comb = mixes[:, 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]
    comb = torch.softmax(comb.view(-1, hc_mult, hc_mult), dim=-1) + hc_sinkhorn_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    layer_input = ((pre_mix + hc_pre_eps).unsqueeze(-1) * res_flat.float()).sum(dim=1).to(torch.bfloat16)
    if norm_weight is not None:
        nw = norm_weight if norm_weight.dtype == torch.bfloat16 else norm_weight.to(torch.bfloat16)
        layer_input = F.rms_norm(layer_input, (hidden_size,), nw, norm_eps)
    return (
        post_mix.view(*outer_shape, hc_mult, 1),
        comb.view(*outer_shape, hc_mult, hc_mult),
        layer_input.view(*outer_shape, hidden_size),
    )


def _mhc_post_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
) -> torch.Tensor:
    # res_new[t, j, h] = post_mix[t, j] * x[t, h] + sum_i res_mix[t, i, j] * residual[t, i, h]
    outer_shape = residual.shape[:-2]
    hc_mult, hidden_size = residual.shape[-2], residual.shape[-1]
    xf = x.reshape(-1, hidden_size).float()
    rf = residual.reshape(-1, hc_mult, hidden_size).float()
    pf = post_mix.reshape(-1, hc_mult, 1).float()
    cf = res_mix.reshape(-1, hc_mult, hc_mult).float()
    out = pf * xf.unsqueeze(1) + torch.bmm(cf.transpose(1, 2), rf)
    return out.to(torch.bfloat16).view(*outer_shape, hc_mult, hidden_size)


def _mhc_hip_ok(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
) -> bool:
    import vllm_strix.ops  # noqa: F401
    from vllm_strix.ops import MHC_MAX_T

    if os.environ.get("VLLM_STRIX_ERNIE55_MHC", "1") == "0":
        return False
    return (
        rms_eps > 0.0
        and residual.dim() == 3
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


def mhc_pre_strix(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _mhc_hip_ok(residual, fn, hc_scale, hc_base, norm_weight, rms_eps):
        nw = norm_weight.contiguous() if norm_weight is not None else None
        _, post, comb, li, _ = torch.ops.strix.mhc_seam(
            residual,
            None,
            None,
            None,
            fn,
            None,
            hc_scale,
            hc_base,
            nw,
            -float(rms_eps),  # negative signals ERNIE outside-sqrt RMS
            float(hc_pre_eps),
            float(hc_sinkhorn_eps),
            float(hc_post_mult_value),
            float(norm_eps),
            int(sinkhorn_repeat),
            True,
            True,
        )
        return post.unsqueeze(-1), comb, li
    return _mhc_pre_ref(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )


def mhc_pre_broadcast_strix(
    x: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    fn_broadcast: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hc_mult = fn.shape[1] // x.shape[-1]
    residual = x.unsqueeze(-2).expand(*x.shape[:-1], hc_mult, x.shape[-1]).contiguous()
    post_mix, comb_mix, layer_input = mhc_pre_strix(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=n_splits,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    return residual, post_mix, comb_mix, layer_input


def mhc_fused_post_pre_strix(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 1,
    tile_n: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.dtype == torch.bfloat16 and _mhc_hip_ok(residual, fn, hc_scale, hc_base, norm_weight, rms_eps):
        nw = norm_weight.contiguous() if norm_weight is not None else None
        res_new, post, comb, li, _ = torch.ops.strix.mhc_seam(
            residual,
            x,
            post_mix,
            res_mix,
            fn,
            None,
            hc_scale,
            hc_base,
            nw,
            -float(rms_eps),  # negative signals ERNIE outside-sqrt RMS
            float(hc_pre_eps),
            float(hc_sinkhorn_eps),
            float(hc_post_mult_value),
            float(norm_eps),
            int(sinkhorn_repeat),
            True,
            True,
        )
        return res_new, post.unsqueeze(-1), comb, li
    res_new = _mhc_post_ref(x, residual, post_mix, res_mix)
    post, comb, li = _mhc_pre_ref(
        res_new,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    return res_new, post, comb, li


def mhc_post_strix(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
) -> torch.Tensor:
    import vllm_strix.ops  # noqa: F401
    from vllm_strix.ops import MHC_MAX_T

    if (
        os.environ.get("VLLM_STRIX_ERNIE55_MHC", "1") != "0"
        and residual.dim() == 3
        and residual.shape[1] == 4
        and residual.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and 0 < residual.shape[0] <= MHC_MAX_T
    ):
        dummy = torch.empty(0, dtype=torch.float32, device=x.device)
        res_new, *_ = torch.ops.strix.mhc_seam(
            residual,
            x,
            post_mix,
            res_mix,
            dummy,
            None,
            dummy,
            dummy,
            None,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            False,
        )
        return res_new
    return _mhc_post_ref(x, residual, post_mix, res_mix)


def hc_head_fused_strix(
    hs_flat: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    """Exact PyTorch replacement for vLLM's hc_head_fused_kernel_tilelang on gfx1151."""
    num_tokens, hc_mult, hidden_size = hs_flat.shape
    if num_tokens == 0:
        return torch.empty((0, hidden_size), dtype=torch.bfloat16, device=hs_flat.device)
    x = hs_flat.reshape(num_tokens, hc_mult * hidden_size).float()
    rs = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + rms_eps)
    mix = (x @ fn.t()) * rs
    pre = torch.sigmoid(mix * hc_scale[0] + hc_base) + hc_eps
    return (pre.unsqueeze(-1) * hs_flat.float()).sum(dim=1).to(torch.bfloat16)


# ---------------------------------------------------------------------------------------------
# MXFP4 routed experts with SiTU-GLU (`SituAndMul`) for Fp8Config(store_dtype="mxfp4").
# ---------------------------------------------------------------------------------------------
def _patch_fp8_mxfp4_moe() -> None:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped

    import safetensors.torch as st

    st._TYPES.setdefault("F8_E8M0", torch.float8_e8m0fnu)

    if getattr(Fp8Config.get_quant_method, "_strix_ernie55", False):
        return

    from vllm_strix.ds41.moe import StrixDs41MoEMethod
    from vllm_strix.quant.w8 import maybe_lm_head

    class StrixErnie55MoEMethod(StrixDs41MoEMethod):
        """MXFP4 routed experts (E2M1 + E8M0/32) supporting both SwiGLU and ERNIE SiTU-GLU."""

        def process_weights_after_loading(self, layer) -> None:
            super().process_weights_after_loading(layer)
            act = str(getattr(layer.activation, "value", getattr(layer, "activation", ""))).lower()
            if act == "situ":
                self.situ_beta = float(
                    getattr(layer, "activation_situ_beta", None)
                    or getattr(self.moe, "activation_situ_beta", 4.0)
                    or 4.0
                )
                lb = getattr(layer, "activation_situ_linear_beta", None)
                if lb is None:
                    lb = getattr(self.moe, "activation_situ_linear_beta", 0.0)
                self.situ_linear_beta = float(lb or 0.0)
            else:
                self.situ_beta = 0.0
                self.situ_linear_beta = 0.0
                if act == "swiglustep" and self.limit > 0.0:
                    # Negative limit signals post-SiLU SwigluStepAndMul clamp in moe_mxfp4 / swiglu_clamp.
                    self.limit = -self.limit

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            return torch.ops.strix.moe_mxfp4(
                x,
                topk_weights,
                topk_ids,
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w2_weight,
                layer.w2_weight_scale,
                layer.expert_map,
                self.limit,
                self.situ_beta,
                self.situ_linear_beta,
            )

    orig_get_qm = Fp8Config.get_quant_method

    @wraps(orig_get_qm)
    def _get_quant_method_strix(self, layer, prefix):
        if (
            isinstance(self, Fp8Config)
            and isinstance(layer, RoutedExperts)
            and getattr(self, "store_dtype", None) == "mxfp4"
            and not is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
                match_mode=self.ignored_layers_match_mode,
            )
        ):
            return StrixErnie55MoEMethod(layer.moe_config)
        method = orig_get_qm(self, layer, prefix)
        if type(self) is Fp8Config:
            method = maybe_lm_head(layer, method)
        return method

    _get_quant_method_strix._strix_ernie55 = True
    Fp8Config.get_quant_method = _get_quant_method_strix


def _patch_sparse_indexer_tuple_q() -> None:
    """Allow ds41's SparseAttnIndexer.forward_hip patch to accept (q, None) tuples (ERNIE 5.5)."""
    from vllm.model_executor.layers import sparse_attn_indexer as sai

    orig = sai.SparseAttnIndexer.forward_hip
    if getattr(orig, "_strix_ernie55_tuple", False):
        return

    @wraps(orig)
    def _forward_hip(self, hidden_states, q_quant, k, weights):
        if isinstance(q_quant, tuple):
            q_quant = q_quant[0]
        return orig(self, hidden_states, q_quant, k, weights)

    _forward_hip._strix_ernie55_tuple = True
    sai.SparseAttnIndexer.forward_hip = _forward_hip


def _ensure_ernie_nvidia_pkg() -> None:
    """Bypass the 2-line ROCm guard in `vllm_ernie.models.ernie5_5.nvidia.__init__` cleanly,
    and shim `vllm.model_executor.model_loader.mtp_validation` if absent on vLLM 0.34+."""
    import importlib.util
    import sys
    import types

    mtp_val_name = "vllm.model_executor.model_loader.mtp_validation"
    if mtp_val_name not in sys.modules and importlib.util.find_spec(mtp_val_name) is None:
        m = types.ModuleType(mtp_val_name)
        m.is_mtp_completeness_check_enabled = lambda: False  # type: ignore[attr-defined]
        sys.modules[mtp_val_name] = m

    pkg_name = "vllm_ernie.models.ernie5_5.nvidia"
    if pkg_name in sys.modules:
        return
    import vllm_ernie.models.ernie5_5 as ernie5_5_pkg

    nvidia_dir = os.path.join(os.path.dirname(os.path.abspath(ernie5_5_pkg.__file__)), "nvidia")
    mod = types.ModuleType(pkg_name)
    mod.__file__ = os.path.join(nvidia_dir, "__init__.py")
    mod.__path__ = [nvidia_dir]
    mod.__package__ = pkg_name
    sys.modules[pkg_name] = mod


def _patch_ernie55_runtime() -> None:
    """Apply ROCm / gfx1151 patches onto `vllm_ernie.models.ernie5_5.*` modules."""
    global _MODEL_PATCHED
    if _MODEL_PATCHED:
        return
    _MODEL_PATCHED = True

    _ensure_ernie_nvidia_pkg()

    # vLLM 0.34 DeepseekV4Attention reads `config.layer_types` + `config.compress_rates`
    # instead of legacy `config.compress_ratios`; expose both as derived properties on Ernie5_5Config.
    from vllm_ernie.models.ernie5_5.config import Ernie5_5Config

    if not hasattr(Ernie5_5Config, "layer_types"):
        Ernie5_5Config.layer_types = property(  # type: ignore[attr-defined]
            lambda self: [
                "heavily_compressed_attention" if r == 128 else ("dsa" if r == -2 else f"c{r}")
                for r in self.compress_ratios
            ]
        )
    if not hasattr(Ernie5_5Config, "compress_rates"):
        Ernie5_5Config.compress_rates = property(  # type: ignore[attr-defined]
            lambda self: {
                "heavily_compressed_attention": 128,
                "dsa": 0,
                **{f"c{r}": int(r) for r in self.compress_ratios if r > 0 and r != 128},
            }
        )

    from vllm.models.deepseek_v4.amd.dspark import _insert_context_kv as amd_insert_context_kv
    from vllm.models.deepseek_v4.amd.rocm import DeepseekV4ROCMAiterMLAAttention
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import ROCMAiterMLASparseBackend
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_inv_rope_einsum
    from vllm_strix import hy4flash

    # Ensure ROCMAiterMLASparseBackend supports sinks + routes to strix::sparse_mla_bf16 on gfx1151.
    hy4flash._patch_sparse_mla_backend()
    _patch_sparse_indexer_tuple_q()

    # Strip CUDA-only Triton compile kwargs (`enable_reflect_ftz`) used by vllm_ernie's router kernels.
    try:
        from triton.runtime.jit import JITFunction

        if not getattr(JITFunction, "_strix_ernie55_triton", False):
            orig_triton_run = JITFunction.run

            @wraps(orig_triton_run)
            def _run_strip_cuda_opts(self, *args, **kwargs):
                if "enable_reflect_ftz" in kwargs and "enable_reflect_ftz" not in getattr(self, "arg_names", ()):
                    kwargs.pop("enable_reflect_ftz", None)
                return orig_triton_run(self, *args, **kwargs)

            JITFunction.run = _run_strip_cuda_opts
            JITFunction._strix_ernie55_triton = True
    except Exception:
        pass

    # 1. Patch mhc.py module functions so direct imports & runtime calls use strix::mhc_seam / exact ref.
    from vllm_ernie.models.ernie5_5 import mhc as ernie_mhc

    ernie_mhc.mhc_pre_tilelang = mhc_pre_strix
    ernie_mhc.mhc_pre_broadcast_tilelang = mhc_pre_broadcast_strix
    ernie_mhc.mhc_fused_post_pre_tilelang = mhc_fused_post_pre_strix
    ernie_mhc.mhc_post_tilelang = mhc_post_strix

    # 2. Patch nvidia/attention.py: HCA -> DeepseekV4ROCMAiterMLAAttention, DSA -> ROCMAiterMLASparseBackend,
    #    Hadacore -> Sylvester Hadamard matmul, FP8 indexer cache (no FP4 indexer), skip HALOps fused topk.
    from vllm_ernie.models.ernie5_5.nvidia import attention as ernie_attn

    ernie_attn.hadamard_rows = hadamard_rows_rocm
    ernie_attn.dsa_indexer_uses_fp4 = lambda _vllm_config: False
    ernie_attn._check_sink_backend = lambda head_size, kv_cache_dtype: None
    ernie_attn.Ernie5_5FlashMLASparseBackend = ROCMAiterMLASparseBackend
    ernie_attn.build_fused_topk_config = lambda *args, **kwargs: None
    ernie_attn.setup_fused_topk = lambda model: None

    # HCA layers use DeepSeek-V4 ROCm's fp8_ds_mla KV cache (which mutates vllm_config.cache_config.cache_dtype
    # to "fp8_ds_mla"); keep DSA layers on BF16 KV cache so strix::sparse_mla_bf16 runs natively with sinks.
    orig_dsa_init = ernie_attn.Ernie5_5DSAAttention.__init__

    @wraps(orig_dsa_init)
    def _dsa_init_rocm(self, vllm_config, *args, **kwargs):
        orig_kv = vllm_config.cache_config.cache_dtype
        if str(orig_kv).startswith("fp8"):
            vllm_config.cache_config.cache_dtype = "auto"
        try:
            orig_dsa_init(self, vllm_config, *args, **kwargs)
        finally:
            vllm_config.cache_config.cache_dtype = orig_kv

    ernie_attn.Ernie5_5DSAAttention.__init__ = _dsa_init_rocm

    # Allow Ernie5_5HCAAttentionMixin to wrap DeepseekV4ROCMAiterMLAAttention cleanly.
    orig_hca_init = ernie_attn.Ernie5_5HCAAttentionMixin.__init__

    @wraps(orig_hca_init)
    def _hca_mixin_init(self, vllm_config, prefix, **kwargs):
        # Provide defaults for NVIDIA-only attrs read by Ernie5_5HCAAttentionMixin.__init__.
        if not hasattr(self, "_tma_aligned_scales"):
            self._tma_aligned_scales = False
        if not hasattr(self, "_einsum_recipe"):
            self._einsum_recipe = (0, 0, 0)
        orig_hca_init(self, vllm_config, prefix, **kwargs)

    ernie_attn.Ernie5_5HCAAttentionMixin.__init__ = _hca_mixin_init

    class Ernie5_5HCAROCmAttention(
        ernie_attn.Ernie5_5HCAAttentionMixin, DeepseekV4ROCMAiterMLAAttention
    ):
        """HCA layer on DeepseekV4ROCMAiterMLAAttention with ERNIE gate, VHA, and strix FP8 wo_a."""

        def _rocm_o_proj(
            self, o: torch.Tensor, positions: torch.Tensor, gate: torch.Tensor
        ) -> torch.Tensor:
            wo_a = self.wo_a
            strix_s = getattr(wo_a, "strix_s", None)
            if strix_s is not None and getattr(wo_a, "quant_method", None) is not None:
                kernel = getattr(wo_a.quant_method, "kernel", None)
                if kernel is not None and hasattr(kernel, "_get_layer_params"):
                    w = kernel._get_layer_params(wo_a).weight
                    gs = kernel.weight_group_shape
                    bn, bk = int(gs[0]), int(gs[1])
                    G = self.n_local_groups
                    T = o.shape[0]
                    og = o.reshape(T, G, -1)
                    zf = torch.ops.strix.w8_grouped_linear(og, w, 0, strix_s, 2, bn, bk)
                    return self._gated_wo_b(gate)(zf)
            # BF16 reference wo_a path (attention already inverse-rotated on ROCm backend).
            z = rocm_inv_rope_einsum(
                self.rotary_emb,
                o,
                positions,
                self.rope_head_dim,
                self.n_local_groups,
                self.o_lora_rank,
                self.wo_a,
                inverse_rope=False,
            )
            return self._gated_wo_b(gate)(z.flatten(1))

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            llama_4_scaling: torch.Tensor | None = None,
        ) -> torch.Tensor:
            num_tokens = hidden_states.shape[0]
            o_padded = torch.empty(
                (num_tokens, self.padded_heads, self.head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            # Run sequential ROCm HCA pipeline so we keep `qr` for `self.o_gate(qr)` cleanly.
            aux_streams = self.aux_stream_list
            self.aux_stream_list = None
            try:
                qr_kv, kv_score, indexer_kv_score, indexer_weights = (
                    self._run_parallel_input_projections(hidden_states)
                )
                qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
                self._prepare_and_attn(
                    hidden_states,
                    qr,
                    kv,
                    qr_scale,
                    kv_score,
                    indexer_kv_score,
                    indexer_weights,
                    positions,
                    o_padded,
                )
            finally:
                self.aux_stream_list = aux_streams
            gate = self._gate(qr)
            o = self.vha(o_padded[:, : self.n_local_heads, :])
            return self._rocm_o_proj(o, positions, gate)

    def _select_hca_rocm(_kv_cache_dtype: str):
        return Ernie5_5HCAROCmAttention

    ernie_attn.Ernie5_5HCAROCmAttention = Ernie5_5HCAROCmAttention
    ernie_attn.select_ernie5_5_hca_cls = _select_hca_rocm

    # 3. Patch nvidia/model.py, nvidia/mtp.py, nvidia/dspark.py bindings.
    from vllm_ernie.models.ernie5_5.nvidia import (
        dspark as ernie_dspark,
        model as ernie_model,
        mtp as ernie_mtp,
    )

    for mod in (ernie_model, ernie_mtp, ernie_dspark):
        if hasattr(mod, "select_ernie5_5_hca_cls"):
            mod.select_ernie5_5_hca_cls = _select_hca_rocm
        if hasattr(mod, "mhc_pre_tilelang"):
            mod.mhc_pre_tilelang = mhc_pre_strix
        if hasattr(mod, "mhc_pre_broadcast_tilelang"):
            mod.mhc_pre_broadcast_tilelang = mhc_pre_broadcast_strix
        if hasattr(mod, "mhc_fused_post_pre_tilelang"):
            mod.mhc_fused_post_pre_tilelang = mhc_fused_post_pre_strix
        if hasattr(mod, "mhc_post_tilelang"):
            mod.mhc_post_tilelang = mhc_post_strix
        if hasattr(mod, "hc_head_fused_kernel_tilelang"):
            mod.hc_head_fused_kernel_tilelang = hc_head_fused_strix
        if hasattr(mod, "setup_fused_topk"):
            mod.setup_fused_topk = lambda model: None

    # Disable TileLang JIT warmup in ERNIE decoder layer & model init on ROCm.
    ernie_model.Ernie5_5DecoderLayer._register_mhc_warmup = lambda self, vllm_config, layer_id: None
    try:
        from vllm.model_executor.kernels.mhc import tilelang_kernels as tl_mhc

        if hasattr(tl_mhc, "_HC_HEAD_FUSED_TILELANG_KERNEL"):
            tl_mhc._HC_HEAD_FUSED_TILELANG_KERNEL.register_warmup = lambda *a, **kw: None
    except Exception:
        pass

    # FlashIndexer uses CUDA-only DeepGEMM + tl.extra.cuda.gdc_*; skip gracefully on ROCm.
    ernie_model.attach_flashindexer_gate = lambda indexer: logger.warning_once(
        "vllm-strix: skipping CUDA-only FlashIndexer gate on gfx1151 (scoring all indexer heads)"
    )
    ernie_model.assert_flashindexer_params_loaded = lambda *a, **kw: None

    # DSpark context KV insert -> AMD ROCm implementation.
    ernie_dspark._insert_context_kv = amd_insert_context_kv

    # Populate package exports so direct attribute lookups on `vllm_ernie.models.ernie5_5.nvidia` work too.
    import sys

    nvidia_pkg = sys.modules["vllm_ernie.models.ernie5_5.nvidia"]
    nvidia_pkg.Ernie5_5ForCausalLM = ernie_model.Ernie5_5ForCausalLM
    nvidia_pkg.Ernie5_5MTP = ernie_mtp.Ernie5_5MTP
    nvidia_pkg.Ernie5_5DSparkForCausalLM = ernie_dspark.Ernie5_5DSparkForCausalLM

    logger.info(
        "vllm_strix: patched ERNIE 5.5 Flash for ROCm/gfx1151 "
        "(DeepseekV4ROCMAiterMLAAttention HCA + sparse_mla.hip DSA + mhc.hip + MXFP4 SiTU-GLU + DSpark)"
    )


_EXPORTS = ("Ernie5_5ForCausalLM", "Ernie5_5MTP", "Ernie5_5DSparkForCausalLM")


def __getattr__(name: str):
    if name in _EXPORTS:
        import sys

        _patch_ernie55_runtime()
        return getattr(sys.modules["vllm_ernie.models.ernie5_5.nvidia"], name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register() -> None:
    """Register ERNIE 5.5 Flash ROCm/gfx1151 patches (lazy on model resolution)."""
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_STRIX_ERNIE55", "1") == "0":
        return
    # Register MXFP4 routed experts hook for Fp8Config(store_dtype="mxfp4") (ERNIE-5.5 & LingSante-3.1-flash).
    _patch_fp8_mxfp4_moe()
    try:
        import vllm_ernie.models.ernie5_5 as ernie5_5_pkg
    except ImportError:
        return

    # Point ERNIE-5.5 architectures at `vllm_strix.ernie55` so both main process and
    # ModelRegistry.inspect_model_cls subprocesses bypass the NVIDIA-only package guard
    # and apply our ROCm/gfx1151 runtime patches lazily.
    from vllm import ModelRegistry

    ernie5_5_pkg._MODEL_MODULE = __name__
    for arch, cls_name in ernie5_5_pkg.ARCHITECTURES.items():
        ModelRegistry.register_model(arch, f"{__name__}:{cls_name}")

    # Fix vllm_ernie's vLLM 0.32 `SpeculativeConfig.hf_config_override(hf_config)` wrapper to
    # forward vLLM 0.34's extra kwargs (e.g. `transformers_mtp_overrides=...`).
    try:
        from vllm.config.speculative import SpeculativeConfig
        from vllm_ernie.models.ernie5_5 import patches as ernie_patches

        ernie_patches.apply_patches()
        wrapped = getattr(SpeculativeConfig.hf_config_override, "__wrapped__", None)
        if wrapped is not None and not getattr(SpeculativeConfig.hf_config_override, "_strix_kwargs", False):
            def _hf_config_override_compat(hf_config, *args, **kwargs):
                return wrapped(ernie_patches._ernie5_hf_config_override(hf_config), *args, **kwargs)

            _hf_config_override_compat.__module__ = SpeculativeConfig.__module__
            _hf_config_override_compat.__qualname__ = "SpeculativeConfig.hf_config_override"
            _hf_config_override_compat.__wrapped__ = wrapped  # type: ignore[attr-defined]
            _hf_config_override_compat._strix_kwargs = True  # type: ignore[attr-defined]
            SpeculativeConfig.hf_config_override = staticmethod(_hf_config_override_compat)

        # vLLM 0.34 renamed SpeculativeConfig.use_eagle() -> uses_target_hidden_states (property)
        if not hasattr(SpeculativeConfig, "use_eagle"):
            SpeculativeConfig.use_eagle = lambda self: bool(self.uses_target_hidden_states)  # type: ignore[attr-defined]
        if not hasattr(SpeculativeConfig, "uses_draft_model"):
            SpeculativeConfig.uses_draft_model = lambda self: self.draft_model_config is not None  # type: ignore[attr-defined]
    except Exception as e:
        logger.debug("vllm_strix ernie55: hf_config_override compat skipped (%s)", e)

    # Fix vllm_ernie + vLLM 0.34 streaming tool-call corruption:
    # ernie5_config() inherits minimax_m2_config().arg_value_extender, which assumes the open
    # <parameter> was NOT popped by _ernie5_arg_converter. When a new <parameter> opens with an
    # empty value ("" matches prefix of "null"/"none"/"nil"), _ernie5_arg_converter pops it while
    # minimax_m2's extender stays armed and blindly appends the new parameter's value onto the
    # previous parameter's unclosed JSON string! Clearing arg_value_extender=None keeps every
    # streaming delta consistent with _ernie5_arg_converter.
    try:
        from dataclasses import replace as _dc_replace
        import functools as _ft
        from vllm_ernie.models.ernie5_5 import parser as ernie_parser

        if not getattr(ernie_parser.ernie5_config, "_strix_no_extender", False):
            _orig_ernie5_cfg = ernie_parser.ernie5_config

            @_ft.cache
            def _ernie5_config_fixed(thinking: bool = True):
                return _dc_replace(_orig_ernie5_cfg(thinking), arg_value_extender=None)

            _ernie5_config_fixed._strix_no_extender = True  # type: ignore[attr-defined]
            ernie_parser.ernie5_config = _ernie5_config_fixed
    except Exception as e:
        logger.debug("vllm_strix ernie55: ernie5_config parser patch skipped (%s)", e)

    _REGISTERED = True
    logger.info("vllm_strix: registered lazy ROCm/gfx1151 ERNIE-5.5-Flash adapter")
