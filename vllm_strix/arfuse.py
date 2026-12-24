# SPDX-License-Identifier: Apache-2.0
"""Decode all-reduce fused with the residual add + RMSNorm after it (VLLM_STRIX_AR_RMS, default on).

Each decoder layer ends a TP all-reduce (after o_proj, after the MoE) that is followed directly by
vLLM's fused_add_rms_norm. For decode-sized rows (<= 16 KiB) one single-block USB4 kernel
(Channel.allreduce_add_rmsnorm) does the exchange, the sum, the residual add and the norm, which
drops one graph kernel and its launch gap per all-reduce (188 per token on Qwen3-235B).

- strix::ar_add_rmsnorm: the fused op; larger batches run all-reduce + vLLM's fused_add_rms_norm.
- StrixAllReduceFusionPass: post-grad pattern all_reduce -> fused_add_rms_norm (same shape as
  vLLM's AITER pass), inserted into vLLM's PostGradPassManager.
- Qwen3-MoE: the MoE all-reduce runs inside the opaque moe op, so the sparse block defers it
  (moe_config.skip_final_all_reduce, as vLLM's DeepSeek-V3.2 / Inkling AMD models do) and
  all-reduces in the graph, where the pass can see it.
"""

from __future__ import annotations

import os

import torch

_DT = {torch.bfloat16: 0, torch.float16: 1}


def _channel():
    from vllm.distributed.parallel_state import get_tp_group

    return getattr(get_tp_group().device_communicator, "_usb4", None)


def _ar_add_rmsnorm(input_: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                    epsilon: float) -> tuple[torch.Tensor, torch.Tensor]:
    ch = _channel()
    x = input_.contiguous()
    res = residual.contiguous()
    if (ch is not None and x.dtype in _DT and res.dtype == x.dtype and weight.dtype == x.dtype
            and weight.is_contiguous() and x.shape == res.shape and x.dim() >= 1):
        H = x.shape[-1]
        rows = x.numel() // H if H else 0
        out = torch.empty_like(x)
        res_out = torch.empty_like(res)
        if rows and ch.allreduce_add_rmsnorm(out.data_ptr(), res_out.data_ptr(), x.data_ptr(), res.data_ptr(),
                                             weight.data_ptr(), rows, H, float(epsilon), _DT[x.dtype],
                                             torch.cuda.current_stream().cuda_stream):
            return out, res_out
    from vllm import _custom_ops as ops
    from vllm.distributed import tensor_model_parallel_all_reduce

    out = tensor_model_parallel_all_reduce(x)  # a fresh tensor: normalised in place below
    res_out = res.clone()
    ops.fused_add_rms_norm(out, res_out, weight, epsilon)
    return out, res_out


def _ar_add_rmsnorm_fake(input_, residual, weight, epsilon):
    return torch.empty_like(input_), torch.empty_like(residual)


_op_registered = False


def _register_op() -> None:
    global _op_registered
    if _op_registered:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    from vllm_strix.ops import strix_lib

    direct_register_custom_op("ar_add_rmsnorm", _ar_add_rmsnorm, fake_impl=_ar_add_rmsnorm_fake,
                              target_lib=strix_lib)
    _op_registered = True


def _make_pass_classes():
    import vllm.ir.ops
    from vllm.compilation.passes.fusion.allreduce_rms_fusion import BasePattern
    from vllm.compilation.passes.vllm_inductor_pass import (VllmFusionPatternMatcherPass, VllmInductorPass,
                                                            VllmPatternReplacement)
    from vllm.distributed import tensor_model_parallel_all_reduce

    class StrixAllreduceFusedAddRMSNormPattern(BasePattern, VllmPatternReplacement):
        def __init__(self, epsilon: float, dtype: torch.dtype, device: str | None) -> None:
            super().__init__(dtype, device)
            self.epsilon = epsilon

        def get_inputs(self) -> list[torch.Tensor]:
            return [self.empty(5, 16), self.empty(5, 16), self.empty(16)]

        @property
        def pattern(self):
            def _pattern(residual, input, weight):
                allreduce_output = tensor_model_parallel_all_reduce(input)
                rms, residual = vllm.ir.ops.fused_add_rms_norm(allreduce_output, residual, weight, self.epsilon)
                return rms, residual

            return _pattern

        @property
        def replacement(self):
            def _replacement(residual, input, weight):
                r = torch.ops.strix.ar_add_rmsnorm(input, residual, weight.to(input.dtype), self.epsilon)
                return r[0], r[1]

            return _replacement

    class StrixAllreduceFusedAddRMSNormOutputOnlyPattern(StrixAllreduceFusedAddRMSNormPattern):
        """The model's final norm: the residual output is dead."""

        @property
        def pattern(self):
            pattern = super().pattern
            return lambda residual, input, weight: pattern(residual, input, weight)[0]

        @property
        def replacement(self):
            replacement = super().replacement
            return lambda residual, input, weight: replacement(residual, input, weight)[0]

    class StrixAllReduceFusionPass(VllmFusionPatternMatcherPass):
        def __init__(self, config) -> None:
            super().__init__(config, "strix_allreduce_rms_fusion_pass")
            for eps in (1e-5, 1e-6):
                self.register(StrixAllreduceFusedAddRMSNormPattern(eps, self.model_dtype, self.device))
                self.register(StrixAllreduceFusedAddRMSNormOutputOnlyPattern(eps, self.model_dtype, self.device))
                torch._inductor.pattern_matcher._seen_patterns.clear()

        @VllmInductorPass.time_and_log
        def __call__(self, graph) -> None:
            self.matched_count = self.pm_pass.apply(graph)
            type(self).match_table[self.pass_name] += self.matched_count
            from vllm.logger import init_logger

            init_logger("vllm.strix.arfuse").info("strix AR+RMSNorm fusion: %d matches in this graph",
                                                  self.matched_count)

    return StrixAllReduceFusionPass


def _patch_pass_manager() -> None:
    from vllm.compilation.passes import pass_manager as pmod

    if getattr(pmod.PostGradPassManager, "_strix_ar_rms", False):
        return
    orig_configure = pmod.PostGradPassManager.configure

    def configure(self, config):
        orig_configure(self, config)
        from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() <= 1:
            return
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(config, check_compile=False):
            p = _make_pass_classes()(config)
        # right after no-op elimination, before the norm passes consume fused_add_rms_norm
        idx = 1 if self.passes and type(self.passes[0]).__name__ == "NoOpEliminationPass" else 0
        self.passes.insert(idx, p)

    pmod.PostGradPassManager.configure = configure
    pmod.PostGradPassManager._strix_ar_rms = True


def _patch_qwen3_moe() -> None:
    import vllm.model_executor.models.qwen3_moe as q

    cls = q.Qwen3MoeSparseMoeBlock
    if getattr(cls, "_strix_ar_rms", False):
        return
    orig_init, orig_forward = cls.__init__, cls.forward

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._strix_defer_ar = (getattr(self, "tp_size", 1) > 1 and not getattr(self, "is_sequence_parallel", False)
                                and hasattr(self.experts, "moe_config"))
        if self._strix_defer_ar:
            self.experts.moe_config.skip_final_all_reduce = True

    def forward(self, hidden_states):
        out = orig_forward(self, hidden_states)
        if getattr(self, "_strix_defer_ar", False):
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
        return out

    cls.__init__, cls.forward, cls._strix_ar_rms = __init__, forward, True


def _patch_fused_allreduce_rms_norm() -> None:
    """Route eager vLLM fused_allreduce_rms_norm (DeepseekV32 / GlmLoop) to strix::ar_add_rmsnorm."""
    import sys

    try:
        from vllm.models.common.ops import fused_allreduce_rms_norm as farm
    except ImportError:
        return
    if not getattr(farm.fused_allreduce_rms_norm, "_strix_ar_rms", False):
        from functools import wraps

        orig = farm.fused_allreduce_rms_norm
        max_bytes = int(os.environ.get("VLLM_STRIX_USB4_AR_RMS_MAX", "262144"))

        @wraps(orig)
        def _fused_ar_rms_strix(hidden_states: torch.Tensor, residual: torch.Tensor | None, norm):
            if (
                residual is not None
                and hidden_states.dtype in _DT
                and residual.dtype == hidden_states.dtype
                and norm.weight.dtype == hidden_states.dtype
                and hidden_states.numel() * hidden_states.element_size() <= max_bytes
                and hidden_states.shape[-1] <= 8192
                and _channel() is not None
            ):
                from vllm.distributed import get_tensor_model_parallel_world_size

                if get_tensor_model_parallel_world_size() > 1:
                    from vllm.logger import init_logger

                    init_logger("vllm.strix.arfuse").info_once(
                        "strix AR+RMSNorm eager fused_allreduce_rms_norm active (shape=%s, bytes=%d)",
                        tuple(hidden_states.shape),
                        hidden_states.numel() * hidden_states.element_size(),
                    )
                    return torch.ops.strix.ar_add_rmsnorm(
                        hidden_states, residual, norm.weight, float(norm.variance_epsilon)
                    )
            return orig(hidden_states, residual, norm)

        _fused_ar_rms_strix._strix_ar_rms = True  # type: ignore[attr-defined]
        farm.fused_allreduce_rms_norm = _fused_ar_rms_strix

    # Always refresh already-imported module bindings in ROCm eager models.
    fn = farm.fused_allreduce_rms_norm
    for mod_name in (
        "vllm.models.deepseek_v32.amd.model",
        "vllm.models.glm_loop.amd.model",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "fused_allreduce_rms_norm"):
            mod.fused_allreduce_rms_norm = fn


def register() -> None:
    if os.environ.get("VLLM_STRIX_AR_RMS", "1") != "1":
        return
    _register_op()
    _patch_pass_manager()
    _patch_qwen3_moe()
    _patch_fused_allreduce_rms_norm()
