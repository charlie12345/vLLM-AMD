# SPDX-License-Identifier: Apache-2.0
"""Opt-in 8-bit/4-bit dense weights + sharded argmax for the DeepSeek-V4.1 DFly2 drafter.

- VLLM_STRIX_DFLY_W8=1: requantise DFly2 BF16 dense projections to FP8 32x32 blocks (strix::w8_linear).
- VLLM_STRIX_DFLY_W4=1: requantise DFly2 BF16 dense projections to INT4 g128 (strix::w4_linear, 4x fewer bytes).
- VLLM_STRIX_DFLY_SHARD_ARGMAX=1 (default on): on TP > 1 with greedy draft sampling, compute per-shard
  local argmax and all-gather only 8 bytes/request instead of the full 258 KiB vocabulary per slot
  (32,000x less USB4 traffic across the 5 sequential DFly2 sampling slots).
"""
from __future__ import annotations

import os

import torch

import vllm_strix.ops  # noqa: F401  (torch.ops.strix.w8_linear / w4_linear)


def _quant_fp8_blocks(w: torch.Tensor):
    N, K = w.shape
    blk = w.float().view(N // 32, 32, K // 32, 32)
    amax = blk.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    s = amax / 448.0
    q = (blk / s[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(N, K)
    return q.contiguous(), s.contiguous()


def _quant_int4_g128(w: torch.Tensor):
    from vllm_strix.ds41 import dense4

    N, K = w.shape
    pw, pz, ps = [], [], []
    for r0 in range(0, N, 2048):
        a, b, c = dense4.quantize_rows(w[r0:min(N, r0 + 2048)].float())
        pw.append(a)
        pz.append(b)
        ps.append(c)
    return torch.cat(pw), torch.cat(pz), torch.cat(ps).bfloat16()


def _dfly_quant_mode() -> str:
    if os.environ.get("VLLM_STRIX_DFLY_W4", "0") == "1":
        return "w4"
    if os.environ.get("VLLM_STRIX_DFLY_W8", "0") == "1":
        return "w8"
    return "0"


def _apply_dfly_quant(layer, w: torch.Tensor, prefix: str, mode: str, log) -> bool:
    if w.dtype != torch.bfloat16 or w.dim() != 2 or "wo_a" in prefix:
        return False
    if mode == "w4" and w.shape[1] % 128 == 0:
        layer.strix_w4, layer.strix_z4, layer.strix_s4 = _quant_int4_g128(w)
        layer.weight = None
        log.info("strix dfly w4: %s %s -> INT4 g128", prefix, tuple(w.shape))
        return True
    if w.shape[0] % 32 == 0 and w.shape[1] % 32 == 0:
        layer.strix_w8, layer.strix_s8 = _quant_fp8_blocks(w)
        layer.weight = None
        log.info("strix dfly w8: %s %s -> FP8 32x32 blocks", prefix, tuple(w.shape))
        return True
    return False


def _run_dfly_quant(layer, x, bias):
    if getattr(layer, "strix_w4", None) is not None:
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w4_linear(x, layer.strix_w4, layer.strix_s4, layer.strix_z4, 2, 128, bias)
    if getattr(layer, "strix_w8", None) is not None:
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w8_linear(x, layer.strix_w8, 0, layer.strix_s8, 2, 32, 32, bias)
    return None


def patch_dfly_w8() -> None:
    mode = _dfly_quant_mode()
    if mode == "0":
        return
    try:
        from vllm.models.deepseek_v41.nvidia import dfly as d
    except Exception:  # vLLM without DFly2 (0.34)
        return
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    log = init_logger("vllm.strix.ds41")

    class StrixDFlyW8LinearMethod(UnquantizedLinearMethod):
        def process_weights_after_loading(self, layer) -> None:
            super().process_weights_after_loading(layer)
            if (getattr(layer, "strix_w8", None) is not None
                    or getattr(layer, "strix_w4", None) is not None
                    or getattr(layer, "weight", None) is None):
                return  # already converted by the generic dfly.* patch (patch_dfly_w8_modules)
            _apply_dfly_quant(layer, layer.weight.data, getattr(layer, "prefix", ""), mode, log)

        def apply(self, layer, x, bias=None):
            out = _run_dfly_quant(layer, x, bias)
            return super().apply(layer, x, bias) if out is None else out

    cls = d.DFlyQuantConfig
    if getattr(cls.get_quant_method, "_strix", False):
        return
    orig = cls.get_quant_method

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            return StrixDFlyW8LinearMethod()
        return orig(self, layer, prefix)

    get_quant_method._strix = True
    cls.get_quant_method = get_quant_method


def patch_dfly_w8_modules() -> None:
    """Quantise DFly2 modules built without a quant config (prefix 'dfly.', except wo_a and routers),
    and enable TP-sharded local argmax for DFly2 greedy draft sampling."""
    if os.environ.get("VLLM_STRIX_DFLY_SHARD_ARGMAX", "1") == "1":
        _patch_dfly_sharded_argmax()
    mode = _dfly_quant_mode()
    if mode == "0":
        return
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    log = init_logger("vllm.strix.ds41")
    cls = UnquantizedLinearMethod
    if getattr(cls, "_strix_dfly_w8", False):
        return
    orig_pw = cls.process_weights_after_loading
    orig_apply = cls.apply

    def process_weights_after_loading(self, layer) -> None:
        orig_pw(self, layer)
        prefix = getattr(layer, "prefix", "")
        w = getattr(layer, "weight", None)
        # routers (GateLinear) and wo_a read their weight directly instead of calling apply(): leave them BF16
        if (not prefix.startswith("dfly.") or "wo_a" in prefix or prefix.endswith(".gate")
                or type(layer).__name__ == "GateLinear" or w is None):
            return
        _apply_dfly_quant(layer, w.data, prefix, mode, log)

    def apply(self, layer, x, bias=None):
        out = _run_dfly_quant(layer, x, bias)
        return orig_apply(self, layer, x, bias) if out is None else out

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply
    cls._strix_dfly_w8 = True


def _patch_dfly_sharded_argmax() -> None:
    try:
        from vllm.models.hy_v4.common.dfly_speculator import HYV4DFlySpeculator
    except Exception:
        return
    if getattr(HYV4DFlySpeculator._sample_step, "_strix_sharded", False):
        return
    from vllm.distributed import get_tp_group
    from vllm.logger import init_logger

    log = init_logger("vllm.strix.ds41")
    orig_sample = HYV4DFlySpeculator._sample_step

    def _sample_step(self, step: int, hidden: torch.Tensor, **kwargs) -> torch.Tensor:
        if kwargs.get("logits_as_input") or getattr(self, "use_logit_correction", False):
            return orig_sample(self, step, hidden, **kwargs)
        lm_head = getattr(self.model, "lm_head", None)
        lp = getattr(self.model, "logits_processor", None)
        if (self.draft_logits is None and lm_head is not None and lp is not None
                and getattr(lm_head, "tp_size", 1) > 1 and hasattr(lm_head, "vocab_start_index")):
            local_logits = lp._get_logits(hidden, lm_head, None, skip_gather=True)
            if local_logits is not None:
                v_start = int(lm_head.vocab_start_index)
                v_end = int(lm_head.vocab_end_index)
                org_v = int(lp.org_vocab_size)
                if v_end > org_v:
                    valid_cols = max(0, org_v - v_start)
                    local_logits = local_logits[..., :valid_cols]
                vals, idx = local_logits.max(dim=-1)
                g_idx = (idx + v_start).to(torch.int32)
                packed = torch.stack((vals.float().view(torch.int32), g_idx), dim=-1).contiguous()
                tp = int(lm_head.tp_size)
                B = hidden.shape[0]
                gathered = get_tp_group().all_gather(packed, dim=0).view(tp, B, 2)
                g_vals = gathered[..., 0].view(torch.float32)
                g_idxs = gathered[..., 1]
                best = g_vals.argmax(dim=0)
                return g_idxs[best, torch.arange(B, device=hidden.device)].to(torch.int64)
        return orig_sample(self, step, hidden, **kwargs)

    _sample_step._strix_sharded = True
    HYV4DFlySpeculator._sample_step = _sample_step
    log.info("strix dfly: enabled TP-sharded local argmax (8 B/req vs full-vocab all_gather)")
