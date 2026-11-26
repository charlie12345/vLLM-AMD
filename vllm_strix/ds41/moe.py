# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 routed experts on gfx1151: the checkpoint's MXFP4 weights as they are, our kernels.

Replaces vLLM's Mxfp4MoEMethod (which on gfx1151 resolves to the OAI Triton backend) for the V4.1
quant config. Each tensor-parallel rank may own an uneven share of the expert intermediate dimension
(the desktop rank has less free memory): rows come from strix_shard.json next to a per-rank
checkpoint written by tools/ds41_fetch_rank.py (tensors already sliced), or from
VLLM_STRIX_DS41_ROWS0 with the stock checkpoint (sliced at load). The MoE all-reduce sums the
partial down projections, so any row split gives the same result.
"""
from __future__ import annotations

import json
import os

import torch

from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.utils import set_weight_attrs

import vllm_strix.ops  # noqa: F401  (torch.ops.strix.moe_mxfp4)

logger = init_logger("vllm.strix.ds41")


def _shard_info() -> dict | None:
    from vllm.config import get_current_vllm_config

    try:
        path = os.path.join(get_current_vllm_config().model_config.model, "strix_shard.json")
    except Exception:
        return None
    if os.path.exists(path):
        return json.load(open(path))
    return None


def rank_rows(inter_full: int) -> tuple[int, int]:
    """[lo, hi) of the expert intermediate dimension owned by this TP rank."""
    tp, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
    info = _shard_info()
    if info is not None:
        if info["rank"] != rank or info["inter"] != inter_full:
            raise RuntimeError(f"strix_shard.json is for rank {info['rank']} / inter {info['inter']}, "
                               f"this is rank {rank} / inter {inter_full}")
        lo, hi = info["expert_rows"]
        return lo, hi
    rows0 = os.environ.get("VLLM_STRIX_DS41_ROWS0")
    if tp == 2 and rows0:
        r0 = int(rows0)
        assert r0 % 32 == 0 and 0 < r0 < inter_full
        return (0, r0) if rank == 0 else (r0, inter_full)
    per = inter_full // tp
    return rank * per, (rank + 1) * per


class StrixDs41MoEMethod(FusedMoEMethodBase):
    def __init__(self, moe):
        super().__init__(moe)

    def maybe_roundup_sizes(self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config):
        return hidden_size, intermediate_size_per_partition

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype,
                       **extra_weight_attrs):
        tp = get_tensor_model_parallel_world_size()
        inter_full = intermediate_size_per_partition * tp
        lo, hi = rank_rows(inter_full)
        I, H, E = hi - lo, hidden_size, num_experts
        assert I % 32 == 0 and H % 256 == 0, (I, H)
        self.rows, self.inter_full, self.I = (lo, hi), inter_full, I
        extra_weight_attrs.pop("weight_loader", None)
        loader = self._make_loader(lo, hi, inter_full)
        for name, shape in (("w13_weight", (E, 2 * I, H // 2)), ("w13_weight_scale", (E, 2 * I, H // 32)),
                            ("w2_weight", (E, H, I // 2)), ("w2_weight_scale", (E, H, I // 32))):
            p = torch.nn.Parameter(torch.zeros(shape, dtype=torch.uint8), requires_grad=False)
            layer.register_parameter(name, p)
            set_weight_attrs(p, extra_weight_attrs)
            set_weight_attrs(p, {"weight_loader": loader})
        layer.params_dtype = params_dtype
        if get_tensor_model_parallel_rank() == 0 or lo != 0:
            logger.info_once("strix ds41 MoE: expert rows [%d, %d) of %d on this rank (MXFP4 decode kernel, "
                             "dequant+GEMM prefill)", lo, hi, inter_full)

    @staticmethod
    def _make_loader(lo: int, hi: int, inter_full: int):
        I = hi - lo

        def loader(param, loaded, weight_name, shard_id, expert_id, return_success=False):
            w = loaded
            if w.dtype in (torch.int8, torch.float8_e8m0fnu):
                w = w.view(torch.uint8)
            scale = "scale" in weight_name
            if shard_id in ("w1", "w3"):  # [inter, ...]: rows
                if w.shape[0] == inter_full and I != inter_full:
                    w = w[lo:hi]
                assert w.shape[0] == I, (weight_name, tuple(w.shape), I)
                off = 0 if shard_id == "w1" else I
                param.data[expert_id, off:off + I].copy_(w)
            elif shard_id == "w2":  # [hidden, inter/per]: columns
                per = 32 if scale else 2
                if w.shape[1] * per == inter_full and I != inter_full:
                    w = w[:, lo // per:hi // per]
                assert w.shape[1] * per == I, (weight_name, tuple(w.shape), I)
                param.data[expert_id].copy_(w)
            else:
                raise ValueError(f"unexpected shard id {shard_id} for {weight_name}")
            return True if return_success else None

        return loader

    def get_fused_moe_quant_config(self, layer):
        return None

    def process_weights_after_loading(self, layer) -> None:
        lim = getattr(layer, "swiglu_limit", None)
        self.limit = float(lim) if lim else 0.0
        if getattr(layer, "apply_router_weight_on_input", False):
            raise NotImplementedError("strix ds41 MoE: router weight on input")

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        return torch.ops.strix.moe_mxfp4(x, topk_weights, topk_ids, layer.w13_weight, layer.w13_weight_scale,
                                         layer.w2_weight, layer.w2_weight_scale, layer.expert_map, self.limit)
