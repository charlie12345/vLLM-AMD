# SPDX-License-Identifier: Apache-2.0
"""Opt-in sublayer dump for checking DeepSeek-V4.1 against tests/ds41_ref.py.

VLLM_STRIX_DS41_DUMP=/path/out.pt and VLLM_STRIX_DS41_DUMP_T=<prompt tokens>: on TP rank 0, the first
forward with exactly that many tokens saves each decoder layer's attention output (L{i}.attn), MoE
output (L{i}.ffn) and Engram-updated hc stream (L{i}.engram) as float32.
"""
from __future__ import annotations

import os

import torch

_store: dict = {}
_done = False


def patch_dump() -> None:
    path = os.environ.get("VLLM_STRIX_DS41_DUMP")
    if not path:
        return
    want_t = int(os.environ.get("VLLM_STRIX_DS41_DUMP_T", "0"))
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.models.deepseek_v41.amd import model as m

    cls = m.DeepseekV4Model
    if getattr(cls.forward, "_strix_dump", False):
        return
    orig = cls.forward

    def hook(key):
        def f(_mod, _inp, out):
            o = out[0] if isinstance(out, tuple) else out
            if _done or o.shape[0] != want_t or get_tensor_model_parallel_rank() != 0:
                return
            _store[key] = o.detach().float().cpu()
        return f

    def forward(self, *args, **kwargs):
        global _done
        if not getattr(self, "_strix_hooks", False):
            for i, layer in enumerate(self.layers):
                if not hasattr(layer, "attn"):
                    continue
                layer.attn.register_forward_hook(hook(f"L{i}.attn"))
                layer.ffn.register_forward_hook(hook(f"L{i}.ffn"))
                if getattr(layer, "engram", None) is not None:
                    layer.engram.register_forward_hook(hook(f"L{i}.engram"))
            self._strix_hooks = True
        out = orig(self, *args, **kwargs)
        if not _done and _store and get_tensor_model_parallel_rank() == 0:
            torch.save(dict(_store), path)
            _done = True
        return out

    forward._strix_dump = True
    cls.forward = forward


def patch_selfbench() -> None:
    """VLLM_STRIX_DS41_SELFBENCH=1: after the first 1-token forward, time strix::moe_mxfp4 on layer 0's real
    expert weights in the worker (standalone, random routing) and log it; isolates in-model vs kernel speed."""
    if os.environ.get("VLLM_STRIX_DS41_SELFBENCH", "0") != "1":
        return
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.logger import init_logger
    from vllm.models.deepseek_v41.amd import model as m

    log = init_logger("vllm.strix.ds41")
    cls = m.DeepseekV4Model
    orig = cls.forward
    state = {"done": False}

    def forward(self, input_ids, positions, *args, **kwargs):
        out = orig(self, input_ids, positions, *args, **kwargs)
        if (not state["done"] and positions.shape[0] == 1 and not torch.cuda.is_current_stream_capturing()):
            state["done"] = True
            ex = next((mod for mod in self.layers[0].ffn.modules() if hasattr(mod, "w13_weight")), None)
            if ex is None:
                log.warning("strix selfbench: no expert weights found")
                return out
            w13, s13, w2, s2 = ex.w13_weight, ex.w13_weight_scale, ex.w2_weight, ex.w2_weight_scale
            E, H = w13.shape[0], w13.shape[2] * 2
            x = torch.randn(1, H, device=w13.device).bfloat16()
            tw = torch.rand(1, 6, device=w13.device)
            g = torch.Generator(device="cpu").manual_seed(0)
            ids = [torch.randperm(E, generator=g)[:6].int().view(1, 6).to(w13.device) for _ in range(32)]
            ts = []
            for i in range(80):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                torch.ops.strix.moe_mxfp4(x, tw, ids[i % 32], w13, s13, w2, s2, None, 10.0)
                b.record()
                ts.append((a, b))
            torch.cuda.synchronize()
            d = sorted(a.elapsed_time(b) * 1000 for a, b in ts[10:])
            log.info("strix selfbench rank %d: moe_mxfp4 layer0 real weights median %.0f us (p90 %.0f), w13 %s",
                     get_tensor_model_parallel_rank(), d[len(d) // 2], d[int(len(d) * 0.9)], tuple(w13.shape))
        return out

    cls.forward = forward
