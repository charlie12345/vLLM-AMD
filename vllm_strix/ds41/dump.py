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
