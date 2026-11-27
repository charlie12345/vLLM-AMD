# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 MXFP8 dense layers (FP8-E4M3 weights, E8M0 scale per 32x32 block) on gfx1151.

vLLM resolves these to EmulationMxfp8LinearKernel on RDNA: BF16 copies of every dense weight (twice the
memory and decode bytes) and MXFP8-quantised activations. Here the FP8 weights stay as stored and
strix::w8_linear computes with the model-dtype activations (no activation quantisation): decode GEMV
streams the FP8 bytes; larger batches dequantise to BF16 and use hipBLASLt. The per-row expanded
E8M0 scales vLLM keeps are folded back into one f32 scale per 32x32 block when the rows agree.
"""
from __future__ import annotations

import torch

from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

import vllm_strix.ops  # noqa: F401  (torch.ops.strix.w8_linear)
from vllm_strix.ds41 import dense4

import os

_PAD = os.environ.get("VLLM_STRIX_W8_PAD", "0") == "1"


class StrixMxfp8LinearMethod(ModelOptLinearMethod):
    def process_weights_after_loading(self, layer) -> None:
        w, s = layer.weight.data, layer.weight_scale.data
        assert w.dtype == torch.float8_e4m3fn and s.dtype == torch.uint8, (w.dtype, s.dtype)
        N, K = w.shape
        assert s.shape == (N, K // 32), (tuple(s.shape), N, K)
        bn = 1
        if N % 32 == 0:
            blk = s.view(N // 32, 32, K // 32)
            if bool((blk == blk[:, :1]).all()):
                s, bn = blk[:, 0], 32
        layer.strix_s = torch.ldexp(torch.ones(s.shape, dtype=torch.float32, device=s.device),
                                    s.to(torch.int32) - 127).contiguous()
        layer.strix_bn = bn
        layer.weight_scale = None  # the expanded uint8 copy is no longer needed
        if _PAD and K % 4096 == 0 and not dense4.wanted(getattr(layer, "prefix", ""), K):
            # Rows that are a multiple of 4 KiB alias the same DRAM/MALL channels when the GEMV streams many rows
            # at once (wo_b K=8192: 160 vs ~225 GB/s). Keep [N, K] as a view into rows padded by 128 bytes; the
            # kernels take the row stride from the tensor.
            padded = torch.empty((N, K + 128), dtype=w.dtype, device=w.device)
            padded[:, :K].copy_(w)
            layer.weight = torch.nn.Parameter(padded[:, :K], requires_grad=False)
            w = layer.weight.data
        prefix = getattr(layer, "prefix", "")
        if dense4.wanted(prefix, K):
            saved = dense4.load_gptq(prefix)
            if saved is None and prefix.endswith("wo_a"):  # grouped: one GPTQ file per output group
                parts, g = [], 0
                while (d := dense4.load_gptq(f"{prefix}#g{g}")) is not None:
                    parts.append(d)
                    g += 1
                if parts:
                    saved = {k: torch.cat([d[k] for d in parts]) for k in ("w4", "z4", "s4")}
            if saved is not None and saved["w4"].shape[0] == N:
                w4, z4, s4 = saved["w4"], saved["z4"], saved["s4"]
                kind = "GPTQ"
            else:
                w4, z4, s4 = dense4.requantize(w, layer.strix_s, bn)
                kind = "RTN"
            if _PAD and w4.shape[1] % 2048 == 0:
                padded = torch.empty((N, w4.shape[1] + 128), dtype=w4.dtype, device=w4.device)
                padded[:, :w4.shape[1]].copy_(w4)
                w4 = padded[:, :w4.shape[1]]
            layer.strix_w4, layer.strix_z4, layer.strix_s4 = w4, z4, s4
            layer.weight = None  # drop the FP8 bytes; apply() and the wo_a patch use the INT4 copy
            layer.strix_s = None
            from vllm.logger import init_logger

            init_logger("vllm.strix.ds41").info("strix ds41 dense4: %s %s -> INT4 g128 (%s)", prefix, tuple(w.shape), kind)

    def apply(self, layer, x, bias=None):
        c = dense4.calib()
        if c is not None and getattr(layer, "weight", None) is not None:
            c.observe(layer, getattr(layer, "prefix", ""), x)
        if getattr(layer, "strix_w4", None) is not None:
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(x.dtype)
            return torch.ops.strix.w4_linear(x, layer.strix_w4, layer.strix_s4, layer.strix_z4, 2, 128, bias)
        return torch.ops.strix.w8_linear(x, layer.weight, 0, layer.strix_s, 2, layer.strix_bn, 32, bias)
