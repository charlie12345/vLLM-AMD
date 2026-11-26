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

    def apply(self, layer, x, bias=None):
        return torch.ops.strix.w8_linear(x, layer.weight, 0, layer.strix_s, 2, layer.strix_bn, 32, bias)
