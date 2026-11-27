# SPDX-License-Identifier: Apache-2.0
"""i-quant (IQ1_M / IQ2_XXS / IQ2_XS) kernels vs gguf-py on real ISTA-DASLab GSQ-RCO DeepSeek-V4.1 expert slabs
(~/models/ista-gsq-rco/samples, 8 experts of a gate tensor each): dequant exactness, GEMV accuracy, bandwidth.
GPU: window."""
import json
import time

import numpy as np
import torch
from gguf import GGMLQuantizationType as T
from gguf import quants

from vllm_strix import _C

TYPE_ID = {"IQ2_XXS": 16, "IQ2_XS": 17, "IQ1_M": 29}
BLOCK = {"IQ2_XXS": 66, "IQ2_XS": 74, "IQ1_M": 56}
meta = json.load(open("/home/caf/models/ista-gsq-rco/samples/meta.json"))
stream = torch.cuda.current_stream().cuda_stream
for name, m in meta.items():
    if m["type"] not in TYPE_ID:
        continue
    E, N, K = m["shape"]
    rows = E * N
    raw = np.fromfile(m["path"], dtype=np.uint8)
    ref = torch.from_numpy(quants.dequantize(raw, T[m["type"]]).reshape(rows, K).copy())
    w = torch.from_numpy(raw).cuda()
    row_bytes = K // 256 * BLOCK[m["type"]]
    out = torch.empty(rows, K, dtype=torch.bfloat16, device="cuda")
    _C.iq_dequant(TYPE_ID[m["type"]], w.data_ptr(), row_bytes, rows, K, out.data_ptr(), stream)
    torch.cuda.synchronize()
    exact = torch.equal(out.cpu(), ref.bfloat16())
    maxd = (out.cpu().float() - ref).abs().max().item()
    line = f"{m['type']:8s} {name}: dequant bit-exact(bf16) {exact} max|d| {maxd:.2e}"
    print(line, flush=True)
    line = "   "
    for M in (1, 5):
        x = (torch.randn(M, K) * 0.5).bfloat16()
        y = torch.empty(M, rows, dtype=torch.bfloat16, device="cuda")
        xc = x.cuda()
        args = (TYPE_ID[m["type"]], xc.data_ptr(), xc.stride(0), w.data_ptr(), row_bytes, y.data_ptr(), y.stride(0), M,
                rows, K, stream)
        _C.iq_gemv(*args)
        torch.cuda.synchronize()
        exp = x.float() @ ref.t()
        rel = ((y.cpu().float() - exp).norm() / exp.norm()).item()
        n = 50
        t0 = time.perf_counter()
        for _ in range(n):
            _C.iq_gemv(*args)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        mx = rows * K * (0.5 + 1 / 32) / 205e9  # MXFP4 time at the measured 205 GB/s
        line += (f" | M={M}: rel {rel:.1e} {dt * 1e6:6.0f} us {raw.size / dt / 1e9:5.0f} GB/s ({mx / dt:.2f}x vs MXFP4 at roofline)")
        ws = torch.empty(M * K * 2, dtype=torch.uint8, device="cuda")
        a8 = (TYPE_ID[m["type"]], xc.data_ptr(), xc.stride(0), w.data_ptr(), row_bytes, y.data_ptr(), y.stride(0), M,
              rows, K, ws.data_ptr(), stream)
        _C.iq_gemv_q8(*a8)
        torch.cuda.synchronize()
        rel8 = ((y.cpu().float() - exp).norm() / exp.norm()).item()
        t0 = time.perf_counter()
        for _ in range(n):
            _C.iq_gemv_q8(*a8)
        torch.cuda.synchronize()
        dt8 = (time.perf_counter() - t0) / n
        line += f" || q8 M={M}: rel {rel8:.1e} {dt8 * 1e6:6.0f} us {raw.size / dt8 / 1e9:5.0f} GB/s ({mx / dt8:.2f}x vs MXFP4)"
    print(line, flush=True)
