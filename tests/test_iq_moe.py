# SPDX-License-Identifier: Apache-2.0
"""Fused i-quant MoE decode (strix iq_moe_q8) vs a torch reference on real ISTA-DASLab GSQ-RCO expert slabs
(8 experts of layers 0 / 10 / 17: IQ1_M, IQ2_XXS, IQ2_XS gate/up with their down types). GPU: window."""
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
torch.manual_seed(0)
LIMIT, TOPK = 10.0, 6


def load(name):
    m = meta[name]
    raw = np.fromfile(m["path"], dtype=np.uint8)
    w = torch.from_numpy(quants.dequantize(raw, T[m["type"]]).reshape(m["shape"]).copy())
    return m["type"], torch.from_numpy(raw).cuda(), w


def bf(x):
    return x.bfloat16().float()


for L in (0, 10, 17):
    tg, gate_raw, gate = load(f"blk.{L}.ffn_gate_exps.weight")
    _, up_raw, up = load(f"blk.{L}.ffn_up_exps.weight")
    td, dn_raw, down = load(f"blk.{L}.ffn_down_exps.weight")
    E, I, H = gate.shape
    for Tn in (1, 5):
        x = (torch.randn(Tn, H) * 0.5).bfloat16()
        ids = torch.stack([torch.randperm(E)[:TOPK] for _ in range(Tn)]).int()
        tw = torch.rand(Tn, TOPK)
        ref = torch.zeros(Tn, H)
        for t in range(Tn):
            for s in range(TOPK):
                e = int(ids[t, s])
                g = bf(gate[e] @ x[t].float())
                u = bf(up[e] @ x[t].float())
                a = bf(torch.nn.functional.silu(g.clamp(max=LIMIT)) * u.clamp(-LIMIT, LIMIT) * tw[t, s])
                ref[t] += down[e] @ a
        P = Tn * TOPK
        ws = torch.empty(Tn * H * 2 + P * I * 4, dtype=torch.uint8, device="cuda")
        out = torch.empty(Tn, H, dtype=torch.bfloat16, device="cuda")
        xc, idc, twc = x.cuda(), ids.cuda(), tw.cuda()
        args = (TYPE_ID[tg], TYPE_ID[td], xc.data_ptr(), xc.stride(0), Tn, H, idc.data_ptr(), twc.data_ptr(), TOPK,
                gate_raw.data_ptr(), up_raw.data_ptr(), H // 256 * BLOCK[tg], dn_raw.data_ptr(), I // 256 * BLOCK[td],
                I, LIMIT, out.data_ptr(), out.stride(0), ws.data_ptr(), stream)
        _C.iq_moe_q8(*args)
        torch.cuda.synchronize()
        rel = ((out.cpu().float() - ref).norm() / ref.norm()).item()
        n = 50
        t0 = time.perf_counter()
        for _ in range(n):
            _C.iq_moe_q8(*args)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        uniq = len(set(ids.flatten().tolist()))
        mx = uniq * 3 * I * H * (0.5 + 1 / 32) / 205e9  # same experts as MXFP4 at 205 GB/s (dedup)
        print(f"layer {L} gate/up {tg} down {td} T={Tn}: rel {rel:.2e}  {dt * 1e6:6.0f} us  ({mx / dt:.2f}x vs MXFP4 "
              f"dedup at roofline, {uniq} unique experts)", flush=True)
