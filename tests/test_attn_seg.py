# SPDX-License-Identifier: Apache-2.0
"""WMMA prefill attention (token-major layout) vs vLLM's segmented_attention on the same cache."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vllm.v1.attention.ops.segmented_attention import (  # noqa: E402
    get_segmented_attention_workspace, segmented_attention as ref_seg, segmented_attention_workspace_size)

import vllm_strix.attn as sa  # noqa: E402

sa._orig_seg = ref_seg
dev = "cuda"
torch.manual_seed(0)


def build(ctx, ql, hq, hkv, dtype, nblocks=4096):
    L = ctx + ql
    kc = torch.zeros(nblocks, 16, hkv, 128, device=dev, dtype=dtype)
    vc = torch.zeros_like(kc)
    nb = (L + 15) // 16
    blocks = torch.randperm(nblocks, device=dev)[:nb]
    bt = torch.zeros(1, nb + 3, dtype=torch.int32, device=dev)
    bt[0, :nb] = blocks.int()
    K = torch.randn(L, hkv, 128, device=dev).to(dtype)
    V = torch.randn(L, hkv, 128, device=dev).to(dtype)
    pos = torch.arange(L, device=dev)
    kc[blocks[pos // 16], pos % 16] = K
    vc[blocks[pos // 16], pos % 16] = V
    return dict(q=torch.randn(ql, hq, 128, device=dev).to(dtype), k=K[ctx:].contiguous(), v=V[ctx:].contiguous(),
                kc=kc, vc=vc, bt=bt, qs=torch.tensor([0, ql], dtype=torch.int32, device=dev),
                sl=torch.tensor([L], dtype=torch.int32, device=dev), maxq=ql, maxs=L)


def run(fn, t, ws):
    o = torch.zeros_like(t["q"])
    one = torch.ones(1, device=dev)
    fn(t["q"], t["k"], t["v"], o, "auto", t["kc"], t["vc"], t["bt"], t["qs"], t["sl"], t["maxs"], t["maxq"], one, one,
       1.0 / 128 ** 0.5, workspace=ws, use_tuned_config=False)
    return o


def main():
    hq, hkv = 32, 2
    ok = True
    wss = {}
    for dtype in (torch.float16, torch.bfloat16):
        sizes = segmented_attention_workspace_size(4, hq, hkv, 128, 16384, max_tokens=8192, fp8=False, autotune=False)
        ws = get_segmented_attention_workspace(torch.device(dev), sizes)
        wss[dtype] = ws
        for hq_, hkv_ in ((32, 2), (32, 4), (8, 8)):
            for ctx, ql in ((0, 300), (1000, 517), (16, 2048)):
                t = build(ctx, ql, hq_, hkv_, dtype)
                want = run(ref_seg, t, ws)
                got = run(sa.segmented_attention, t, ws)
                err = (got.float() - want.float()).abs().max().item()
                good = err < (2e-2 if dtype == torch.bfloat16 else 5e-3)
                ok &= good
                print(f"{'OK ' if good else 'BAD'} seg {dtype} hq{hq_} hkv{hkv_} ctx{ctx} q{ql}: max abs err {err:.2e}")
    print("ALL OK" if ok else "FAILURES")
    for dtype in (torch.float16, torch.bfloat16):
        for ctx, ql in ((0, 2048), (5000, 2048)):
            t = build(ctx, ql, hq, hkv, dtype)
            for name, fn in (("vllm segmented", ref_seg), ("strix wmma", sa.segmented_attention)):
                run(fn, t, wss[dtype])
                torch.cuda.synchronize()
                a = time.perf_counter()
                for _ in range(5):
                    run(fn, t, wss[dtype])
                torch.cuda.synchronize()
                ms = (time.perf_counter() - a) / 5 * 1e3
                flops = 4 * 128 * hq * sum(ctx + i + 1 for i in range(ql))
                print(f"  ctx {ctx} + {ql} new, {dtype}, {name}: {ms:.2f} ms = {flops / ms / 1e9:.1f} TFLOP/s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
