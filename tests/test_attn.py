# SPDX-License-Identifier: Apache-2.0
"""WMMA prefill attention vs vLLM's Triton context_attention_fwd on the same paged cache."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vllm.v1.attention.ops.prefix_prefill import context_attention_fwd as ref_fwd  # noqa: E402

import vllm_strix.attn as sa  # noqa: E402

sa._orig = ref_fwd
dev = "cuda"
torch.manual_seed(0)


def build(seqs, hq, hkv, dtype, nblocks=4096):
    """seqs: list of (ctx_len, q_len). Returns all tensors for both kernels."""
    x = 16 // torch.tensor([], dtype=dtype).element_size()
    kc = torch.randn(nblocks, hkv, 128 // x, 16, x, device=dev).to(dtype) * 0
    vc = torch.zeros(nblocks, hkv, 128, 16, device=dev, dtype=dtype)
    perm = torch.randperm(nblocks, device=dev)
    maxb = max((c + q + 15) // 16 for c, q in seqs)
    bt = torch.zeros(len(seqs), maxb, dtype=torch.int32, device=dev)
    qs, ks, vs, starts, lens = [], [], [], [0], []
    used = 0
    for i, (c, ql) in enumerate(seqs):
        L = c + ql
        nb = (L + 15) // 16
        blocks = perm[used:used + nb]
        used += nb
        bt[i, :nb] = blocks.int()
        K = torch.randn(L, hkv, 128, device=dev).to(dtype)
        V = torch.randn(L, hkv, 128, device=dev).to(dtype)
        pos = torch.arange(L, device=dev)
        b = blocks[pos // 16]
        off = pos % 16
        for d in range(128 // x):
            kc[b, :, d, off, :] = K[:, :, d * x:(d + 1) * x]
        vc[b, :, :, off] = V
        qs.append(torch.randn(ql, hq, 128, device=dev).to(dtype))
        ks.append(K[c:])
        vs.append(V[c:])
        starts.append(starts[-1] + ql)
        lens.append(L)
    q = torch.cat(qs)
    return dict(q=q, k=torch.cat(ks), v=torch.cat(vs), kc=kc, vc=vc, bt=bt,
                qs=torch.tensor(starts, dtype=torch.int32, device=dev), sl=torch.tensor(lens, dtype=torch.int32, device=dev),
                maxq=max(ql for _, ql in seqs), maxs=max(lens))


def run(fn, t):
    o = torch.zeros_like(t["q"])
    one = torch.ones(1, device=dev)
    fn(t["q"], t["k"], t["v"], o, "auto", t["kc"], t["vc"], t["bt"], t["qs"], t["sl"], t["maxs"], t["maxq"], one, one,
       skip_decode=True)
    return o


def main():
    ok = True
    for dtype in (torch.float16, torch.bfloat16):
        for hq, hkv in ((32, 2), (32, 4), (8, 8)):
            t = build([(0, 300), (1000, 517), (37, 1)], hq, hkv, dtype)
            want = run(ref_fwd, t)
            got = run(sa.context_attention_fwd, t)
            n = 300 + 517  # the decode row (last) is skipped by both
            err = (got[:n].float() - want[:n].float()).abs().max().item()
            good = err < (2e-2 if dtype == torch.bfloat16 else 5e-3)
            ok &= good
            print(f"{'OK ' if good else 'BAD'} attn {dtype} hq{hq} hkv{hkv}: max abs err {err:.2e}")
    print("ALL OK" if ok else "FAILURES")
    for dtype in (torch.float16, torch.bfloat16):
        t = build([(5000, 2048)], 32, 2, dtype)
        for name, fn in (("vllm triton", ref_fwd), ("strix wmma", sa.context_attention_fwd)):
            run(fn, t)
            torch.cuda.synchronize()
            a = time.perf_counter()
            for _ in range(5):
                run(fn, t)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - a) / 5 * 1e3
            flops = 4 * 128 * 32 * sum(5000 + i + 1 for i in range(2048))
            print(f"  ctx 5000 + 2048 new, {dtype}, {name}: {ms:.2f} ms = {flops / ms / 1e9:.1f} TFLOP/s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
