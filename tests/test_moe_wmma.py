# SPDX-License-Identifier: Apache-2.0
"""Grouped MoE WMMA prefill kernel vs a float32 reference (int4 NK4, FP8 block, INT8), and a
benchmark against vLLM's Triton fused-MoE at prefill batch sizes. Run: test_moe_wmma.py [--bench]"""

import os
import sys
import time

import torch
import torch.nn.functional as F

os.environ.setdefault("VLLM_USE_TRITON_AWQ", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401

dev = "cuda"
torch.manual_seed(0)
FP8 = torch.float8_e4m3fn


def deq_int4(w, s, z, zmode, G):  # w [E,N,K/2] -> [E,N,K] f32
    q = torch.stack([(w & 0xF), (w >> 4)], dim=-1).reshape(*w.shape[:-1], -1).float()
    if zmode == 0:
        zz = torch.full_like(s, 8, dtype=torch.float32)
    else:
        zz = torch.stack([(z & 0xF), (z >> 4)], dim=-2).reshape(z.shape[0], -1, z.shape[-1]).float()
    return (q - zz.repeat_interleave(G, -1)) * s.float().repeat_interleave(G, -1)


def deq_fp8(w, s, bn, bk):
    E, N, K = w.shape
    return w.float() * s.repeat_interleave(bn, 1)[:, :N].repeat_interleave(bk, 2)[:, :, :K]


def deq_i8(w, s):
    return w.view(torch.int8).float() * s[:, :, None]


def ref_moe(x, tw, ids, W13, W2):
    T, H = x.shape
    I = W2.shape[2]
    out = torch.zeros(T, H, device=dev)
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        gu = (x[tok].float() @ W13[e].t()).to(x.dtype).float()
        a = (F.silu(gu[:, :I]) * gu[:, I:]).to(x.dtype).float()
        out.index_add_(0, tok, (a @ W2[e].t()).to(x.dtype).float() * tw[tok, slot][:, None])
    return out


def make(fmt, E, H, I, dtype, zmode=1, G=128):
    if fmt == 0:
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
        s13 = (torch.rand(E, 2 * I, H // G, device=dev) * 0.01 + 1e-3).to(dtype)
        s2 = (torch.rand(E, H, I // G, device=dev) * 0.01 + 1e-3).to(dtype)
        z13 = torch.randint(0, 256, (E, I, H // G), dtype=torch.uint8, device=dev) if zmode else None
        z2 = torch.randint(0, 256, (E, H // 2, I // G), dtype=torch.uint8, device=dev) if zmode else None
        return (w13, s13, z13, w2, s2, z2), deq_int4(w13, s13, z13, zmode, G), deq_int4(w2, s2, z2, zmode, G)
    if fmt == 1:
        w13 = (torch.randn(E, 2 * I, H, device=dev) * 2).to(FP8)
        w2 = (torch.randn(E, H, I, device=dev) * 2).to(FP8)
        s13 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01 + 1e-3
        s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01 + 1e-3
        return (w13, s13, None, w2, s2, None), deq_fp8(w13, s13, 128, 128), deq_fp8(w2, s2, 128, 128)
    w13 = torch.randint(-127, 128, (E, 2 * I, H), dtype=torch.int8, device=dev)
    w2 = torch.randint(-127, 128, (E, H, I), dtype=torch.int8, device=dev)
    s13 = torch.rand(E, 2 * I, device=dev) * 1e-3 + 1e-4
    s2 = torch.rand(E, H, device=dev) * 1e-3 + 1e-4
    return (w13, s13, None, w2, s2, None), deq_i8(w13, s13), deq_i8(w2, s2)


def run(fmt, p, x, tw, ids, zmode=1, G=128, cfg=-1):
    w13, s13, z13, w2, s2, z2 = p
    return torch.ops.strix.moe_wmma(x, tw, ids, w13.view(torch.uint8), s13, z13, w2.view(torch.uint8), s2, z2, None,
                                    w13.shape[0], fmt, zmode, G, 128, 128, cfg)


def check(name, got, want, tol):
    err = (got.float() - want).abs().max().item()
    scale = want.abs().max().item() + 1e-6
    ok = err / scale < tol
    print(f"{'OK ' if ok else 'BAD'} {name}: max rel err {err / scale:.2e}")
    return ok


def test():
    ok = True
    E, H, I, k = 16, 512, 256, 4
    for fmt, zmodes in ((0, (0, 1)), (1, (0,)), (2, (0,))):
        for zmode in zmodes:
            for dtype in (torch.float16, torch.bfloat16):
                p, W13, W2 = make(fmt, E, H, I, dtype, zmode)
                for T in (17, 300, 600):
                    x = (torch.randn(T, H, device=dev) * 0.5).to(dtype)
                    ids = torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(T)]).int()
                    tw = torch.softmax(torch.randn(T, k, device=dev), -1)
                    want = ref_moe(x, tw, ids, W13, W2)
                    for cfg in ((-1,) if T == 600 else range(6)):  # 600 tokens: the split (full + tail) path
                        got = run(fmt, p, x, tw, ids, zmode, cfg=cfg)
                        ok &= check(f"moe_wmma cfg{cfg} fmt{fmt} z{zmode} {dtype} T{T}", got, want, 2e-2)
    return ok


def bench():
    from vllm.model_executor.layers.fused_moe.fused_moe import invoke_fused_moe_wna16_triton_kernel, try_get_optimal_moe_config
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    import triton.language as tl

    E, H, I, k, G = 128, 4096, 768, 8, 128
    print("\nE128 H4096 I768 top8 (Qwen3-235B TP=2 shard)")
    for fmt in (0, 1):
        dtype = torch.float16 if fmt == 0 else torch.bfloat16
        p, _, _ = make(fmt, E, H, I, dtype, 1)
        for T in (128, 512, 2048):
            x = torch.randn(T, H, device=dev).to(dtype)
            ids = torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(T)]).int()
            tw = torch.softmax(torch.randn(T, k, device=dev), -1)
            flops = 2 * T * k * 3 * H * I
            it = 5
            line = f"  fmt{fmt} T{T:5d}:"
            for cfg in (-1, 0, 1, 3, 5):
                for _ in range(2):
                    run(fmt, p, x, tw, ids, cfg=cfg)
                torch.cuda.synchronize()
                a = time.perf_counter()
                for _ in range(it):
                    run(fmt, p, x, tw, ids, cfg=cfg)
                torch.cuda.synchronize()
                us = (time.perf_counter() - a) / it * 1e6
                line += f" {'auto' if cfg < 0 else 'c%d' % cfg} {us / 1e3:6.2f}ms/{flops / us / 1e6:4.1f}TF"
            if fmt == 0:  # stock: vLLM Triton WNA16 with its gfx1151 config
                w13, s13, z13, w2, s2, z2 = p
                cfg = try_get_optimal_moe_config(w13.shape, w2.shape, k, "int4_w4a16", T, block_shape=[0, G])
                c1 = torch.empty(T, k, 2 * I, device=dev, dtype=dtype)
                c3 = torch.empty(T, k, H, device=dev, dtype=dtype)
                inter = torch.randn(T * k, I, device=dev).to(dtype)

                def stock():
                    sid, eid, ntp = moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], E, None)
                    invoke_fused_moe_wna16_triton_kernel(x, w13, c1, s13, z13, None, sid, eid, ntp, False, k, cfg,
                                                         compute_type=tl.float16, use_int8_w8a16=False,
                                                         use_int4_w4a16=True, block_shape=[0, G])
                    invoke_fused_moe_wna16_triton_kernel(inter, w2, c3, s2, z2, tw, sid, eid, ntp, True, 1, cfg,
                                                         compute_type=tl.float16, use_int8_w8a16=False,
                                                         use_int4_w4a16=True, block_shape=[0, G])
                stock()
                torch.cuda.synchronize()
                a = time.perf_counter()
                for _ in range(it):
                    stock()
                torch.cuda.synchronize()
                us_s = (time.perf_counter() - a) / it * 1e6
                line += f" | stock triton {us_s / 1e3:8.2f} ms"
            print(line, flush=True)


if __name__ == "__main__":
    ok = test()
    print("ALL OK" if ok else "FAILURES")
    if "--bench" in sys.argv:
        bench()
    sys.exit(0 if ok else 1)
