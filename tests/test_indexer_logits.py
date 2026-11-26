# SPDX-License-Identifier: Apache-2.0
"""strix::indexer_logits vs vLLM's fp8_paged_mqa_logits_torch (shuffled 16x16 cache), next_n 1 and 3."""
import time

import torch
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import fp8_paged_mqa_logits_torch

import vllm_strix.ops  # noqa: F401

torch.manual_seed(0)
H, D, bs, nb = 32, 128, 64, 96
vals = (torch.randn(nb, bs * D, device="cuda") * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
scales = (torch.rand(nb, bs, device="cuda") + 0.5).float().view(torch.uint8).view(nb, bs * 4)
cache_packed = torch.cat([vals, scales], 1)
# vLLM pads each block to its page alignment: test with a padded block stride like the real cache
pad = 192
cache_pad = torch.zeros(nb, bs * (D + 4) + pad, dtype=torch.uint8, device="cuda")
cache_pad[:, : bs * (D + 4)] = cache_packed
cache = cache_pad[:, : bs * (D + 4)].view(nb, bs, 1, D + 4)
assert cache.stride(0) == bs * (D + 4) + pad
for B, next_n, maxlen in ((1, 1, 2048), (2, 3, 4096)):
    q = (torch.randn(B, next_n, H, D, device="cuda")).to(torch.float8_e4m3fn)
    w = torch.rand(B * next_n, H, device="cuda")
    ctx = torch.tensor([1500, 3000][:B], dtype=torch.int32, device="cuda")
    bt = torch.stack([torch.randperm(nb, device="cuda")[:maxlen // bs] for _ in range(B)]).int()
    ref = fp8_paged_mqa_logits_torch(q, cache, w, ctx, bt, maxlen, shuffled=True)
    out = torch.ops.strix.indexer_logits(q, cache, w, ctx, bt, maxlen, True)
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(out)), "mask mismatch"
    rel = ((out[fin] - ref[fin]).norm() / ref[fin].norm()).item()
    top_ref = ref.topk(512, -1).indices.sort(-1).values
    top_out = out.topk(512, -1).indices.sort(-1).values
    overlap = (top_ref == top_out).float().mean().item()
    print(f"B={B} next_n={next_n}: rel err {rel:.2e}, top-512 identical fraction {overlap:.4f}")
    assert rel < 1e-4
q = torch.randn(1, 1, H, D, device="cuda").to(torch.float8_e4m3fn); w = torch.rand(1, H, device="cuda")
ctx = torch.tensor([8192 // 2], dtype=torch.int32, device="cuda")
nb2 = 128; cache2 = torch.zeros(nb2, bs, 1, D + 4, dtype=torch.uint8, device="cuda"); bt = torch.arange(nb2, device="cuda").int().view(1, -1)
for _ in range(5):
    torch.ops.strix.indexer_logits(q, cache2, w, ctx, bt, 8192, True)
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(100):
    torch.ops.strix.indexer_logits(q, cache2, w, ctx, bt, 8192, True)
torch.cuda.synchronize(); print(f"decode logits, 4096 compressed keys (8K ctx): {(time.perf_counter() - t0) * 1e4:.1f} us")
