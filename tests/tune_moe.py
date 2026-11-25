# SPDX-License-Identifier: Apache-2.0
"""Tune vLLM's Triton W4A16 fused-MoE kernel (prefill batch sizes) for gfx1151.

The stock gfx1151 config only covers batches up to 32 tokens, so a 2048-token prefill chunk runs
with 32x16x64 tiles. This sweeps tile configs for the gate_up and down GEMMs together (they share
one config per batch size in vLLM) and writes the best into vllm_strix/configs/, which the
plugin hands to vLLM through VLLM_TUNED_CONFIG_FOLDER.

Usage: tune_moe.py E H I top_k [group_size]   (I = intermediate size per TP rank)
"""

import itertools
import json
import os
import sys
import time

import torch
import triton.language as tl

from vllm.model_executor.layers.fused_moe.fused_moe import get_config_file_name, invoke_fused_moe_wna16_triton_kernel
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

dev = "cuda"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vllm_strix", "configs")


def main():
    E, H, I, k = (int(a) for a in sys.argv[1:5])
    G = int(sys.argv[5]) if len(sys.argv) > 5 else 128
    dtype = torch.float16
    w1 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    s1 = (torch.rand(E, 2 * I, H // G, device=dev) * 0.01).to(dtype)
    z1 = torch.randint(0, 256, (E, I, H // G), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    s2 = (torch.rand(E, H, I // G, device=dev) * 0.01).to(dtype)
    z2 = torch.randint(0, 256, (E, H // 2, I // G), dtype=torch.uint8, device=dev)

    space = []
    for bm, bn, bk, gm, nw, ns in itertools.product((16, 32, 64, 128), (32, 64, 128), (32, 64, 128), (1, 8), (4, 8), (1, 2)):
        if bk > G or bm * bn > 128 * 128:
            continue
        space.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": gm, "SPLIT_K": 1,
                      "num_warps": nw, "num_stages": ns, "waves_per_eu": 0})
    print(f"{len(space)} configs", flush=True)

    def run(cfg, x, ids, tw, inter, c1, c3):
        sorted_ids, expert_ids, ntp = moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], E, None)
        invoke_fused_moe_wna16_triton_kernel(x, w1, c1, s1, z1, None, sorted_ids, expert_ids, ntp, False, k, cfg,
                                             compute_type=tl.float16, use_int8_w8a16=False, use_int4_w4a16=True,
                                             block_shape=[0, G])
        invoke_fused_moe_wna16_triton_kernel(inter, w2, c3, s2, z2, tw, sorted_ids, expert_ids, ntp, True, 1, cfg,
                                             compute_type=tl.float16, use_int8_w8a16=False, use_int4_w4a16=True,
                                             block_shape=[0, G])

    fname = get_config_file_name(E, I, "int4_w4a16")
    path = os.path.join(OUT, fname)
    stock_path = os.path.join(os.path.dirname(__import__("vllm.model_executor.layers.fused_moe.fused_moe",
                              fromlist=["x"]).__file__), "configs", fname)
    stock = json.load(open(stock_path)) if os.path.exists(stock_path) else {}
    best_all = json.load(open(path)) if os.path.exists(path) else {kk: v for kk, v in stock.items() if kk.isdigit()}
    stock_sizes = sorted(int(kk) for kk in stock if kk.isdigit())
    for M in (64, 128, 256, 512, 1024, 2048, 4096):
        x = torch.randn(M, H, device=dev).to(dtype)
        ids = torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(M)]).int()
        tw = torch.softmax(torch.randn(M, k, device=dev), -1)
        inter = torch.randn(M * k, I, device=dev).to(dtype)
        c1 = torch.empty(M, k, 2 * I, device=dev, dtype=dtype)
        c3 = torch.empty(M, k, H, device=dev, dtype=dtype)
        best = None
        for cfg in space:
            try:
                run(cfg, x, ids, tw, inter, c1, c3)
                torch.cuda.synchronize()
                it = 3 if M >= 1024 else 10
                a = time.perf_counter()
                for _ in range(it):
                    run(cfg, x, ids, tw, inter, c1, c3)
                torch.cuda.synchronize()
                us = (time.perf_counter() - a) / it * 1e6
            except Exception:  # noqa: BLE001 - invalid tile for this shape
                continue
            if best is None or us < best[0]:
                best = (us, cfg)
        flops = 2 * M * k * (2 * I * H + H * I)
        base = ""
        if stock_sizes:  # what vLLM picks today: the stock entry closest to M
            sc = stock[str(min(stock_sizes, key=lambda b: abs(b - M)))]
            run(sc, x, ids, tw, inter, c1, c3)
            torch.cuda.synchronize()
            a = time.perf_counter()
            run(sc, x, ids, tw, inter, c1, c3)
            torch.cuda.synchronize()
            base = f" (stock config {(time.perf_counter() - a) * 1e6:.0f} us)"
        print(f"M={M:5d}{base}: {best[0]:10.1f} us  {flops / best[0] / 1e6:6.1f} TFLOP/s  {best[1]}", flush=True)
        best_all[str(M)] = best[1]
    os.makedirs(OUT, exist_ok=True)
    best_all["triton_version"] = __import__("triton").__version__
    json.dump(best_all, open(path, "w"), indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
