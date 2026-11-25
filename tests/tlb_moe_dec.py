# SPDX-License-Identifier: Apache-2.0
"""Does the MoE decode kernel slow down when expert weights span many layers (GPU TLB reach)?
Rotates moe_w4 over L layers' worth of experts (600 MB each) for L = 1, 4, 16, 40."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401

dev = "cuda"
E, H, I, G, K = 128, 4096, 768, 128, 8


def layer():
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    s13 = (torch.rand(E, 2 * I, H // G, device=dev) * 0.02 + 0.001).half()
    z13 = torch.randint(0, 256, (E, I, H // G), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    s2 = (torch.rand(E, H, I // G, device=dev) * 0.02 + 0.001).half()
    z2 = torch.randint(0, 256, (E, H // 2, I // G), dtype=torch.uint8, device=dev)
    return w13, s13, z13, w2, s2, z2


def main():
    x = torch.randn(1, H, device=dev).half()
    tw = torch.softmax(torch.randn(1, K, device=dev), -1)
    layers = []
    for L in (1, 4, 16, 40):
        while len(layers) < L:
            layers.append(layer())
        sets = [torch.randperm(E, device=dev)[:K].view(1, K).int() for _ in range(64)]
        fns = []
        for i in range(max(64, L)):
            w = layers[i % L]
            ids = sets[i % 64]
            fns.append(lambda w=w, ids=ids: torch.ops.strix.moe_w4(x, tw, ids, w[0], w[1], w[2], w[3], w[4], w[5], None, 1, G, 0))
        for f in fns[:10]:
            f()
        torch.cuda.synchronize()
        it = 400
        a = time.perf_counter()
        for i in range(it):
            fns[i % len(fns)]()
        torch.cuda.synchronize()
        us = (time.perf_counter() - a) / it * 1e6
        print(f"L={L:3d} ({L * 0.6:.1f} GB of experts): {us:.1f} us per MoE call", flush=True)


if __name__ == "__main__":
    main()
