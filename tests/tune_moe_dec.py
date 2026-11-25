# SPDX-License-Identifier: Apache-2.0
"""MoE decode (moe_w4) variant sweep on the Qwen3-235B TP=2 shard, as the model runs it (f16,
AWQ zero points = zmode 1): gate_up / down timed separately per lanes-per-row and down variant,
weights rotated past the MALL. Checks every down variant against the default output."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vllm_strix.ops  # noqa: E402,F401

dev = "cuda"
torch.manual_seed(0)
E, H, I, G, K = 128, 4096, 768, 128, 8


def make(N, Kd, E):
    w = torch.randint(0, 256, (E, N, Kd // 2), dtype=torch.uint8, device=dev)
    s = (torch.rand(E, N, Kd // G, device=dev) * 0.02 + 0.001).half()
    z = torch.randint(0, 256, (E, N // 2, Kd // G), dtype=torch.uint8, device=dev)
    return w, s, z


def t(fns, it=300):
    n = len(fns)
    for i in range(10):
        fns[i % n]()
    torch.cuda.synchronize()
    a = time.perf_counter()
    for i in range(it):
        fns[i % n]()
    torch.cuda.synchronize()
    return (time.perf_counter() - a) / it * 1e6


def main():
    w13, s13, z13 = make(2 * I, H, E)
    w2, s2, z2 = make(H, I, E)
    gu_bytes = K * (2 * I * H // 2 + 2 * I * (H // G) * 2.5)
    dn_bytes = K * (H * I // 2 + H * (I // G) * 2.5)
    for T in (1, 2, 4):
        x = torch.randn(T, H, device=dev).half()
        sets = [torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(T)]).int() for _ in range(64)]
        tw = torch.softmax(torch.randn(T, K, device=dev), -1)
        call = lambda ids: torch.ops.strix.moe_w4(x, tw, ids, w13, s13, z13, w2, s2, z2, None, 1, G, 0)  # noqa: E731
        ref = call(sets[0]).float()
        print(f"\nT={T}")
        os.environ["VLLM_STRIX_MOE_PHASE"] = "1"
        for gl in (32, 16, 8):
            os.environ["VLLM_STRIX_MOE_GU_LPR"] = str(gl)
            us = t([lambda ids=ids: call(ids) for ids in sets])
            print(f"  gate_up LPR{gl:3d}: {us:7.1f} us (incl. op overhead) {gu_bytes * T / us / 1e3 if T == 1 else 0:5.0f} GB/s")
        os.environ.pop("VLLM_STRIX_MOE_GU_LPR")
        os.environ["VLLM_STRIX_MOE_PHASE"] = "0"
        base = t([lambda ids=ids: call(ids) for ids in sets])
        os.environ["VLLM_STRIX_MOE_PHASE"] = "1"
        gu = t([lambda ids=ids: call(ids) for ids in sets])
        os.environ.pop("VLLM_STRIX_MOE_PHASE")
        print(f"  full default {base:.1f} us, gate_up-only {gu:.1f} -> down ~{base - gu:.1f} us")
        for dn in (4, 8, 16, 104, 108, 116, 132):
            os.environ["VLLM_STRIX_MOE_DN"] = str(dn)
            got = call(sets[0]).float()
            err = (got - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
            us = t([lambda ids=ids: call(ids) for ids in sets])
            d = us - gu
            print(f"  {'OK ' if err < 1e-2 else 'BAD'} down {dn:4d}: full {us:7.1f} us, down ~{d:6.1f} us "
                  f"{dn_bytes * T / d / 1e3 if T == 1 and d > 0 else 0:5.0f} GB/s  (rel err {err:.1e})")
        os.environ.pop("VLLM_STRIX_MOE_DN")


if __name__ == "__main__":
    main()
