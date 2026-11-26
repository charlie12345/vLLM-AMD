# SPDX-License-Identifier: Apache-2.0
"""MXFP4 MoE at DSpark verify batch sizes (T = 1..5, top-6) with realistic expert overlap between consecutive
tokens: time per call and bandwidth over the UNIQUE experts' bytes (the dedup kernels read each once).
Also checks that the dedup path equals T separate single-token calls. GPU: window."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_mxfp4 as M  # noqa: E402


def run(x, ids, tw, w13, s13, w2, s2, I, H, limit, out_fmt=2, dedup=True):
    """Like the server: the dedup workspace is passed for 2 <= T <= 8 (vllm_strix.ops._moe_mxfp4)."""
    T, K = ids.shape
    inter = torch.empty(T * K, I, dtype=torch.float16, device="cuda")
    out = torch.empty(T, H, dtype={0: torch.float16, 1: torch.bfloat16, 2: torch.float32}[out_fmt], device="cuda")
    dp = torch.empty(T * K, H, dtype=torch.float32, device="cuda") if (dedup and 2 <= T <= 8) else None
    M._C.moe_mxfp4(x.data_ptr(), x.stride(0), True, ids.data_ptr(), tw.data_ptr(), 0, T, K, w13.data_ptr(),
                   s13.data_ptr(), w2.data_ptr(), s2.data_ptr(), inter.data_ptr(), out.data_ptr(), out.stride(0), out_fmt,
                   I, H, limit, True, M.stream(), dp.data_ptr() if dp is not None else 0)
    return out


def main():
    gen = torch.Generator().manual_seed(3)
    H, E, K = 5120, 384, 6
    for I in (1056, 1248):
        w13, s13, w2, s2 = (t.to("cuda") for t in M.make(E, I, H, gen))
        per_expert = 2 * I * H // 2 + 2 * I * H // 32 + H * I // 2 + H * I // 32
        for T in (1, 2, 3, 4, 5):
            sets = []
            for _ in range(32):
                rows, prev = [], None
                for t in range(T):
                    if prev is None:
                        r = torch.randperm(E, generator=gen)[:K].tolist()
                    else:  # keep ~2 of the previous token's experts, like neighbouring tokens do
                        keep = prev[:2]
                        rest = [e for e in torch.randperm(E, generator=gen).tolist() if e not in keep][:K - 2]
                        r = keep + rest
                    rows.append(r)
                    prev = r
                sets.append(torch.tensor(rows, dtype=torch.int32, device="cuda"))
            uniq = sum(len(set(s.flatten().tolist())) for s in sets) / len(sets)
            x = (torch.randn(T, H, device="cuda") * 0.5).bfloat16()
            tw = torch.rand(T, K, device="cuda")
            out = run(x, sets[0], tw, w13, s13, w2, s2, I, H, 10.0, 2)
            if T > 1:
                sep = torch.cat([run(x[t:t + 1], sets[0][t:t + 1], tw[t:t + 1], w13, s13, w2, s2, I, H, 10.0, 2)
                                 for t in range(T)])
                diff = (out - sep).abs().max().item()
            else:
                diff = 0.0
            for dd in ((True, False) if T > 1 else (True,)):
                for _ in range(5):
                    run(x, sets[0], tw, w13, s13, w2, s2, I, H, 10.0, 1, dd)
                torch.cuda.synchronize()
                n = 200
                t0 = time.perf_counter()
                for i in range(n):
                    run(x, sets[i % 32], tw, w13, s13, w2, s2, I, H, 10.0, 1, dd)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / n
                print(f"I={I} T={T} dedup={int(dd)}: {dt * 1e6:6.0f} us/call, unique experts {uniq:4.1f}, "
                      f"{uniq * per_expert / dt / 1e9:5.0f} GB/s unique-bytes, max|dedup - separate| {diff:.2e}", flush=True)
        del w13, s13, w2, s2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
