# SPDX-License-Identifier: Apache-2.0
"""Compare a vLLM sublayer dump (vllm_strix.ds41.dump) with tests/ds41_ref.py dumps (exact and official)."""
import sys

import torch


def stats(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    cos = torch.nn.functional.cosine_similarity(a, b, 0).item()
    return cos, ((a - b).norm() / b.norm()).item()


def main(vdump, ref_exact, ref_official):
    v = torch.load(vdump)
    r0, r1 = torch.load(ref_exact), torch.load(ref_official)
    keys = sorted(v, key=lambda k: (int(k[1:k.index(".")]), {"engram": 0, "attn": 1, "ffn": 2}[k.split(".")[1]]))
    print(f"{'sublayer':12} {'cos exact':>12} {'rel exact':>10} {'cos offic':>12} {'rel offic':>10} {'exact-offic rel':>16}")
    for k in keys:
        if k not in r0:
            continue
        a = v[k].reshape(r0[k].shape)
        c0, e0 = stats(a, r0[k])
        c1, e1 = stats(a, r1[k])
        _, d = stats(r1[k], r0[k])
        print(f"{k:12} {c0:12.8f} {e0:10.2e} {c1:12.8f} {e1:10.2e} {d:16.2e}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
