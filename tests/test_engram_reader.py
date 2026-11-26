# SPDX-License-Identifier: Apache-2.0
"""strix_engram::Reader (K7) parity against numpy/torch reference, HIP-graph replay, and timing."""
import json
import time

import numpy as np
import torch

from vllm_strix import _C
import vllm_strix.ops  # noqa: F401
from vllm_strix.ops import register_engram_reader

MAN_PATH = "/home/caf/models/ds41-mini/engram_manifest.json"
ROW = 264


def ref_lookup(heads_info, head_start, indices):
    T = indices.shape[0]
    P = len(heads_info)
    idx = indices[:, head_start:head_start + P].to("cpu", torch.int64).numpy()
    host = np.empty((T, P, ROW), dtype=np.uint8)
    for j, (first, rows, mm) in enumerate(heads_info):
        r = np.clip(idx[:, j] - first, 0, rows - 1)
        host[:, j] = mm[r]
    buf = torch.from_numpy(host).to(indices.device)
    w = buf[..., :256].contiguous().view(torch.float8_e4m3fn).float()
    s = buf[..., 256:].contiguous().view(torch.float8_e8m0fnu).float()
    return (w.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def main():
    man = json.load(open(MAN_PATH))
    layer_name, layer = next(iter(man["layers"].items()))
    head_entries = sorted(layer["heads"], key=lambda e: e["head"])
    head_start = head_entries[0]["head"]
    n_total_heads = len(layer["primes"])

    tbl = _C.EngramTable()
    c_heads = []
    ref_heads = []
    for e in head_entries:
        hd = _C.EngramHead()
        hd.path = e["path"]
        hd.offset = int(e["offset"])
        hd.rows = int(e["rows"])
        hd.first_row = int(e["first_row"])
        c_heads.append(hd)
        mm = np.memmap(e["path"], np.uint8, "r", offset=int(e["offset"]), shape=(int(e["rows"]), ROW))
        ref_heads.append((int(e["first_row"]), int(e["rows"]), mm))
    tbl.heads = c_heads
    P = len(c_heads)
    reader = _C.EngramReader([tbl], 4096, 4)
    rid = register_engram_reader(reader)

    torch.manual_seed(0)
    # 1. Parity across decode (T=1), spec-verify (T=6), and prefill (T=128), including out-of-range clamp
    for T in (1, 6, 128):
        ids = torch.zeros((T, n_total_heads), dtype=torch.int64, device="cuda")
        for j, (first, rows, _) in enumerate(ref_heads):
            col = torch.randint(first - 5, first + rows + 5, (T,), dtype=torch.int64, device="cuda")
            ids[:, head_start + j] = col
        out = torch.empty((T, P, 256), dtype=torch.bfloat16, device="cuda")
        torch.ops.strix.engram_lookup(rid, 0, ids, head_start, out)
        ref = ref_lookup(ref_heads, head_start, ids)
        torch.cuda.synchronize()
        diff = (out.float() - ref.float()).abs().max().item()
        exact = torch.equal(out, ref)
        print(f"T={T:3d}: exact={exact} max_abs_diff={diff:.3e} ({reader.status()})")
        assert diff <= 1e-2, f"T={T} mismatch: {diff}"

    # 2. HIP graph capture and multi-replay with changing indices
    g_ids = torch.zeros((1, n_total_heads), dtype=torch.int64, device="cuda")
    g_out = torch.empty((1, P, 256), dtype=torch.bfloat16, device="cuda")
    # Warmup before capture
    torch.ops.strix.engram_lookup(rid, 0, g_ids, head_start, g_out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.engram_lookup(rid, 0, g_ids, head_start, g_out)
    torch.cuda.synchronize()

    for step in range(5):
        for j, (first, rows, _) in enumerate(ref_heads):
            g_ids[0, head_start + j] = first + ((step * 997 + j * 13) % rows)
        g.replay()
        torch.cuda.synchronize()
        ref = ref_lookup(ref_heads, head_start, g_ids)
        diff = (g_out.float() - ref.float()).abs().max().item()
        assert diff <= 1e-2, f"graph step {step} mismatch: {diff}"
    print(f"HIP graph 5x replay PASS ({reader.status()})")

    # 3. Warm page-cache decode latency inside HIP graph
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    print(f"K7 graph replay (T=1, P={P}): {(time.perf_counter() - t0) * 1e6 / 200:.1f} us/lookup")


if __name__ == "__main__":
    main()
