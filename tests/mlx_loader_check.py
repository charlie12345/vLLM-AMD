# SPDX-License-Identifier: Apache-2.0
# CPU check of the MLX -> NK3 loader slicing (layer 0, experts 0 and 77, both TP ranks) vs the AWQ int4 experts.
import json, os, sys
import torch
from safetensors import safe_open
sys.path.insert(0, os.path.expanduser("~/vllm-strix"))
from vllm_strix.mlx3 import mlx_to_nk3

M = "/home/caf/models/Qwen3-235B-A22B-Instruct-2507-3bit-DWQ"
A = "/home/caf/models/Qwen3-235B-A22B-Instruct-2507-AWQ"
midx = json.load(open(M + "/model.safetensors.index.json"))["weight_map"]
aidx = json.load(open(A + "/model.safetensors.index.json"))["weight_map"]
def mget(n, sl=None):
    with safe_open(M + "/" + midx[n], "pt") as f:
        return f.get_tensor(n) if sl is None else f.get_slice(n)[sl]
def aget(n):
    with safe_open(A + "/" + aidx[n], "pt") as f: return f.get_tensor(n)
order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])
def awq_deq(pfx):
    qw, qz, sc = (aget(pfx + k) for k in (".qweight", ".qzeros", ".scales"))
    un = lambda t: torch.stack([(t >> (4 * i)) & 0xF for i in range(8)], -1)[..., order].reshape(t.shape[0], -1)
    g = qw.shape[0] // sc.shape[0]
    return ((un(qw).float() - un(qz).float().repeat_interleave(g, 0)) * sc.float().repeat_interleave(g, 0)).T  # [N, K]
def nk3_deq(lo, hi, s, b, K, G=64):
    l = lo.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    h = hi.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    N = l.shape[0]
    q = torch.empty(N, K, dtype=torch.int64)
    for c in range(K // 16):
        lw, hw = l[:, c], h[:, c // 2] >> (8 * (c % 2))
        for p in range(8):
            q[:, 16 * c + 2 * p] = ((lw >> (2 * p)) & 3) | (((hw >> p) & 1) << 2)
            q[:, 16 * c + 2 * p + 1] = ((lw >> (16 + 2 * p)) & 3) | (((hw >> (16 + p)) & 1) << 2)
    return (q.float().reshape(N, -1, G) * s.float()[..., None] + b.float()[..., None]).reshape(N, K)
pre = "model.layers.0.mlp.switch_mlp."
tp = 2
for e in (0, 77):
    for r in (0, 1):
        for proj in ("gate_proj", "up_proj"):
            with safe_open(M + "/" + midx[pre + proj + ".weight"], "pt") as f:
                shp = f.get_slice(pre + proj + ".weight").get_shape()
            n = shp[1] // tp
            rows = slice(r * n, (r + 1) * n)
            w, sc, bi = (mget(pre + proj + k, (slice(e, e + 1), rows)) for k in (".weight", ".scales", ".biases"))
            K = shp[2] * 32 // 3
            lo, hi, s, b = mlx_to_nk3(w, sc, bi, K, torch.float16)
            got = nk3_deq(lo[0], hi[0], s[0], b[0], K)
            ref = awq_deq(f"model.layers.0.mlp.experts.{e}.{proj}")[r * n:(r + 1) * n]
            print(f"e{e} rank{r} {proj}: corr {torch.corrcoef(torch.stack([got.ravel(), ref.ravel()]))[0, 1]:.4f}", flush=True)
        w, sc, bi = (mget(pre + "down_proj" + k) for k in (".weight", ".scales", ".biases"))
        i_full = w.shape[2] * 32 // 3; i_tp = i_full // tp; G = i_full // sc.shape[2]
        wc = slice(r * i_tp * 3 // 32, (r + 1) * i_tp * 3 // 32); gc = slice(r * i_tp // G, (r + 1) * i_tp // G)
        lo, hi, s, b = mlx_to_nk3(w[e:e + 1, :, wc].contiguous(), sc[e:e + 1, :, gc].contiguous(), bi[e:e + 1, :, gc].contiguous(), i_tp, torch.float16)
        got = nk3_deq(lo[0], hi[0], s[0], b[0], i_tp)
        ref = awq_deq(f"model.layers.0.mlp.experts.{e}.down_proj")[:, r * i_tp:(r + 1) * i_tp]
        print(f"e{e} rank{r} down_proj: corr {torch.corrcoef(torch.stack([got.ravel(), ref.ravel()]))[0, 1]:.4f}", flush=True)
