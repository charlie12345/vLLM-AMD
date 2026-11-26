# SPDX-License-Identifier: Apache-2.0
"""CPU reference for a few-layer slice ("mini") of DeepSeek-V4.1-Flash-1017.

Runs DeepSeek's own reference implementation (inference/model.py + engram.py from the model repo, MIT,
imported unmodified from --ref-dir) with the TileLang kernels replaced by tests/ds41_ref_kernels.py.
Weights come from the two per-rank checkpoints written by tools/ds41_fetch_rank.py (routed experts are
stitched back together from both ranks; the rank-1 directory may be an sshfs mount); the Engram table
is read row by row from the row264 manifest of tools/ds41_engram_extract.py (memory-mapped, no copy).

Dumps per-layer tensors (engram output, attention/ffn block outputs, final logits) for the sublayer
gates of the vLLM path:

  DS41_REF_ACTQ=0 python ds41_ref.py --r0 DIR --r1 DIR --engram MANIFEST --layers 4 --out ref.pt
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERT = re.compile(r"\.ffn\.experts\.\d+\.(w[123])\.(weight|scale)$")


class _Shards:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.open = {}

    def get(self, name):
        f = self.map[name]
        if f not in self.open:
            self.open[f] = safe_open(os.path.join(self.d, f), framework="pt", device="cpu")
        return self.open[f].get_tensor(name)


def _engram_tables(manifest):
    """{num_rows: np.memmap [rows, 264] uint8} over the full table of each Engram layer."""
    man = json.load(open(manifest))
    out = {}
    for layer, ent in man["layers"].items():
        heads = sorted(ent["heads"], key=lambda e: e["head"])
        assert [e["head"] for e in heads] == list(range(24)), "the reference needs all 24 heads"
        rows = sum(ent["primes"])
        p0 = heads[0]
        for e in heads:  # one contiguous block in the source file
            assert e["path"] == p0["path"] and e["offset"] == p0["offset"] + e["first_row"] * man["row_bytes"]
        out[rows] = np.memmap(p0["path"], np.uint8, "r", offset=p0["offset"], shape=(rows, man["row_bytes"]))
    return out


def build(ref_dir, n_layers, tables):
    sys.path.insert(0, ref_dir)
    sys.modules["kernel"] = __import__("ds41_ref_kernels")
    import model as M  # noqa: E402  (DeepSeek reference, imported unmodified)

    class EngramRows(torch.nn.Module):
        """Drop-in for M.ParallelEngramEmbedding (world size 1) that reads rows from the memmap."""

        def __init__(self, num_embeddings, dim):
            super().__init__()
            self.table, self.dim = tables[num_embeddings], dim

        def forward(self, indices):
            r = torch.from_numpy(np.ascontiguousarray(self.table[indices.reshape(-1).numpy()]))
            w = r[:, :256].contiguous().view(torch.float8_e4m3fn).float()
            s = r[:, 256:].contiguous().view(torch.float8_e8m0fnu).float()
            v = (w.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
            return v.view(*indices.shape, self.dim)

    M.ParallelEngramEmbedding = EngramRows
    cfg = json.load(open(os.path.join(ref_dir, "config.json")))
    cfg.update(n_layers=n_layers, n_mtp_layers=0, dspark_block_size=0, vision_n_layers=0,
               max_batch_size=1, max_seq_len=4096)
    fields = set(M.ModelArgs.__dataclass_fields__)
    args = M.ModelArgs(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items() if k in fields})
    return M, args


def load(model, r0, r1):
    a, b = _Shards(r0), _Shards(r1)
    sd = dict(model.named_parameters())
    missing = []
    for name, p in sd.items():
        if name not in a.map:
            missing.append(name)
            continue
        m = EXPERT.search(name)
        if m:
            x, y = a.get(name), b.get(name)
            t = torch.cat([x, y], 0 if m.group(1) in ("w1", "w3") else 1)
            if t.dtype == torch.int8:
                t = t.view(torch.float4_e2m1fn_x2)
        elif name.endswith("wo_a.weight"):  # the reference keeps wo_a dequantized (convert.py does this)
            w, s = a.get(name).float(), a.get(name.replace("weight", "scale")).float()
            t = (w.unflatten(0, (-1, 32)).unflatten(-1, (-1, 32)) * s[:, None, :, None]).flatten(2, 3).flatten(0, 1)
            t = t.bfloat16()
        else:
            t = a.get(name)
        assert t.shape == p.shape, (name, t.shape, p.shape)
        p.data = t.to(p.dtype) if t.dtype != p.dtype else t
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0", required=True)
    ap.add_argument("--r1", required=True)
    ap.add_argument("--engram", required=True)
    ap.add_argument("--ref-dir", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1017-vllm/inference"))
    ap.add_argument("--tok-dir", default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1017-vllm"))
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog. In 1969, Apollo 11 landed on the Moon, "
                                        "and Neil Armstrong said: \"That's one small step for man\"")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--ids", default="", help="JSON list of token ids (overrides --prompt)")
    ap.add_argument("--full-logits", action="store_true", help="dump logits for every position")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sys.path.insert(0, HERE)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tok_dir)
    ids = torch.tensor([json.load(open(a.ids))]) if a.ids else torch.tensor([tok.encode(a.prompt)])
    M, args = build(a.ref_dir, a.layers, _engram_tables(a.engram))
    torch.set_default_dtype(torch.bfloat16)
    t0 = time.time()
    with torch.device("cpu"):
        model = M.Transformer(args, tok)
    missing = load(model, a.r0, a.r1)
    if a.full_logits:
        head_fwd = model.head.forward
        model.head.forward = lambda x, full_logits=False: head_fwd(x, full_logits=True)
    print(f"built + loaded {a.layers} layers in {time.time() - t0:.0f}s; not in checkpoint: {missing}", flush=True)

    dump = {"ids": ids, "actq": os.environ.get("DS41_REF_ACTQ", "1")}

    def hook(key):
        def f(_m, _i, out):
            o = out[0] if isinstance(out, tuple) else out
            dump[key] = o.detach().float().clone()
        return f

    for i, blk in enumerate(model.layers):
        if blk.engram is not None:
            blk.engram.register_forward_hook(hook(f"L{i}.engram"))
        blk.attn.register_forward_hook(hook(f"L{i}.attn"))
        blk.ffn.register_forward_hook(hook(f"L{i}.ffn"))
        blk.register_forward_hook(hook(f"L{i}.out"))
    t0 = time.time()
    _, logits, _ = model(ids, 0)
    dump["logits_last"] = logits.float()
    print(f"forward {ids.shape[1]} tokens in {time.time() - t0:.0f}s; keys {sorted(dump)}", flush=True)
    torch.save(dump, a.out)


if __name__ == "__main__":
    main()
