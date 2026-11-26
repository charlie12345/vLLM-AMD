# SPDX-License-Identifier: Apache-2.0
"""Build a few-layer DeepSeek-V4.1 "mini" checkpoint for one TP rank from that rank's (possibly still
downloading) per-rank checkpoint: layers [0, L), embed, final norm and head. Tensors not yet on disk
(norm/head live in a late source shard) are range-fetched from the pinned revision. The config gets
num_hidden_layers = L; strix_shard.json, the Engram manifest and tokenizer files are copied.

  python -I ds41_mini_ckpt.py --src ~/models/DeepSeek-V4.1-Flash-1017-strix-r0 --layers 4 --out DIR
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds41_fetch_rank import Remote, write_safetensors  # noqa: E402

KEEP_TOP = ("embed.weight", "norm.weight", "head.weight")


def local_tensors(src):
    """{name: (file, dtype, shape, start, end)} over the finished output files (listed in SHA256SUMS)."""
    out = {}
    for line in open(os.path.join(src, "SHA256SUMS")):
        fn = line.split()[1]
        path = os.path.join(src, fn)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        base = 8 + n
        for k, t in hdr.items():
            if k != "__metadata__":
                a, b = t["data_offsets"]
                out[k] = (path, t["dtype"], t["shape"], base + a, base + b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    have = local_tensors(a.src)
    hdrs = json.load(open(os.path.join(a.src, "src_headers.json")))
    want = []
    for shard, v in sorted(hdrs.items()):
        for k in v["tensors"]:
            m = re.match(r"layers\.(\d+)\.", k)
            if (m and int(m.group(1)) < a.layers and ".engram.embed." not in k) or k in KEEP_TOP:
                want.append(k)
    rem = Remote()
    items, blobs = [], []
    for k in want:
        if k in have:
            path, dt, shape, s, e = have[k]
            with open(path, "rb") as f:
                f.seek(s)
                blobs.append(f.read(e - s))
        else:
            shard = next(sh for sh, v in hdrs.items() if k in v["tensors"])
            t = hdrs[shard]["tensors"][k]
            if re.search(r"\.ffn\.experts\.", k):
                raise RuntimeError(f"{k} is an expert tensor and not downloaded yet; wait for the rank fetch")
            dt, shape = t["dtype"], t["shape"]
            base = hdrs[shard]["base"]
            blobs.append(rem.read(shard, base + t["data_offsets"][0], base + t["data_offsets"][1]))
            print(f"fetched {k} ({len(blobs[-1]) / 1e6:.0f} MB)", flush=True)
        items.append((k, dt, shape, None, None, None))
    fn = "mini-00001-of-00001.safetensors"
    write_safetensors(os.path.join(a.out, fn), items, blobs, {"format": "pt"})
    json.dump({"metadata": {"total_size": sum(len(b) for b in blobs)}, "weight_map": {k: fn for k in want}},
              open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    (cfg.get("text_config") or cfg)["num_hidden_layers"] = a.layers
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    for f in ("strix_shard.json", "engram_manifest.json", "tokenizer.json", "tokenizer_config.json",
              "chat_template.jinja", "src_headers.json"):
        if os.path.exists(os.path.join(a.src, f)):
            shutil.copy2(os.path.join(a.src, f), a.out)
    if os.path.isdir(os.path.join(a.src, "encoding")):
        shutil.copytree(os.path.join(a.src, "encoding"), os.path.join(a.out, "encoding"), dirs_exist_ok=True)
    print(f"mini: {len(want)} tensors, {sum(len(b) for b in blobs) / 1e9:.1f} GB -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
