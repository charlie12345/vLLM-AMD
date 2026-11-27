# SPDX-License-Identifier: Apache-2.0
"""Add DeepSeek-V4.1's vision tower to a per-rank strix checkpoint (ds41_fetch_rank.py skipped it).

Fetches every vision.* / aligner.* / image_* tensor (BF16, ~1 GB, replicated: vLLM shards them itself) from the
pinned official shards with HTTP range requests, writes DIR/vision.safetensors and registers the tensors in
DIR/model.safetensors.index.json.  python -I tools/ds41_fetch_vision.py DIR
"""
import json
import os
import struct
import sys
import urllib.request

REPO, REV = "deepseek-ai/DeepSeek-V4.1-Flash-1017", "08c8657f"
PREFIXES = ("vision.", "aligner.", "image_")


def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def main():
    out_dir = sys.argv[1]
    base = f"https://huggingface.co/{REPO}/resolve/{REV}/"
    index = json.loads(get(base + "model.safetensors.index.json", 0, 50_000_000))["weight_map"]
    want = {k: f for k, f in index.items() if k.startswith(PREFIXES)}
    tensors = {}
    for f in sorted(set(want.values())):
        url = base + f
        n = struct.unpack("<Q", get(url, 0, 7))[0]
        hdr = json.loads(get(url, 8, 8 + n - 1))
        names = sorted((k for k in hdr if k in want), key=lambda k: hdr[k]["data_offsets"][0])
        got = 0
        for k in names:  # one range per tensor (they may sit between large text-model tensors)
            a, b = hdr[k]["data_offsets"]
            tensors[k] = (hdr[k]["dtype"], hdr[k]["shape"], get(url, 8 + n + a, 8 + n + b - 1))
            got += b - a
        print(f"{f}: {len(names)} tensors, {got / 1e9:.2f} GB", flush=True)
    meta, off, parts = {"__metadata__": {"format": "pt", "source_repo": REPO, "source_rev": REV}}, 0, []
    for k in sorted(tensors):
        dt, shape, data = tensors[k]
        meta[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        parts.append(data)
        off += len(data)
    h = json.dumps(meta, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    tmp = os.path.join(out_dir, "vision.safetensors.part")
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<Q", len(h)))
        fh.write(h)
        for p in parts:
            fh.write(p)
    os.replace(tmp, os.path.join(out_dir, "vision.safetensors"))
    ip = os.path.join(out_dir, "model.safetensors.index.json")
    idx = json.load(open(ip))
    for k in tensors:
        idx["weight_map"][k] = "vision.safetensors"
    json.dump(idx, open(ip + ".tmp", "w"), indent=1)
    os.replace(ip + ".tmp", ip)
    print(f"wrote {len(tensors)} tensors ({off / 1e9:.2f} GB) to {out_dir}/vision.safetensors; index updated")


if __name__ == "__main__":
    main()
