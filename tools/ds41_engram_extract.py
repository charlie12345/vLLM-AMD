# SPDX-License-Identifier: Apache-2.0
"""Prepare one rank's DeepSeek-V4.1 Engram tables for the NVMe row reader.

Each Engram layer (1, 14) has 24 hash heads (n-gram 2..4 x 8 heads); head h owns a contiguous block of
primes[h] rows. A row is 256 FP8-E4M3 values + 8 E8M0 scales (per 32) = 264 bytes ("row264"). The GE2
DeepSeek GGUF already holds these rows losslessly in exactly that interleaved layout, so this tool only
locates byte ranges; it never decodes GGUF tensor data.

  --mode extract : copy this rank's heads into <out>/engram-L<layer>.bin (row264, heads back to back)
  --mode inplace : no copy; the manifest points into the source file

Both write <out>/engram_manifest.json {layer: {row_bytes, heads: [{head, rows, path, offset}]}} and,
with --verify N, compare N random rows per layer byte-for-byte with the official safetensors
(layers.L.engram.embed.weight / .scale, fetched by HTTP range request).

  python -I ds41_engram_extract.py --gguf Q2.gguf --heads 0-11 --out DIR [--mode extract|inplace] [--verify 512]
"""
import argparse
import json
import os
import random
import struct
import sys

ROW = 264
HEADS = 24


def gguf_meta(path):
    """Minimal GGUF v3 header walk: returns (kv dict for deepseek41.engram.*, {tensor: (abs_offset, nbytes_hint)})."""
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    assert f.read(4) == b"GGUF"
    ver = rd("I")
    assert ver == 3, ver
    n_t, n_kv = rd("Q"), rd("Q")
    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rstr():
        return f.read(rd("Q")).decode()

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [rval(et) for _ in range(n)]
        return rd(sizes[t])

    kv, align = {}, 32
    for _ in range(n_kv):
        k = rstr()
        v = rval(rd("I"))
        if k.startswith("deepseek41.engram."):
            kv[k] = v
        if k == "general.alignment":
            align = v
    tens = {}
    for _ in range(n_t):
        name = rstr()
        nd = rd("I")
        dims = [rd("Q") for _ in range(nd)]
        rd("I")  # type
        off = rd("Q")
        tens[name] = (off, dims)
    base = f.tell()
    base += -base % align
    return kv, {k: (base + o, d) for k, (o, d) in tens.items()}


def parse_heads(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    assert all(0 <= h < HEADS for h in out) and len(set(out)) == len(out), s
    return out


def official_rows(layer, rows, src_headers):
    """Byte-exact row264 for the given row ids from the official checkpoint (range requests)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ds41_fetch_rank import Remote

    rem = Remote()
    h = json.load(open(src_headers))
    out = {}
    for shard, v in h.items():
        w = v["tensors"].get(f"layers.{layer}.engram.embed.weight")
        sc = v["tensors"].get(f"layers.{layer}.engram.embed.scale")
        if not w:
            continue
        for r in rows:
            a = v["base"] + w["data_offsets"][0] + r * 256
            b = v["base"] + sc["data_offsets"][0] + r * 8
            out[r] = rem.read(shard, a, a + 256) + rem.read(shard, b, b + 8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--heads", required=True, help="hash heads this rank serves, e.g. 0-11")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("extract", "inplace"), default="extract")
    ap.add_argument("--verify", type=int, default=0)
    ap.add_argument("--src-headers", default="")
    a = ap.parse_args()
    heads = parse_heads(a.heads)
    kv, tens = gguf_meta(a.gguf)
    assert kv["deepseek41.engram.encoding"] == "e4m3_e8m0_32_row264", kv.get("deepseek41.engram.encoding")
    layers, primes = kv["deepseek41.engram.layer_ids"], kv["deepseek41.engram.primes"]
    assert len(primes) == HEADS * len(layers)
    os.makedirs(a.out, exist_ok=True)
    man = {"encoding": "e4m3_e8m0_32_row264", "row_bytes": ROW, "source": os.path.abspath(a.gguf), "layers": {}}
    for li, layer in enumerate(layers):
        lp = primes[li * HEADS:(li + 1) * HEADS]
        off, dims = tens[f"blk.{layer}.engram_embd.weight"]
        assert dims == [ROW, sum(lp)], (layer, dims, sum(lp))
        starts = [sum(lp[:h]) for h in range(HEADS)]
        ent = []
        dst = os.path.join(a.out, f"engram-L{layer}.bin")
        if a.mode == "extract":
            tmp, pos = dst + ".part", 0
            with open(a.gguf, "rb") as src, open(tmp, "wb") as o:
                for h in heads:
                    src.seek(off + starts[h] * ROW)
                    left = lp[h] * ROW
                    while left:
                        buf = src.read(min(left, 256 << 20))
                        o.write(buf)
                        left -= len(buf)
                    ent.append({"head": h, "rows": lp[h], "first_row": starts[h], "path": dst, "offset": pos})
                    pos += lp[h] * ROW
                    print(f"L{layer} head {h}: {lp[h]} rows", flush=True)
                o.flush()
                os.fsync(o.fileno())
            os.replace(tmp, dst)
        else:
            for h in heads:
                ent.append({"head": h, "rows": lp[h], "first_row": starts[h], "path": os.path.abspath(a.gguf),
                            "offset": off + starts[h] * ROW})
        man["layers"][str(layer)] = {"primes": lp, "heads": ent}
        if a.verify:
            rng = random.Random(layer)
            pick = [(e, rng.randrange(e["rows"])) for e in ent for _ in range(max(1, a.verify // len(ent)))]
            ref = official_rows(layer, [e["first_row"] + r for e, r in pick], a.src_headers)
            bad = 0
            for e, r in pick:
                with open(e["path"], "rb") as f:
                    f.seek(e["offset"] + r * ROW)
                    bad += f.read(ROW) != ref[e["first_row"] + r]
            print(f"L{layer} verify: {len(pick) - bad}/{len(pick)} rows identical to the official checkpoint", flush=True)
            assert bad == 0
    json.dump(man, open(os.path.join(a.out, "engram_manifest.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
