# SPDX-License-Identifier: Apache-2.0
"""Index the tensors of a sharded GGUF on Hugging Face by reading only the shard headers (HTTP range requests).

  python tools/ista_gguf_index.py REPO REVISION PREFIX NSHARDS out.json
  e.g. ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF 65d53bc8 DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS 6

Writes [{name, type, shape, shard, url, offset, nbytes}], offset = absolute byte offset of the tensor data in its
shard file, so a converter can fetch any tensor (or row range of one) with range requests.
"""
import json
import struct
import sys
import urllib.request

GGUF_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
              19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
              27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
# (block elements, block bytes)
SIZES = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q5_K": (256, 176), "Q6_K": (256, 210),
         "Q4_K": (256, 144), "Q2_K": (256, 84), "Q3_K": (256, 110), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74),
         "IQ2_S": (256, 82), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ1_S": (256, 50), "IQ1_M": (256, 56),
         "IQ4_NL": (32, 18), "IQ4_XS": (256, 136), "I8": (1, 1), "I32": (1, 4)}


def fetch(url, start, length):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


class Buf:
    def __init__(self, url):
        self.url, self.data, self.pos = url, b"", 0

    def need(self, n):
        while len(self.data) < self.pos + n:
            self.data += fetch(self.url, len(self.data), max(4 << 20, self.pos + n - len(self.data)))

    def take(self, fmt):
        n = struct.calcsize(fmt)
        self.need(n)
        v = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += n
        return v if len(v) > 1 else v[0]

    def string(self):
        n = self.take("<Q")
        self.need(n)
        s = self.data[self.pos:self.pos + n].decode("utf-8", "replace")
        self.pos += n
        return s


SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def skip_value(b, vt):
    if vt in SCALAR:
        return b.take(SCALAR[vt])
    if vt == 8:
        return b.string()
    if vt == 9:
        et, n = b.take("<I"), b.take("<Q")
        if et in SCALAR:
            size = struct.calcsize(SCALAR[et]) * n
            b.need(size)
            b.pos += size
            return None
        return [skip_value(b, et) for _ in range(n)]
    raise ValueError(f"gguf value type {vt}")


def index_shard(url, shard):
    b = Buf(url)
    assert b.take("<I") == 0x46554747, "not a GGUF file"
    version = b.take("<I")
    n_tensors, n_kv = b.take("<Q"), b.take("<Q")
    align = 32
    for _ in range(n_kv):
        key = b.string()
        vt = b.take("<I")
        val = skip_value(b, vt)
        if key == "general.alignment":
            align = int(val)
    infos = []
    for _ in range(n_tensors):
        name = b.string()
        nd = b.take("<I")
        dims = [b.take("<Q") for _ in range(nd)]
        t = GGUF_TYPES.get(b.take("<I"), "?")
        off = b.take("<Q")
        infos.append((name, dims, t, off))
    data_start = (b.pos + align - 1) // align * align
    out = []
    for name, dims, t, off in infos:
        n = 1
        for d in dims:
            n *= d
        be, bb = SIZES.get(t, (1, 0))
        out.append({"name": name, "type": t, "shape": dims[::-1], "shard": shard, "url": url,
                    "offset": data_start + off, "nbytes": n // be * bb, "gguf_version": version})
    return out


def main():
    repo, rev, prefix, nshards, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    allt = []
    for i in range(1, nshards + 1):
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{prefix}-{i:05d}-of-{nshards:05d}.gguf"
        if i == nshards and "Engram" not in prefix:
            continue  # shard 6 = the shared Engram file (we keep our FP8 tables)
        try:
            ts = index_shard(url, i)
        except Exception as e:  # noqa: BLE001
            print(f"shard {i}: {e}")
            continue
        print(f"shard {i}: {len(ts)} tensors, {sum(t['nbytes'] for t in ts) / 1e9:.1f} GB")
        allt += ts
    json.dump(allt, open(out, "w"))
    print(f"{len(allt)} tensors, {sum(t['nbytes'] for t in allt) / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
