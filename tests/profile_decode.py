# SPDX-License-Identifier: Apache-2.0
"""Profile a short decode on a running server (started with serve_hermes.sh DS41_PROF_DIR=DIR) and summarise GPU
kernel time per engine step. Keep it short: a long full trace once OOM-killed rank 0.
Usage: python tests/profile_decode.py DIR [URL] [max_tokens]"""
import glob
import gzip
import json
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict

D = sys.argv[1]
URL = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8080"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 32


def post(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def drafts():
    m = urllib.request.urlopen(URL + "/metrics", timeout=10).read().decode()
    g = re.search(r'vllm:spec_decode_num_drafts_total\{.*\} ([0-9.e+]+)', m)
    return float(g[1]) if g else 0.0


body = {"model": "deepseek-v4.1-flash-strix", "messages": [{"role": "user", "content":
        "Write a Python function that parses an ISO-8601 date string and returns a datetime. Code only."}],
        "max_tokens": N, "temperature": 0, "reasoning_effort": "low"}
post("/v1/chat/completions", dict(body, max_tokens=8))  # warm the prefix
before = set(glob.glob(os.path.join(D, "**", "*.json*"), recursive=True))
d0 = drafts()
post("/start_profile")
t0 = time.perf_counter()
r = json.loads(post("/v1/chat/completions", body))
wall = time.perf_counter() - t0
post("/stop_profile", timeout=900)
steps = drafts() - d0
ntok = r["usage"]["completion_tokens"]
print(f"{ntok} tokens, {steps:.0f} spec steps, {wall:.2f} s wall (incl. prefill of a short prompt)")
time.sleep(5)
new = [p for p in glob.glob(os.path.join(D, "**", "*.json*"), recursive=True) if p not in before]
new = [p for p in new if "rank0" in p or "tp0" in p.lower()] or new
if not new:
    sys.exit("no new trace")
path = max(new, key=os.path.getmtime)
with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
    ev = [e for e in json.load(f).get("traceEvents", []) if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
CATS = (("moe_mx_gate_up", "moe gate_up"), ("moe_mx_down", "moe down"), ("w8_gemv", "dense w8 gemv"), ("w8_", "dense w8 other"),
        ("gemv_skinny", "gemv_skinny"), ("finish_sum", "usb4 AR wait+sum"), ("post_kernel", "usb4 post"), ("finish_copy", "usb4 copy"),
        ("mhc", "mhc"), ("indexer", "indexer"), ("topk", "topk"), ("engram", "engram"), ("sparse_attn", "sparse attn"),
        ("flash", "attention"), ("attn", "attention"), ("Cijk", "hipBLASLt"), ("rms", "rmsnorm"), ("rope", "rope"),
        ("triton", "triton other"), ("elementwise", "torch elementwise"), ("reduce_kernel", "torch reduce"), ("Memcpy", "memcpy"),
        ("Memset", "memset"))
tot, cnt = defaultdict(float), defaultdict(int)
for e in ev:
    k = next((c for p, c in CATS if p.lower() in e["name"].lower()), e["name"][:70])
    tot[k] += e["dur"]
    cnt[k] += 1
span = max(e["ts"] + e["dur"] for e in ev) - min(e["ts"] for e in ev)
busy = sum(tot.values())
st = max(steps, 1)
print(f"trace {os.path.basename(path)}: {len(ev)} GPU events, span {span / 1e3:.1f} ms, busy {busy / 1e3:.1f} ms "
      f"({100 * busy / span:.0f}%); per step: span {span / st / 1e3:.1f} ms, busy {busy / st / 1e3:.1f} ms")
for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:28]:
    print(f"  {v / st / 1e3:7.2f} ms/step  {cnt[k] / st:7.1f} calls/step  {k}")
