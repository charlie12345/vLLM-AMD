# SPDX-License-Identifier: Apache-2.0
"""Profile N decode steps on a running vLLM server started with
--profiler-config '{"profiler":"torch","torch_profiler_dir":DIR}', then summarise GPU kernel time
per decode step from rank 0's trace. Usage: profile_client.py DIR [tokens]"""

import glob
import gzip
import json
import os
import sys
import time
from collections import defaultdict

import requests

URL = os.environ.get("PROFILE_URL", "http://127.0.0.1:8000")


def run(n, plen=32):
    mid = requests.get(f"{URL}/v1/models").json()["data"][0]["id"]
    body = {"model": mid, "prompt": list(range(1000, 1000 + plen)), "max_tokens": n, "temperature": 0, "ignore_eos": True}
    return requests.post(f"{URL}/v1/completions", json=body, timeout=600).json()


def summarise(path, tokens):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        tr = json.load(f)
    ev = [e for e in tr.get("traceEvents", []) if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    tot = defaultdict(float)
    cnt = defaultdict(int)
    for e in ev:
        name = e["name"]
        key = name
        for pat, k in (("moe_mx_gate_up", "strix mx gate_up"), ("moe_mx_down", "strix mx down"),
                       ("mx_dequant", "strix mx dequant"), ("w8_gemv", "strix w8 gemv"), ("w8_dequant", "strix w8 dequant"),
                       ("finish_sum", "usb4 finish (wait+sum)"), ("post_kernel", "usb4 post"), ("w4_gemv_rr", "strix w4 gemv rr"),
                       ("w4_gemv", "strix w4 gemv"), ("moe_w4_gate_up", "strix moe gate_up"), ("moe_w4_down", "strix moe down"),
                       ("wvSplitK", "wvSplitK (lm_head/unquant)"), ("attention", "attention"), ("paged", "attention"),
                       ("rms", "rmsnorm"), ("rotary", "rope"), ("topk", "router topk"), ("w4_dequant", "strix w4 dequant"),
                       ("Cijk", "hipBLASLt gemm"), ("fused_moe", "triton fused_moe"), ("triton", "triton other")):
            if pat.lower() in name.lower():
                key = k
                break
        tot[key] += e["dur"]
        cnt[key] += 1
    span = max(e["ts"] + e["dur"] for e in ev) - min(e["ts"] for e in ev)
    busy = sum(tot.values())
    print(f"trace {os.path.basename(path)}: {len(ev)} GPU events, span {span / 1e3:.1f} ms, busy {busy / 1e3:.1f} ms, "
          f"{tokens} tokens -> {span / tokens / 1e3:.2f} ms/token wall, {busy / tokens / 1e3:.2f} ms/token GPU busy")
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:25]:
        print(f"  {v / tokens / 1e3:8.3f} ms/token  {cnt[k] / tokens:7.1f} calls/token  {k[:110]}")


def main():
    d, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64
    prefill = len(sys.argv) > 3 and sys.argv[3] == "prefill"
    run(8)
    requests.post(f"{URL}/start_profile", timeout=120)
    t0 = time.perf_counter()
    if prefill:
        run(1, n)  # one n-token prefill; "per token" below means per prompt token
    else:
        run(n)
    print(f"{'prefill' if prefill else 'decode'} {n} tokens: {time.perf_counter() - t0:.2f} s wall", flush=True)
    requests.post(f"{URL}/stop_profile", timeout=600)
    time.sleep(5)
    traces = sorted(glob.glob(os.path.join(d, "**", "*.json*"), recursive=True), key=os.path.getmtime)
    traces = [t for t in traces if "rank0" in t or "rank_0" in t or "TP0" in t or "worker" in t.lower()] or traces
    if not traces:
        print("no trace found under", d)
        return
    for t in traces[-2:]:
        try:
            summarise(t, n)
        except Exception as e:  # noqa: BLE001
            print("could not parse", t, e)


if __name__ == "__main__":
    main()
