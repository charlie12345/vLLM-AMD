# SPDX-License-Identifier: Apache-2.0
"""Short speed probe: prefill TTFT at one length and plain decode tok/s (token-id prompts, ignore_eos).
  python3 quick_bench.py URL [prefill_len] [decode_tokens]"""
import json
import os
import random
import sys
import time

import requests

URL = sys.argv[1]
PLEN = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
NDEC = int(sys.argv[3]) if len(sys.argv) > 3 else 128
DCTX = int(sys.argv[4]) if len(sys.argv) > 4 else 32
model = requests.get(f"{URL}/v1/models", timeout=10).json()["data"][0]["id"]
rnd = random.Random(int(os.environ.get("QB_SEED", "0")))  # vary per run in one server: same prompt = prefix-cache hit


def run(n_prompt, n_out):
    body = {"model": model, "prompt": [rnd.randrange(1000, 100000) for _ in range(n_prompt)], "max_tokens": n_out,
            "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = None
    ntok = 0
    with requests.post(f"{URL}/v1/completions", json=body, stream=True, timeout=3600) as r:
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            c = json.loads(line[6:])
            if c.get("choices") and first is None:
                first = time.perf_counter()
            if c.get("usage"):
                ntok = c["usage"]["completion_tokens"]
    end = time.perf_counter()
    return first - t0, (ntok - 1) / (end - first) if ntok > 1 else 0.0


run(16, 4)
ttft, _ = run(PLEN, 1)
print(json.dumps({"test": "prefill", "prompt": PLEN, "ttft_s": round(ttft, 3), "prefill_tok_s": round(PLEN / ttft, 1)}), flush=True)
for ctx in sorted({32, DCTX}):
    _, dec = run(ctx, NDEC)
    print(json.dumps({"test": "decode", "context": ctx, "tokens": NDEC, "decode_tok_s": round(dec, 2)}), flush=True)
