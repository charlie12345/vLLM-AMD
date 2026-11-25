# SPDX-License-Identifier: Apache-2.0
"""Decode / prefill benchmark against a running vLLM OpenAI server (token-id prompts, so it
works with dummy weights). Prints one JSON line per measurement."""

import json
import random
import sys
import time

import requests

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def model_id():
    return requests.get(f"{URL}/v1/models", timeout=10).json()["data"][0]["id"]


def run(prompt_ids, max_tokens):
    body = {"model": model_id(), "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True, "stream": True}
    t0 = time.perf_counter()
    stamps = []
    with requests.post(f"{URL}/v1/completions", json=body, stream=True, timeout=1800) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk["choices"] and chunk["choices"][0].get("text") is not None:
                stamps.append(time.perf_counter())
    ttft = stamps[0] - t0
    dec = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 2 else 0.0
    return ttft, dec, len(stamps)


def main():
    rnd = random.Random(0)
    ids = lambda n: [rnd.randrange(1000, 100000) for _ in range(n)]  # noqa: E731
    run(ids(16), 8)  # warm-up
    for _ in range(2):
        ttft, dec, n = run(ids(32), 256)
        print(json.dumps({"test": "decode", "prompt": 32, "tokens": n, "ttft_s": round(ttft, 3), "decode_tok_s": round(dec, 2)}), flush=True)
    for plen in (2048, 7000):
        run(ids(plen), 1)  # first run of a length can include one-time kernel autotuning
        ttft, _, _ = run(ids(plen), 1)
        print(json.dumps({"test": "prefill", "prompt": plen, "ttft_s": round(ttft, 3), "prefill_tok_s": round(plen / ttft, 1)}), flush=True)
    ttft, dec, n = run(ids(7000), 128)
    print(json.dumps({"test": "decode_after_7k", "tokens": n, "decode_tok_s": round(dec, 2)}), flush=True)


if __name__ == "__main__":
    main()
