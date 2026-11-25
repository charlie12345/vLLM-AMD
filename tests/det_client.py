# SPDX-License-Identifier: Apache-2.0
"""Output fingerprint for comparing two server configurations on the same weights: greedy text and
first-token top logprobs for fixed token-id prompts of several lengths. One JSON line each."""
import json
import random
import sys

import requests

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def main():
    mid = requests.get(f"{URL}/v1/models", timeout=10).json()["data"][0]["id"]
    rnd = random.Random(1)
    for plen in (32, 700, 2048, 7000):
        ids = [rnd.randrange(1000, 100000) for _ in range(plen)]
        body = {"model": mid, "prompt": ids, "max_tokens": 6, "temperature": 0, "ignore_eos": True, "logprobs": 3}
        r = requests.post(f"{URL}/v1/completions", json=body, timeout=600).json()
        ch = r["choices"][0]
        top = ch["logprobs"]["top_logprobs"][0]
        print(json.dumps({"prompt": plen, "text": ch["text"], "top0": {k: round(v, 4) for k, v in top.items()}}), flush=True)


if __name__ == "__main__":
    main()
