# SPDX-License-Identifier: Apache-2.0
"""Quality fingerprint of a running server with REAL weights: perplexity of a fixed local text
(prompt logprobs via echo) and greedy completions of fixed prompts. Writes one JSON object.
Usage: quality_client.py OUT.json [URL]"""
import json
import math
import sys

import requests

OUT = sys.argv[1]
URL = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
# license texts are memorised (ppl ~1.05); the strix sources are not public, so they discriminate
TEXTS = ["/usr/share/common-licenses/GPL-3", "/usr/share/common-licenses/Apache-2.0",
         "/home/caf/vllm-strix/vllm_strix/communicator.py", "/home/caf/vllm-strix/csrc/kernels/w3.hip",
         "/home/caf/vllm-strix/vllm_strix/quant/w4.py"]
PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Translate to French: The weather is lovely today and we are going to the beach.",
    "List the first ten prime numbers separated by commas.",
    "Summarise the plot of Romeo and Juliet in two sentences.",
]


def mid():
    return requests.get(f"{URL}/v1/models", timeout=30).json()["data"][0]["id"]


def ppl(model, path, max_chars=12000, chunk_tokens=1024):
    text = open(path).read()[:max_chars]
    toks = requests.post(f"{URL}/tokenize", json={"model": model, "prompt": text}, timeout=60).json()["tokens"]
    nll, n = 0.0, 0
    for c in range(0, len(toks) - 1, chunk_tokens):
        ids = toks[c:c + chunk_tokens + 1]
        if len(ids) < 2:
            break
        r = requests.post(f"{URL}/v1/completions", json={"model": model, "prompt": ids, "max_tokens": 1, "echo": True,
                                                         "logprobs": 0, "temperature": 0}, timeout=600).json()
        lps = r["choices"][0]["logprobs"]["token_logprobs"][: len(ids)]
        vals = [v for v in lps[1:] if v is not None]
        nll -= sum(vals)
        n += len(vals)
    return math.exp(nll / n), n


def main():
    model = mid()
    res = {"ppl": {}, "greedy": []}
    for p in TEXTS:
        v, n = ppl(model, p)
        res["ppl"][p.rsplit("/", 1)[-1]] = {"ppl": round(v, 4), "tokens": n}
        print(json.dumps({"ppl": p, "value": round(v, 4), "tokens": n}), flush=True)
    for q in PROMPTS:
        r = requests.post(f"{URL}/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": q}],
                                                              "max_tokens": 128, "temperature": 0}, timeout=600).json()
        res["greedy"].append(r["choices"][0]["message"]["content"])
    json.dump(res, open(OUT, "w"), indent=1)
    print("greedy[0]:", res["greedy"][0][:200].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
