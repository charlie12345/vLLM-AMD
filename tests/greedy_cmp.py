# SPDX-License-Identifier: Apache-2.0
"""Greedy-output equality check across server configs (speculative decoding must not change greedy text).
  python tests/greedy_cmp.py save URL out.json
  python tests/greedy_cmp.py cmp a.json b.json
"""
import json
import sys
import urllib.request

MODEL = "deepseek-v4.1-flash-strix"
PROMPTS = ["Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
           "Explain in three sentences why the sky is blue.",
           "List five prime numbers greater than 100 and explain how you checked one of them.",
           "Write a SQL query that finds the top three customers by total order value.",
           "Translate to French: The meeting is moved to Thursday afternoon because of the holiday.",
           "Give a short JSON object describing a book with title, author, year and tags."]


def save(url, out):
    res = []
    for p in PROMPTS:
        body = {"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": 160, "temperature": 0,
                "reasoning_effort": "low"}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            m = json.load(r)["choices"][0]["message"]
        res.append((m.get("reasoning") or "") + "\n---\n" + (m.get("content") or ""))
    json.dump(res, open(out, "w"))
    print(f"saved {len(res)} outputs")


def cmp(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    same = 0
    for i, (x, y) in enumerate(zip(A, B)):
        if x == y:
            same += 1
        else:
            k = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)))
            print(f"[{i}] differs at char {k}: A={x[max(0, k - 30):k + 40]!r}\n     B={y[max(0, k - 30):k + 40]!r}")
    print(f"identical {same}/{len(A)}")


if __name__ == "__main__":
    (save if sys.argv[1] == "save" else cmp)(sys.argv[2], sys.argv[3])
