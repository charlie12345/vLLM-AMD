# SPDX-License-Identifier: Apache-2.0
"""Speculative-decoding step accounting on a running server: tokens/s, steps, acceptance by position, ms/step.
Usage: python tests/spec_step.py [URL] [max_tokens]"""
import json
import os
import re
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
LONG_SRC = open("/usr/lib/python3.14/argparse.py", encoding="utf-8").read()[:26000]
PROMPTS = {"long-code": "Here is a Python module:\n\n" + LONG_SRC + "\n\nWrite a new subclass of ArgumentParser "
                        "named StrictParser that rejects abbreviated long options and duplicate flags, using the "
                        "helpers defined above. Output code only.",
           "long-qa": "Here is a Python module:\n\n" + LONG_SRC + "\n\nExplain step by step how parse_known_args "
                      "processes the command line in this module, naming the functions involved.",
           "code": "Write a complete Python implementation of a binary search tree class with insert, delete, search and "
                   "in-order traversal, with docstrings. Output code only.",
           "prose": "Write a detailed essay about the history of the printing press and its effect on European society."}


def metrics():
    m = urllib.request.urlopen(URL + "/metrics", timeout=10).read().decode()
    out = {}
    for ln in m.splitlines():
        g = re.match(r'vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total\{.*\} ([0-9.e+]+)', ln)
        if g:
            out[g[1]] = float(g[2])
        g = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{.*position="(\d+)"\} ([0-9.e+]+)', ln)
        if g:
            out[f"p{g[1]}"] = float(g[2])
    return out


for name, p in PROMPTS.items():
    body = {"model": "deepseek-v4.1-flash-strix", "messages": [{"role": "user", "content": p}], "max_tokens": N,
            "temperature": 0, "reasoning_effort": os.environ.get("SPEC_EFFORT", "low"), "stream": True, "stream_options": {"include_usage": True}}
    m0 = metrics()
    t0 = time.perf_counter(); first = None; ntok = 0
    with urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                                       {"Content-Type": "application/json"}), timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            c = json.loads(line[6:])
            if c.get("choices") and first is None:
                first = time.perf_counter()
            if c.get("usage"):
                ntok = c["usage"]["completion_tokens"]
    end = time.perf_counter()
    m1 = metrics()
    d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    steps = d.get("drafts", 0)
    acc = [round(d.get(f"p{i}", 0) / steps, 2) for i in range(8) if f"p{i}" in d] if steps else []
    print(json.dumps({"test": name, "tokens": ntok, "decode_tok_s": round((ntok - 1) / (end - first), 2),
                      "steps": steps, "tok_per_step": round((ntok - 1) / steps, 2) if steps else None,
                      "ms_per_step": round((end - first) * 1e3 / steps, 1) if steps else None, "accept_by_pos": acc}))
