# SPDX-License-Identifier: Apache-2.0
"""Long-prompt greedy probe for comparing server configs (e.g. decoder SWA bounded replay on/off).

For several prompt lengths and needle depths, asks for a code hidden in filler text and records the greedy
continuation with top-5 logprobs. `save` writes a JSON file; `cmp A B` reports exact-text matches, needle hits
and the mean |logprob| gap of the first tokens.
  python tests/replay_probe.py save URL out.json
  python tests/replay_probe.py cmp a.json b.json
"""
import json
import sys
import time
import urllib.request

MODEL = "deepseek-v4.1-flash-strix"
CASES = [(n, d) for n in (120, 400, 1000) for d in (0.1, 0.5, 0.97)]


def prompt(n, depth, code):
    lines = [f"Entry {i}: the courier from depot {i * 13 % 97} reported route {i % 41} clear at {i % 24:02d}:00."
             for i in range(n)]
    lines[min(int(n * depth), n - 1)] += f" The secret code is {code}."
    return "\n".join(lines) + "\n\nQuestion: what is the secret code? Answer: The secret code is"


def save(url, out):
    res = []
    for i, (n, d) in enumerate(CASES):
        code = f"{(i * 7919) % 9000 + 1000}-{'ABCDEFGHIJ'[i % 10]}{'KLMNOPQRST'[(i * 3) % 10]}"
        body = json.dumps({"model": MODEL, "prompt": prompt(n, d, code), "max_tokens": 12, "temperature": 0,
                           "logprobs": 5}).encode()
        t = time.time()
        with urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", body,
                                                           {"Content-Type": "application/json"}), timeout=1200) as r:
            j = json.load(r)
        c = j["choices"][0]
        rec = {"n": n, "depth": d, "code": code, "prompt_tokens": j["usage"]["prompt_tokens"], "s": round(time.time() - t, 2),
               "text": c["text"], "hit": code in c["text"], "lp": c["logprobs"]["token_logprobs"],
               "top": c["logprobs"]["top_logprobs"]}
        print(json.dumps({k: rec[k] for k in ("prompt_tokens", "depth", "s", "hit", "text")}), flush=True)
        res.append(rec)
    json.dump(res, open(out, "w"))


def cmp(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    same = gaps = 0
    tot = 0.0
    for x, y in zip(A, B):
        same += x["text"] == y["text"]
        k = 0
        while k < min(len(x["lp"]), len(y["lp"])) and (k == 0 or x["text"] == y["text"]):
            tot += abs(x["lp"][k] - y["lp"][k])
            gaps += 1
            k += 1
            if x["text"] != y["text"]:
                break
        print(f"{x['prompt_tokens']:6d} d={x['depth']:.2f} hitA={x['hit']} hitB={y['hit']} sameText={x['text'] == y['text']} "
              f"tA={x['s']:.1f}s tB={y['s']:.1f}s  A={x['text']!r} B={y['text']!r}")
    print(f"identical {same}/{len(A)}, mean |dlogprob| {tot / max(gaps, 1):.4f} over {gaps} tokens, "
          f"hits A {sum(r['hit'] for r in A)} B {sum(r['hit'] for r in B)}")


if __name__ == "__main__":
    if sys.argv[1] == "save":
        save(sys.argv[2], sys.argv[3])
    else:
        cmp(sys.argv[2], sys.argv[3])
