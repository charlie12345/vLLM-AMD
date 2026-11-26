# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced quality comparison of two server configs (e.g. FP8 vs DENSE4 dense weights).

  python tests/kld_client.py corpus URL corpus.json    # build the text set (local files + 2 model essays)
  python tests/kld_client.py save URL corpus.json out.json   # prompt_logprobs=20 for every corpus text
  python tests/kld_client.py cmp ref.json test.json

cmp reports per text and overall: mean NLL of the actual tokens (PPL), top-1 agreement, and KLD(ref || test)
approximated on the reference's top-20 tokens (a token missing from test's top-20 gets test's 20th logprob, an
upper bound on its probability, so the estimate is a lower bound that is tight when the top-20 mass is ~1).
"""
import json
import math
import sys
import urllib.request

MODEL = "deepseek-v4.1-flash-strix"
CHARS = 6000  # ~1.5K tokens per text


def post(url, body, timeout=1800):
    req = urllib.request.Request(url + "/v1/completions" if "chat" not in body else url + "/v1/chat/completions",
                                 json.dumps({k: v for k, v in body.items() if k != "chat"}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def corpus(url, out):
    texts = []
    for path in ("/usr/share/common-licenses/GPL-3", "/usr/share/common-licenses/Apache-2.0",
                 "/usr/lib/python3.14/textwrap.py", "/usr/lib/python3.14/json/decoder.py"):
        t = open(path, encoding="utf-8", errors="replace").read()
        texts.append({"name": path.rsplit("/", 1)[-1], "text": t[2000:2000 + CHARS]})
    for name, q in (("essay-history", "Write a long, detailed essay on how railways changed nineteenth-century Europe."),
                    ("essay-science", "Explain in depth, for a curious adult, how vaccines train the immune system.")):
        r = post(url, {"chat": 1, "model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 3500,
                       "temperature": 0.7, "seed": 7, "reasoning_effort": "low"})
        m = r["choices"][0]["message"]; texts.append({"name": name, "text": ((m.get("content") or "") or (m.get("reasoning") or ""))[:CHARS]})
    json.dump(texts, open(out, "w"))
    print(f"{len(texts)} texts, {sum(len(t['text']) for t in texts)} chars")


def save(url, cfile, out):
    res = []
    for t in json.load(open(cfile)):
        r = post(url, {"model": MODEL, "prompt": t["text"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": 20,
                    "return_token_ids": True})
        c = r["choices"][0]
        ids = c["prompt_token_ids"]
        rows = []
        for i, d in enumerate(c["prompt_logprobs"][1:], start=1):  # position 0 has no logprobs
            top = {k: v["logprob"] for k, v in d.items() if v["rank"] <= 20}
            act = d[str(ids[i])]["logprob"]
            rows.append({"top": top, "act": act, "r1": min(d, key=lambda k: d[k]["rank"])})
        res.append({"name": t["name"], "rows": rows})
        print(t["name"], len(rows), "positions", flush=True)
    json.dump(res, open(out, "w"))


def cmp(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    tot = {"n": 0, "nll_a": 0.0, "nll_b": 0.0, "agree": 0, "kld": 0.0}
    for x, y in zip(A, B):
        s = {"n": 0, "nll_a": 0.0, "nll_b": 0.0, "agree": 0, "kld": 0.0}
        for ra, rb in zip(x["rows"], y["rows"]):
            floor = min(rb["top"].values())
            s["kld"] += max(0.0, sum(math.exp(lp) * (lp - rb["top"].get(k, floor)) for k, lp in ra["top"].items()))
            s["agree"] += ra["r1"] == rb["r1"]
            s["nll_a"] -= ra["act"]
            s["nll_b"] -= rb["act"]
            s["n"] += 1
        n = max(s["n"], 1)
        print(f"{x['name']:16s} n={s['n']:5d} PPL ref {math.exp(s['nll_a'] / n):7.3f} test {math.exp(s['nll_b'] / n):7.3f} "
              f"top1 agree {s['agree'] / n:.4f}  KLD {s['kld'] / n:.5f}")
        for k in tot:
            tot[k] += s[k]
    n = max(tot["n"], 1)
    print(f"{'ALL':16s} n={tot['n']:5d} PPL ref {math.exp(tot['nll_a'] / n):7.3f} test {math.exp(tot['nll_b'] / n):7.3f} "
          f"top1 agree {tot['agree'] / n:.4f}  KLD {tot['kld'] / n:.5f}")


if __name__ == "__main__":
    if sys.argv[1] == "corpus":
        corpus(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "save":
        save(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        cmp(sys.argv[2], sys.argv[3])
