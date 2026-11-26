# SPDX-License-Identifier: Apache-2.0
"""Multi-turn follow-up check against a running server (prefix-cache hit path, like agent harnesses).

Turn 1 sends a long document and asks for a code placed in the middle; turn 2 resends the whole history plus a
new question about a second code near the start, so most of it is served from the prefix cache. Both answers must
contain the exact codes.  Usage: python tests/followup_client.py [URL] [paragraphs]
"""
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
MODEL = "deepseek-v4.1-flash-strix"
A, B = "7-4-1-9-ZEBRA", "3-8-2-6-OTTER"


def chat(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": 400, "temperature": 0,
                       "reasoning_effort": "low", "usage": True}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return d["choices"][0]["message"].get("content") or "", d.get("usage", {}), time.time() - t


paras = [f"Paragraph {i}: weather report for district {i}, light wind, {10 + i % 17} degrees, clear skies."
         for i in range(N)]
paras[N // 10] += f" The backup locker code is {B}."
paras[N // 2] += f" The vault code is {A}."
doc = "\n".join(paras)
msgs = [{"role": "system", "content": "You are a precise assistant. Answer with just the requested value."},
        {"role": "user", "content": doc + "\n\nWhat is the vault code?"}]
a1, u1, t1 = chat(msgs)
msgs += [{"role": "assistant", "content": a1}, {"role": "user", "content": "And what is the backup locker code?"}]
a2, u2, t2 = chat(msgs)
ok1, ok2 = A in a1, B in a2
print(json.dumps({"prompt1": u1.get("prompt_tokens"), "t1_s": round(t1, 2), "answer1": a1.strip()[:60], "ok1": ok1,
                  "prompt2": u2.get("prompt_tokens"), "cached2": (u2.get("prompt_tokens_details") or {}).get("cached_tokens"),
                  "t2_s": round(t2, 2), "answer2": a2.strip()[:60], "ok2": ok2}))
sys.exit(0 if ok1 and ok2 else 1)
