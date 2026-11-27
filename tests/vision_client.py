# SPDX-License-Identifier: Apache-2.0
"""Send one image to the server and print the answer (vision smoke test). Usage: vision_client.py URL IMAGE"""
import base64
import json
import sys
import time
import urllib.request

url, path = sys.argv[1], sys.argv[2]
b64 = base64.b64encode(open(path, "rb").read()).decode()
body = {"model": "deepseek-v4.1-flash-strix", "max_tokens": 1500, "temperature": 0, "reasoning_effort": "low",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "Describe the shapes and their colors, and read the text in the image exactly."}]}]}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                            {"Content-Type": "application/json"}), timeout=600))
m = r["choices"][0]["message"]
print(json.dumps({"s": round(time.time() - t, 1), "prompt_tokens": r["usage"]["prompt_tokens"],
                  "finish": r["choices"][0]["finish_reason"],
                  "reasoning_chars": len(m.get("reasoning_content") or m.get("reasoning") or ""),
                  "answer": (m.get("content") or "")[:400]}))
