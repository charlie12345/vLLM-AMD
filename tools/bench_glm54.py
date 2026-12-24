#!/usr/bin/env python3
"""Benchmark & quality verification harness for GLM-5.4 (Loop-Aware Mixed Quant + DFlash2)."""
import argparse
import json
import re
import time
import urllib.request

BASE = "http://127.0.0.1:8080"


def post_json(path: str, payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_text(path: str) -> str:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as r:
        return r.read().decode()


def get_model_name() -> str:
    data = json.loads(get_text("/v1/models"))
    return data["data"][0]["id"]


def parse_metrics() -> tuple[dict[str, float], dict[int, float]]:
    txt = get_text("/metrics")
    out: dict[str, float] = {}
    per_pos: dict[int, float] = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m_pos = re.match(
            r'^vllm:spec_decode_num_accepted_tokens_per_pos\{[^}]*position="(\d+)"[^}]*\}\s+([0-9eE.+\-]+)$',
            line,
        )
        if m_pos:
            idx, val = int(m_pos.group(1)), float(m_pos.group(2))
            per_pos[idx] = per_pos.get(idx, 0.0) + val
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$", line)
        if m:
            k, v = m.group(1), float(m.group(2))
            if any(
                s in k
                for s in (
                    "spec_decode_num_drafts",
                    "spec_decode_num_draft_tokens",
                    "spec_decode_num_accepted_tokens",
                    "prompt_tokens_total",
                    "generation_tokens_total",
                )
            ):
                out[k] = out.get(k, 0.0) + v
    return out, per_pos


def stream_chat(
    model: str,
    messages: list[dict],
    max_tokens: int = 512,
    temperature: float = 0.0,
    extra: dict | None = None,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    m0, p0 = parse_metrics()
    t0 = time.perf_counter()
    t_first = None
    content = []
    reasoning = []
    tool_calls: dict[int, dict] = {}
    usage = None
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning") or delta.get("reasoning_content")
                tcs = delta.get("tool_calls")
                if (c or rc or tcs) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content.append(c)
                if rc:
                    reasoning.append(rc)
                if tcs:
                    for tc in tcs:
                        idx = tc.get("index", 0)
                        slot = tool_calls.setdefault(
                            idx, {"name": "", "arguments": ""}
                        )
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
    t_end = time.perf_counter()
    m1, p1 = parse_metrics()
    ptok = (usage or {}).get("prompt_tokens", 0)
    ctok = (usage or {}).get("completion_tokens", 0)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    tok_s = max(ctok - 1, 0) / gen_s if ctok > 1 else 0.0
    prefill_s = ptok / max(ttft, 1e-6)
    drafts = sum(v for k, v in m1.items() if "spec_decode_num_drafts_total" in k) - sum(
        v for k, v in m0.items() if "spec_decode_num_drafts_total" in k
    )
    draft_toks = sum(
        v for k, v in m1.items() if "spec_decode_num_draft_tokens_total" in k
    ) - sum(v for k, v in m0.items() if "spec_decode_num_draft_tokens_total" in k)
    acc = sum(
        v for k, v in m1.items() if "spec_decode_num_accepted_tokens_total" in k
    ) - sum(v for k, v in m0.items() if "spec_decode_num_accepted_tokens_total" in k)
    pos_rates = []
    if drafts > 0 and p1:
        for idx in sorted(p1.keys()):
            d = p1.get(idx, 0.0) - p0.get(idx, 0.0)
            pos_rates.append(d / drafts)
    mean_acc = (acc / drafts) if drafts > 0 else 0.0
    acc_rate = (acc / draft_toks) if draft_toks > 0 else 0.0
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_s": ttft,
        "gen_s": gen_s,
        "prefill_tok_s": prefill_s,
        "decode_tok_s": tok_s,
        "drafts": int(drafts),
        "draft_tokens": int(draft_toks),
        "accepted": int(acc),
        "mean_accept": mean_acc,
        "tok_per_step": 1.0 + mean_acc,
        "accept_rate": acc_rate,
        "pos_rates": pos_rates,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
    }


def make_long_prompt(target_words: int, tag: str, needle: str | None = None) -> str:
    n_paras = target_words // 30 + 1
    mid = n_paras // 2
    paras = []
    for i in range(n_paras):
        if needle is not None and i == mid:
            paras.append(f"[{tag}-RECORD] CRITICAL AUDIT CODE: {needle}. Keep this exact value.")
        paras.append(
            f"[{tag}-{i}] The distributed telemetry pipeline recorded sensor batch {i * 17 + 3} "
            f"with throughput {100 + (i % 97)}.{(i * 7) % 10} MB/s across channels alpha, beta, "
            f"gamma and delta while maintaining strict deterministic checksum ordering."
        )
    if needle is not None:
        return (
            "\n".join(paras)
            + "\n\nWhat is the exact CRITICAL AUDIT CODE mentioned in the telemetry log above? Reply with ONLY the code."
        )
    return "\n".join(paras) + "\n\nRespond with exactly one word: OK."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--max-prefill-k", type=int, default=16, help="Max prefill length in K tokens (8, 16, or 32)")
    args = ap.parse_args()

    model = get_model_name()
    print(f"Model: {model}")

    # 1. Warmup (triggers any lazy kernel init / compilation)
    w = stream_chat(
        model,
        [{"role": "user", "content": "Say hello in 3 words."}],
        max_tokens=64,
        temperature=0.0,
        extra={"chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    print(
        f"Warmup: {w['completion_tokens']} tok, {w['decode_tok_s']:.1f} tok/s, "
        f"TTFT {w['ttft_s']*1000:.0f} ms, accept {w['mean_accept']:.2f} ({w['tok_per_step']:.2f} tok/step)"
    )
    print(f"  reply: {w['content']!r}")

    # 2. Decode suite (c=1, warm)
    cases = [
        (
            "code_low",
            "Write a complete, clean Python LRU cache with TTL expiration and O(1) get/put using a doubly linked list and dict. Include brief unit tests.",
            512,
            0.0,
            {"chat_template_kwargs": {"reasoning_effort": "low"}},
        ),
        (
            "prose_low",
            "Write a clear, detailed technical explanation of how unified memory architectures on AMD Strix Halo APUs change LLM inference optimization compared to discrete GPUs.",
            512,
            0.7,
            {"chat_template_kwargs": {"reasoning_effort": "low"}},
        ),
        (
            "math_high",
            "Find the number of ordered pairs of positive integers (a, b) such that 1/a + 1/b = 1/2026. Show your derivation clearly and state the final integer.",
            768,
            0.0,
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
        ),
    ]
    print("\n=== DECODE BENCHMARKS (c=1) ===")
    all_decode_rates = []
    all_accept_lens = []
    for name, prompt, mt, temp, extra in cases:
        r = stream_chat(
            model, [{"role": "user", "content": prompt}], max_tokens=mt, temperature=temp, extra=extra
        )
        all_decode_rates.append(r["decode_tok_s"])
        all_accept_lens.append(r["tok_per_step"])
        ms_step = (r["gen_s"] * 1000.0 / r["drafts"]) if r["drafts"] > 0 else 0.0
        pos_str = " ".join(f"{x:.2f}" for x in r["pos_rates"]) if r["pos_rates"] else "n/a"
        print(
            f"  {name:14s}: {r['decode_tok_s']:6.2f} tok/s | {r['completion_tokens']:4d} tok in {r['gen_s']:6.2f}s ({ms_step:5.1f} ms/step) | "
            f"TTFT {r['ttft_s']*1000:6.0f} ms | accept {r['mean_accept']:.2f}/draft ({r['tok_per_step']:.2f} tok/step, rate {r['accept_rate']*100:.1f}%)"
        )
        if name == "math_high":
            print(f"    [math reasoning len={len(r['reasoning'])} chars, content len={len(r['content'])} chars]")
            print(f"    [math content tail]: {r['content'].strip()[-240:]!r}")
        elif name == "code_low":
            print(f"    [code preview]: {r['content'].strip()[:200]!r}")

    # 3. Tool-calling quality check
    print("\n=== TOOL CALLING CHECK ===")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_memory",
                "description": "Query current unified memory utilization on a named cluster node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hostname": {"type": "string", "description": "Node hostname"},
                        "unit": {"type": "string", "enum": ["MiB", "GiB"]},
                    },
                    "required": ["hostname"],
                },
            },
        }
    ]
    rt = stream_chat(
        model,
        [{"role": "user", "content": "Check the unified memory utilization in GiB on host amd-halo."}],
        max_tokens=256,
        temperature=0.0,
        extra={"tools": tools, "tool_choice": "auto", "chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    print(f"  tool_calls={rt['tool_calls']} | content={rt['content']!r} | {rt['decode_tok_s']:.1f} tok/s")

    # 4. Cold prefill benchmarks + 16K needle-in-a-haystack check
    if not args.skip_prefill:
        print("\n=== COLD PREFILL BENCHMARKS (c=1, unique nonces) ===")
        tag = f"glm54pf{int(time.time())}"
        pf_specs = [("~2K", 1100, None), ("~4K", 2250, None), ("~8K", 4550, None)]
        if args.max_prefill_k >= 16:
            pf_specs.append(("~16K", 9100, "ZETA-9482-HALO"))
        if args.max_prefill_k >= 32:
            pf_specs.append(("~32K", 18200, None))
        for label, words, needle in pf_specs:
            p = make_long_prompt(words, f"{tag}_{label}", needle=needle)
            r = stream_chat(
                model,
                [{"role": "user", "content": p}],
                max_tokens=128 if needle else 32,
                temperature=0.0,
                extra={"chat_template_kwargs": {"reasoning_effort": "low"}},
            )
            extra_info = ""
            if needle is not None:
                ok = needle in r["content"]
                extra_info = f" | NEEDLE={'PASS' if ok else 'FAIL'} ({r['content'].strip()!r})"
            else:
                extra_info = f" | reply={r['content'].strip()[:30]!r}"
            print(
                f"  prefill {label:4s} ({r['prompt_tokens']:5d} tok): {r['prefill_tok_s']:7.1f} tok/s | TTFT {r['ttft_s']:6.2f}s{extra_info}"
            )


if __name__ == "__main__":
    main()
