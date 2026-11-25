# SPDX-License-Identifier: Apache-2.0
# Run on a node with the Qwen3-4B bf16 safetensors (amd-halo); CPU only. VARIANTS=..., TOKENS=1024.
# Perplexity proxy for 3-bit MLP/expert weights on real Qwen3-4B bf16 weights (CPU).
import math, os, sys, time
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
sys.path.insert(0, os.path.expanduser("~/vllm-strix"))
from vllm_strix.w3pack import dequant3, requant3  # noqa: E402

G = 128
sd = load_file("/var/cache/models/hf/Comfy-Org/z_image_turbo/split_files/text_encoders/qwen_3_4b.safetensors")
nl = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("model.layers."))
H = sd["model.embed_tokens.weight"].shape[1]
I = sd["model.layers.0.mlp.gate_proj.weight"].shape[0]
qd = sd["model.layers.0.self_attn.q_proj.weight"].shape[0]
kvd = sd["model.layers.0.self_attn.k_proj.weight"].shape[0]
hd = sd["model.layers.0.self_attn.q_norm.weight"].shape[0]
cfg = Qwen3Config(vocab_size=sd["model.embed_tokens.weight"].shape[0], hidden_size=H, intermediate_size=I,
                  num_hidden_layers=nl, num_attention_heads=qd // hd, num_key_value_heads=kvd // hd, head_dim=hd,
                  rope_theta=1e6, tie_word_embeddings=True, max_position_embeddings=40960, rms_norm_eps=1e-6,
                  torch_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/Qwen3-ASR-1.7B"))
text = open("/usr/share/common-licenses/GPL-3").read()
ids = tok(text, return_tensors="pt").input_ids[:, :2048]


def int4_rtn(w):
    K = w.shape[-1]
    wg = w.float().reshape(*w.shape[:-1], K // G, G)
    mn, mx = wg.amin(-1), wg.amax(-1)
    s = ((mx - mn) / 15).clamp(min=1e-8)
    z = torch.round(-mn / s).clamp(0, 15)
    q = torch.round(wg / s[..., None] + z[..., None]).clamp(0, 15)
    return ((q - z[..., None]) * s[..., None]).reshape(w.shape)


def int3_mse(w, g):
    # RTN with a per-group clipping search (shrink the min/max range, keep the lowest MSE)
    K = w.shape[-1]
    wg = w.float().reshape(*w.shape[:-1], K // g, g)
    mn0, mx0 = wg.amin(-1), wg.amax(-1)
    best = None
    best_err = None
    for f in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
        mn, mx = mn0 * f, mx0 * f
        s = ((mx - mn) / 7).clamp(min=1e-8)
        z = torch.round(-mn / s).clamp(0, 7)
        q = torch.round(wg / s[..., None] + z[..., None]).clamp(0, 7)
        d = (q - z[..., None]) * s[..., None]
        err = (d - wg).pow(2).sum(-1)
        if best is None:
            best, best_err = d, err
        else:
            m = err < best_err
            best = torch.where(m[..., None], d, best)
            best_err = torch.where(m, err, best_err)
    return best.reshape(w.shape)


def variant(name):
    out = {}
    for k, v in sd.items():
        if ".mlp." in k and k.endswith("weight") and name != "bf16":
            w = v.float()
            if name == "int4":
                w = int4_rtn(w)
            elif name == "int4->int3":
                q, s, z = requant3(int4_rtn(w), G, torch.float32)
                w = dequant3(q, s, z, G)
            elif name == "int3":
                q, s, z = requant3(w, G, torch.float32)
                w = dequant3(q, s, z, G)
            elif name == "int3 g64":
                q, s, z = requant3(w, 64, torch.float32)
                w = dequant3(q, s, z, 64)
            elif name == "int4->int3 g64":
                q, s, z = requant3(int4_rtn(w), 64, torch.float32)
                w = dequant3(q, s, z, 64)
            elif name == "int3 mse g128":
                w = int3_mse(w, 128)
            elif name == "int3 mse g64":
                w = int3_mse(w, 64)
            elif name == "int4->int3 mse g64":
                w = int3_mse(int4_rtn(w), 64)
            v = w.to(torch.bfloat16)
        out[k] = v
    out["lm_head.weight"] = sd["model.embed_tokens.weight"]
    return out


for name in os.environ.get("VARIANTS", "bf16,int4,int4->int3,int3").split(","):
    t0 = time.time()
    m = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    m.load_state_dict(variant(name), strict=False)
    m.eval()
    nll, n = 0.0, 0
    with torch.no_grad():
        for c in range(0, ids.shape[1], 512):
            x = ids[:, : c + 512]
            logits = m(x).logits[:, c:-1] if c else m(x).logits[:, :-1]
            tgt = x[:, c + 1:] if c else x[:, 1:]
            lp = torch.log_softmax(logits.float(), -1).gather(-1, tgt[..., None]).squeeze(-1)
            nll -= lp.sum().item()
            n += tgt.numel()
            if c + 512 >= int(os.environ.get("TOKENS", "1024")): break
    print(f"{name:12s} ppl {math.exp(nll / n):8.3f}  ({n} tokens, {time.time() - t0:.0f}s)", flush=True)
    del m
