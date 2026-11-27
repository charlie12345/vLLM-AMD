# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 vision tower on one gfx1151 (vLLM's own ViT + aligner modules, data-parallel mode, i.e. no TP
collectives): (1) a max-size image (9216 ViT patches) with a hipGetLastError check after every leaf module, to find a
kernel launch that fails without raising; (2) accuracy vs an independent fp32 CPU reference on a small image.
GPU: window.  python tests/vision_vit_check.py MODEL_DIR"""
import ctypes
import json
import os
import struct
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import vllm.models.deepseek_v4.common.vision as V
from vllm.config import VllmConfig, set_current_vllm_config

model_dir = sys.argv[1]
torch.cuda.is_available()  # loads the HIP runtime torch links against; reuse that exact library
hip = ctypes.CDLL(next(ln.split()[-1] for ln in open("/proc/self/maps") if "libamdhip64" in ln))
hip.hipGetErrorString.restype = ctypes.c_char_p


def last_error():
    e = hip.hipGetLastError()
    return None if e == 0 else f"{e} {hip.hipGetErrorString(e).decode()}"


def load_vision(path):
    fh = open(path, "rb")
    n = struct.unpack("<Q", fh.read(8))[0]
    hdr = json.loads(fh.read(n))
    base = 8 + n
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        fh.seek(base + a)
        out[k] = torch.frombuffer(bytearray(fh.read(b - a)), dtype=torch.bfloat16).reshape(v["shape"])
    return out


c = json.load(open(os.path.join(model_dir, "config.json")))
vc = c["vision_config"]
cfg = SimpleNamespace(vision_dim=vc["hidden_size"], vision_n_heads=vc["num_attention_heads"],
                      vision_patch_size=vc["patch_size"], vision_n_layers=vc["num_hidden_layers"],
                      vision_rope_theta=vc["rope_theta"], vision_inter_dim=vc["intermediate_size"],
                      vision_downsample_ratio=vc["downsample_ratio"],
                      hidden_size=c.get("hidden_size") or c["text_config"]["hidden_size"])
V.is_vit_use_data_parallel = lambda *a, **k: True  # --mm-encoder-tp-mode data
W = load_vision(os.path.join(model_dir, "vision.safetensors"))
from vllm.distributed import init_distributed_environment, initialize_model_parallel

with set_current_vllm_config(VllmConfig()):
    init_distributed_environment(1, 0, "tcp://127.0.0.1:29571", 0, "gloo")
    initialize_model_parallel(1, 1)
    vit, aligner = V.DeepseekV4ViT(cfg), V.DeepseekV4Aligner(cfg)
params = {**{"vision." + k: p for k, p in vit.named_parameters()}, **{"aligner." + k: p for k, p in aligner.named_parameters()}}
missing = sorted(set(params) - set(W))
assert not missing, f"weights missing from vision.safetensors: {missing[:5]}"
with torch.no_grad():
    for k, p in params.items():
        assert tuple(p.shape) == tuple(W[k].shape), (k, p.shape, W[k].shape)
        p.data = W[k].clone()
vit, aligner = vit.cuda().bfloat16(), aligner.cuda().bfloat16()
print(f"loaded {len(params)} tensors; attn backend {vit.blocks[0].attn.attn.attn_backend}", flush=True)

from contextlib import nullcontext

from torch.nn.attention import SDPBackend, sdpa_kernel

from vllm.v1.attention.backends.registry import AttentionBackendEnum as AB

first_bad = []


def hook(mod, inp, out, name=""):
    torch.cuda.synchronize()
    e = last_error()
    if e and not first_bad:
        first_bad.append(f"{name} ({type(mod).__name__}): {e}")


for name, m in list(vit.named_modules()) + [("aligner." + n, m) for n, m in aligner.named_modules()]:
    if name and not list(m.children()) or type(m).__name__ in ("MMEncoderAttention",):
        m.register_forward_hook(lambda mod, i, o, name=name: hook(mod, i, o, name))


# accuracy reference: fp32 CPU, independent implementation from the checkpoint names
def ref_forward(x, gh, gw):
    f = lambda k: W[k].float()
    def norm(t, k):
        return t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1e-6) * f(k)
    h = x.flatten(1) @ f("vision.patch_embed.proj.weight").t() + f("vision.patch_embed.proj.bias")
    cos, sin = V._compute_vision_cos_sin(gh, gw, cfg.vision_dim // cfg.vision_n_heads // 2, cfg.vision_rope_theta)
    nh, hd = cfg.vision_n_heads, cfg.vision_dim // cfg.vision_n_heads
    def rot(t):
        a, b = t.chunk(2, -1)
        return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)
    for i in range(cfg.vision_n_layers):
        b = f"vision.blocks.{i}."
        qkv = norm(h, b + "norm1.weight") @ f(b + "attn.wqkv.weight").t() + f(b + "attn.wqkv.bias")
        q, k, v = (t.view(-1, nh, hd) for t in qkv.chunk(3, -1))
        o = F.scaled_dot_product_attention(rot(q).transpose(0, 1), rot(k).transpose(0, 1), v.transpose(0, 1))
        h = h + o.transpose(0, 1).reshape(len(h), -1) @ f(b + "attn.wo.weight").t() + f(b + "attn.wo.bias")
        gu = norm(h, b + "norm2.weight") @ f(b + "mlp.w1.weight").t()
        g, u = gu.chunk(2, -1)
        h = h + (F.silu(g) * u) @ f(b + "mlp.w2.weight").t()
    h = norm(h, "vision.norm.weight")
    r = cfg.vision_downsample_ratio
    t = F.pad(h.view(gh, gw, -1).permute(2, 0, 1), (0, -gw % r, 0, -gh % r))
    t = F.unfold(t.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
    t = F.gelu(t @ f("aligner.w1.weight").t() + f("aligner.w1.bias"))
    return t @ f("aligner.w2.weight").t() + f("aligner.w2.bias")


p = cfg.vision_patch_size
torch.manual_seed(0)
ag = (20, 23)
xa = torch.randn(ag[0] * ag[1], 3, p, p).bfloat16()
ref = ref_forward(xa.float(), *ag)
VARIANTS = {"TORCH_SDPA": (AB.TORCH_SDPA, None), "SDPA_MATH": (AB.TORCH_SDPA, SDPBackend.MATH),
            "SDPA_EFFICIENT": (AB.TORCH_SDPA, SDPBackend.EFFICIENT_ATTENTION),
            "SDPA_FLASH": (AB.TORCH_SDPA, SDPBackend.FLASH_ATTENTION), "TRITON_ATTN": (AB.TRITON_ATTN, None)}
for label in os.environ.get("VIT_BACKENDS", "TORCH_SDPA").split(","):
    backend, sdpa = VARIANTS[label]
    for m in vit.modules():
        if type(m).__name__ == "MMEncoderAttention":
            m.attn_backend = backend
    res = {"variant": label}
    try:
        with sdpa_kernel([sdpa]) if sdpa is not None else nullcontext(), torch.no_grad():
            for gh, gw in ((96, 96), (36, 36)):
                last_error()
                first_bad.clear()
                x = torch.randn(gh * gw, 3, p, p, dtype=torch.bfloat16, device="cuda")
                y = aligner(vit(x, gh, gw), gh, gw)
                torch.cuda.synchronize()
                t = time.perf_counter()
                aligner(vit(x, gh, gw), gh, gw)
                torch.cuda.synchronize()
                res[f"{gh}x{gw}"] = {"finite": bool(y.isfinite().all()), "err": first_bad[0] if first_bad else None,
                                     "s_warm": round(time.perf_counter() - t, 3)}
            last_error()
            y = aligner(vit(xa.cuda(), *ag), *ag).float().cpu()
        res["rel_err_vs_fp32"] = round(((y - ref).norm() / ref.norm()).item(), 5)
        res["cos"] = round(F.cosine_similarity(y.flatten(), ref.flatten(), dim=0).item(), 6)
    except Exception as e:  # noqa: BLE001
        res["exception"] = f"{type(e).__name__}: {str(e)[:200]}"
        last_error()
    print(json.dumps(res), flush=True)
