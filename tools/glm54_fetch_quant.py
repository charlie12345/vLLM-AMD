#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stream-fetch & Loop-Aware Mixed-Quantize zai-org/GLM-5.4 directly to per-rank TP=2 checkpoints.

Quantization layout (Option 1A - Loop-Aware Mixed Quant):
  - Physical L26..53 (28 looped MoE layers, executed 2x/token): 4-bit MXFP4 (E2M1 + UE8M0/32, 4.25 bpw)
    with 2-exponent MSE selection (exp0 vs exp0-1).
  - Physical L3..25, L54..77 (47 single-pass prelude/coda MoE layers): 3-bit affine NK3 (g128, 3.25 bpw)
    with clipped range search + closed-form least-squares (s, b) refit + Lloyd-Max BF16 polish.
  - All dense FFNs (L0..2), 78 MLA projections, 22 DSA indexers, 75 shared experts: exact 1x32 MXFP8.
  - Embeddings, lm_head, norms, router gates, loop region gates: exact BF16/FP32.
  - Vision tower (model.visual.*) and layer-78 MTP (replaced by Inferact/GLM-5.4-DFlash2): skipped.

Per-rank TP=2 streaming:
  - Processes zai-org/GLM-5.4 shards sequentially, keeping at most 1 HF shard (~2.6 GiB) on disk
    (prefetched in background, immediately deleted after processing) and <= 3 open layer buffers in RAM.
  - Rank 0 layers write atomically to --out-r0 on local NVMe.
  - Rank 1 layers stream directly over SSH (--r1-host, e.g. 192.168.68.67 USB4) to --out-r1 with
    zero Rank-1 disk usage on Rank 0.
  - Fully resumable per physical layer (skips layers already present on both r0 and r1).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

from vllm_strix.w3pack import pack_nk3

REPO = "zai-org/GLM-5.4"
NUM_PHYSICAL_LAYERS = 78
NUM_EXPERTS = 256
HIDDEN_SIZE = 6144
MOE_INTER_FULL = 2048
MOE_INTER_LOCAL = 1024
LOOP_PRELUDE = 26
LOOP_LAYERS = 28
LOOP_CYCLES = 2
MXFP4_LAYERS_DEFAULT = set(range(LOOP_PRELUDE, LOOP_PRELUDE + LOOP_LAYERS))  # 26..53

RE_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
RE_EXPERT = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)

# E2M1 positive magnitudes (codes 0..7) and decision midpoints
_E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)

# Non-routed TP=2 slicing rules: suffix -> dim (0 = split rows, 1 = split cols)
_TP_DIM0_PATTERNS = (
    "embed_tokens.weight",
    "lm_head.weight",
    ".mlp.gate_proj.",
    ".mlp.up_proj.",
    ".mlp.shared_experts.gate_proj.",
    ".mlp.shared_experts.up_proj.",
    ".self_attn.q_b_proj.",
    ".self_attn.kv_b_proj.",
)
_TP_DIM1_PATTERNS = (
    ".mlp.down_proj.",
    ".mlp.shared_experts.down_proj.",
    ".self_attn.o_proj.",
)

_ST_DTYPE_MAP = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}


def tp_slice_dim(name: str) -> int | None:
    if any(p in name for p in _TP_DIM0_PATTERNS):
        return 0
    if any(p in name for p in _TP_DIM1_PATTERNS):
        return 1
    return None


def tensor_to_bytes(t: torch.Tensor) -> bytes:
    tc = t.detach().cpu().contiguous()
    return tc.reshape(-1).view(torch.uint8).numpy().tobytes()


def tensor_to_memview(t: torch.Tensor) -> memoryview:
    tc = t.detach().cpu().contiguous()
    return memoryview(tc.reshape(-1).view(torch.uint8).numpy())


def build_safetensors_header(tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> tuple[bytes, list[str]]:
    names = sorted(tensors.keys())
    hdr: dict[str, Any] = {"__metadata__": meta}
    off = 0
    for name in names:
        t = tensors[name]
        dt = _ST_DTYPE_MAP[t.dtype]
        nbytes = t.numel() * t.element_size()
        hdr[name] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    hj = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hj += b" " * (-len(hj) % 8)
    return struct.pack("<Q", len(hj)) + hj, names


def save_safetensors_local(path: str, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header, names = build_safetensors_header(tensors, meta)
    tmp = path + ".part"
    total = len(header)
    with open(tmp, "wb", buffering=16 * 1024 * 1024) as f:
        f.write(header)
        for name in names:
            mv = tensor_to_memview(tensors[name])
            f.write(mv)
            total += len(mv)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return total


def stream_safetensors_ssh(host: str, remote_path: str, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> int:
    header, names = build_safetensors_header(tensors, meta)
    remote_dir = os.path.dirname(remote_path)
    tmp = remote_path + ".part"
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "Compression=no",
        host,
        f"mkdir -p '{remote_dir}' && cat > '{tmp}' && mv -f '{tmp}' '{remote_path}'",
    ]
    total = len(header)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        proc.stdin.write(header)
        for name in names:
            mv = tensor_to_memview(tensors[name])
            proc.stdin.write(mv)
            total += len(mv)
        proc.stdin.close()
    except Exception:
        proc.kill()
        proc.wait()
        raise
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"SSH stream to {host}:{remote_path} failed (rc={rc}): {err}")
    return total


def dequant_mxfp8(w_fp8: torch.Tensor, s_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Exact FP32 dequantization of 1x32 MXFP8 (E4M3FN + UE8M0)."""
    w = w_fp8.to(device=device, dtype=torch.float32)
    s = s_u8.view(torch.uint8).to(device=device, dtype=torch.int32)
    sf = torch.ldexp(torch.ones(s.shape, dtype=torch.float32, device=device), s - 127)
    N, K = w.shape
    return (w.view(N, K // 32, 32) * sf.unsqueeze(-1)).reshape(N, K)


def quant_mxfp4_mse(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] float32 -> OCP MXFP4 (packed uint8 [N, K//2], UE8M0 uint8 [N, K//32]).

    Tests both ceiling exponent exp0 and clipped exp0-1 per 32-weight block, picking lower MSE.
    """
    dev = w_f32.device
    N, K = w_f32.shape
    assert K % 32 == 0
    vals = _E2M1_VALS.to(dev)
    mids = _E2M1_MIDS.to(dev)

    wb = w_f32.view(N, K // 32, 32)
    amax = wb.abs().amax(-1).clamp(min=2.0 ** -126)
    # Smallest power-of-2 scale s = 2^e such that amax / s <= 6.0
    exp0 = torch.ceil(torch.log2(amax / 6.0)).to(torch.int32).clamp(-126, 113)
    exp1 = (exp0 - 1).clamp(-126, 113)

    sign_bit = (wb < 0).to(torch.uint8) << 3
    w_abs = wb.abs()

    def _eval(exp: torch.Tensor):
        inv_s = torch.ldexp(torch.ones_like(amax), -exp)
        scaled = w_abs * inv_s.unsqueeze(-1)
        # bucketize against midpoints -> code 0..7
        idx = torch.bucketize(scaled, mids).to(torch.uint8)
        recon_abs = vals[idx.to(torch.int64)] * torch.ldexp(torch.ones_like(amax), exp).unsqueeze(-1)
        err = (recon_abs - w_abs).square().sum(-1)
        return idx, err

    idx0, err0 = _eval(exp0)
    idx1, err1 = _eval(exp1)
    use1 = err1 < err0
    best_idx = torch.where(use1.unsqueeze(-1), idx1, idx0)
    best_exp = torch.where(use1, exp1, exp0)

    codes = (sign_bit | best_idx).view(N, K // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()
    scale_u8 = (best_exp + 127).to(torch.uint8).contiguous()
    return packed, scale_u8


def quant_nk3_affine_opt(
    w_f32: torch.Tensor,
    group_size: int = 128,
    shrinks: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.74),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] float32 -> optimal 3-bit affine NK3 (lo, hi, scale_bf16, bias_bf16).

    For each group of G weights:
      1. Clipped range search around group midpoint with closed-form least-squares (s, b) refit
         evaluated at exact BF16-rounded (s, b).
      2. Final Lloyd-Max alternating polish (re-assign q -> refit BF16 (s, b) -> re-assign q).
      3. Pack codes 0..7 to NK3 (lo [N, K//4], hi [N, K//8]).
    """
    N, K = w_f32.shape
    assert K % group_size == 0 and group_size % 64 == 0
    ng = K // group_size
    wg = w_f32.view(N, ng, group_size)

    mn0 = wg.amin(-1)
    mx0 = wg.amax(-1)
    mid = 0.5 * (mn0 + mx0)
    half = 0.5 * (mx0 - mn0)
    mw = wg.mean(-1)
    w_centered = wg - mw.unsqueeze(-1)

    best_err = torch.full((N, ng), float("inf"), dtype=torch.float32, device=w_f32.device)
    best_q = torch.zeros((N, ng, group_size), dtype=torch.uint8, device=w_f32.device)
    best_s = torch.zeros((N, ng), dtype=torch.bfloat16, device=w_f32.device)
    best_b = torch.zeros((N, ng), dtype=torch.bfloat16, device=w_f32.device)

    for f in shrinks:
        lo = mid - f * half
        hi = mid + f * half
        s_init = ((hi - lo) / 7.0).clamp(min=1e-8)
        q = torch.round((wg - lo.unsqueeze(-1)) / s_init.unsqueeze(-1)).clamp(0.0, 7.0)

        # Closed-form least-squares affine refit: min_{s, b} ||s*q + b - w||^2
        mq = q.mean(-1)
        qc = q - mq.unsqueeze(-1)
        var_q = (qc * qc).mean(-1)
        cov = (qc * w_centered).mean(-1)
        s_opt = torch.where(var_q > 1e-10, cov / var_q.clamp(min=1e-10), s_init).clamp(min=1e-8)
        b_opt = mw - s_opt * mq

        # Snap to stored BF16 and re-assign optimal codes for exact stored (s_bf, b_bf)
        s_bf = s_opt.to(torch.bfloat16)
        b_bf = b_opt.to(torch.bfloat16)
        sf = s_bf.float().clamp(min=1e-8)
        bf = b_bf.float()
        q2 = torch.round((wg - bf.unsqueeze(-1)) / sf.unsqueeze(-1)).clamp(0.0, 7.0)
        err = (q2 * sf.unsqueeze(-1) + bf.unsqueeze(-1) - wg).square().sum(-1)

        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better.unsqueeze(-1), q2.to(torch.uint8), best_q)
        best_s = torch.where(better, s_bf, best_s)
        best_b = torch.where(better, b_bf, best_b)

    # One final Lloyd-Max polish pass on the winning assignment
    qf = best_q.float()
    mq = qf.mean(-1)
    qc = qf - mq.unsqueeze(-1)
    var_q = (qc * qc).mean(-1)
    cov = (qc * w_centered).mean(-1)
    s_pol = torch.where(var_q > 1e-10, cov / var_q.clamp(min=1e-10), best_s.float()).clamp(min=1e-8)
    b_pol = mw - s_pol * mq
    s_pol_bf = s_pol.to(torch.bfloat16)
    b_pol_bf = b_pol.to(torch.bfloat16)
    sf = s_pol_bf.float().clamp(min=1e-8)
    bf = b_pol_bf.float()
    q_pol = torch.round((wg - bf.unsqueeze(-1)) / sf.unsqueeze(-1)).clamp(0.0, 7.0)
    err_pol = (q_pol * sf.unsqueeze(-1) + bf.unsqueeze(-1) - wg).square().sum(-1)
    better = err_pol < best_err
    best_q = torch.where(better.unsqueeze(-1), q_pol.to(torch.uint8), best_q)
    best_s = torch.where(better, s_pol_bf, best_s)
    best_b = torch.where(better, b_pol_bf, best_b)

    lo_p, hi_p = pack_nk3(best_q.reshape(N, K))
    return lo_p.contiguous(), hi_p.contiguous(), best_s.contiguous(), best_b.contiguous()


def dequant_mxfp4_ref(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    N, K2 = packed.shape
    vals = _E2M1_VALS.to(packed.device)
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF
    codes = torch.stack([lo, hi], dim=-1).reshape(N, K2 * 2)
    sign = torch.where((codes & 8) != 0, -1.0, 1.0)
    mag = vals[(codes & 7).to(torch.int64)]
    sf = torch.ldexp(torch.ones_like(scale_u8, dtype=torch.float32), scale_u8.to(torch.int32) - 127)
    return (sign * mag).view(N, (K2 * 2) // 32, 32).mul(sf.unsqueeze(-1)).reshape(N, K2 * 2)


def dequant_nk3_affine_ref(
    lo: torch.Tensor, hi: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, group_size: int
) -> torch.Tensor:
    N = lo.shape[0]
    K = lo.shape[1] * 4
    lo32 = lo.contiguous().view(torch.int32).reshape(N, K // 16).to(torch.int64)
    hi32 = hi.contiguous().view(torch.int32).reshape(N, K // 32).to(torch.int64)
    q = torch.empty((N, K), dtype=torch.float32, device=lo.device)
    for p in range(8):
        q[:, 2 * p :: 16] = (lo32 >> (2 * p)) & 3
        q[:, 2 * p + 1 :: 16] = (lo32 >> (16 + 2 * p)) & 3
    for p in range(16):
        q[:, 2 * p :: 32] += ((hi32 >> p) & 1) * 4
        q[:, 2 * p + 1 :: 32] += ((hi32 >> (16 + p)) & 1) * 4
    qg = q.view(N, K // group_size, group_size)
    return (qg * scale.float().unsqueeze(-1) + bias.float().unsqueeze(-1)).reshape(N, K)


class LayerAcc:
    """In-memory per-rank accumulator for one physical GLM-5.4 layer."""

    def __init__(self, li: int, is_mxfp4: bool, group_size: int) -> None:
        self.li = li
        self.is_moe = li >= 3
        self.is_mxfp4 = is_mxfp4
        self.group_size = group_size
        self.r0: dict[str, torch.Tensor] = {}
        self.r1: dict[str, torch.Tensor] = {}
        self.pending_exp: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        self.experts_done = 0
        self.non_exp_done = 0

        if self.is_moe:
            prefix = f"model.language_model.layers.{li}.mlp.experts"
            if is_mxfp4:
                for dst in (self.r0, self.r1):
                    dst[f"{prefix}.w13_weight"] = torch.empty((NUM_EXPERTS, 2 * MOE_INTER_LOCAL, HIDDEN_SIZE // 2), dtype=torch.uint8)
                    dst[f"{prefix}.w13_weight_scale"] = torch.empty((NUM_EXPERTS, 2 * MOE_INTER_LOCAL, HIDDEN_SIZE // 32), dtype=torch.uint8)
                    dst[f"{prefix}.w2_weight"] = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER_LOCAL // 2), dtype=torch.uint8)
                    dst[f"{prefix}.w2_weight_scale"] = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER_LOCAL // 32), dtype=torch.uint8)
            else:
                G = group_size
                for dst in (self.r0, self.r1):
                    dst[f"{prefix}.w13_lo"] = torch.empty((NUM_EXPERTS, 2 * MOE_INTER_LOCAL, HIDDEN_SIZE // 4), dtype=torch.uint8)
                    dst[f"{prefix}.w13_hi"] = torch.empty((NUM_EXPERTS, 2 * MOE_INTER_LOCAL, HIDDEN_SIZE // 8), dtype=torch.uint8)
                    dst[f"{prefix}.w13_scale"] = torch.empty((NUM_EXPERTS, 2 * MOE_INTER_LOCAL, HIDDEN_SIZE // G), dtype=torch.bfloat16)
                    dst[f"{prefix}.w13_bias"] = torch.empty((NUM_EXPERTS, 2 * MOE_INTER_LOCAL, HIDDEN_SIZE // G), dtype=torch.bfloat16)
                    dst[f"{prefix}.w2_lo"] = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER_LOCAL // 4), dtype=torch.uint8)
                    dst[f"{prefix}.w2_hi"] = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER_LOCAL // 8), dtype=torch.uint8)
                    dst[f"{prefix}.w2_scale"] = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER_LOCAL // G), dtype=torch.bfloat16)
                    dst[f"{prefix}.w2_bias"] = torch.empty((NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER_LOCAL // G), dtype=torch.bfloat16)

    def add_non_expert(self, name: str, t: torch.Tensor) -> None:
        if name.endswith("weight_scale_inv") and t.dtype != torch.uint8:
            t = t.view(torch.uint8)
        dim = tp_slice_dim(name)
        if dim is None:
            tc = t.contiguous()
            self.r0[name] = tc
            self.r1[name] = tc
        elif dim == 0:
            half = t.shape[0] // 2
            assert t.shape[0] == 2 * half, (name, tuple(t.shape))
            self.r0[name] = t[:half].contiguous()
            self.r1[name] = t[half:].contiguous()
        else:
            half = t.shape[1] // 2
            assert t.shape[1] == 2 * half, (name, tuple(t.shape))
            self.r0[name] = t[:, :half].contiguous()
            self.r1[name] = t[:, half:].contiguous()
        self.non_exp_done += 1

    def add_expert_part(
        self, e: int, proj: str, kind: str, t: torch.Tensor, device: torch.device, stats: dict[str, list[float]] | None = None
    ) -> None:
        key = (e, proj)
        slot = self.pending_exp.setdefault(key, {})
        slot[kind] = t
        if len(slot) < 2:
            return
        self.pending_exp.pop(key)
        w_f32 = dequant_mxfp8(slot["weight"], slot["weight_scale_inv"], device)

        prefix = f"model.language_model.layers.{self.li}.mlp.experts"
        if self.is_mxfp4:
            p, s = quant_mxfp4_mse(w_f32)
            if stats is not None and e < 4:
                rec = dequant_mxfp4_ref(p, s)
                cos = torch.nn.functional.cosine_similarity(w_f32.flatten(), rec.flatten(), dim=0).item()
                rmse = (w_f32 - rec).norm().item() / (w_f32.norm().item() + 1e-12)
                stats["mxfp4_cos"].append(cos)
                stats["mxfp4_rmse"].append(rmse)
            p, s = p.cpu(), s.cpu()
            if proj == "gate_proj":
                self.r0[f"{prefix}.w13_weight"][e, :MOE_INTER_LOCAL].copy_(p[:MOE_INTER_LOCAL])
                self.r0[f"{prefix}.w13_weight_scale"][e, :MOE_INTER_LOCAL].copy_(s[:MOE_INTER_LOCAL])
                self.r1[f"{prefix}.w13_weight"][e, :MOE_INTER_LOCAL].copy_(p[MOE_INTER_LOCAL:])
                self.r1[f"{prefix}.w13_weight_scale"][e, :MOE_INTER_LOCAL].copy_(s[MOE_INTER_LOCAL:])
            elif proj == "up_proj":
                self.r0[f"{prefix}.w13_weight"][e, MOE_INTER_LOCAL:].copy_(p[:MOE_INTER_LOCAL])
                self.r0[f"{prefix}.w13_weight_scale"][e, MOE_INTER_LOCAL:].copy_(s[:MOE_INTER_LOCAL])
                self.r1[f"{prefix}.w13_weight"][e, MOE_INTER_LOCAL:].copy_(p[MOE_INTER_LOCAL:])
                self.r1[f"{prefix}.w13_weight_scale"][e, MOE_INTER_LOCAL:].copy_(s[MOE_INTER_LOCAL:])
            else:
                c_w = MOE_INTER_LOCAL // 2
                c_s = MOE_INTER_LOCAL // 32
                self.r0[f"{prefix}.w2_weight"][e].copy_(p[:, :c_w])
                self.r0[f"{prefix}.w2_weight_scale"][e].copy_(s[:, :c_s])
                self.r1[f"{prefix}.w2_weight"][e].copy_(p[:, c_w:])
                self.r1[f"{prefix}.w2_weight_scale"][e].copy_(s[:, c_s:])
        else:
            lo_p, hi_p, sc, bi = quant_nk3_affine_opt(w_f32, group_size=self.group_size)
            if stats is not None and e < 4:
                rec = dequant_nk3_affine_ref(lo_p, hi_p, sc, bi, self.group_size)
                cos = torch.nn.functional.cosine_similarity(w_f32.flatten(), rec.flatten(), dim=0).item()
                rmse = (w_f32 - rec).norm().item() / (w_f32.norm().item() + 1e-12)
                stats["nk3_cos"].append(cos)
                stats["nk3_rmse"].append(rmse)
            lo_p, hi_p, sc, bi = lo_p.cpu(), hi_p.cpu(), sc.cpu(), bi.cpu()
            if proj == "gate_proj":
                self.r0[f"{prefix}.w13_lo"][e, :MOE_INTER_LOCAL].copy_(lo_p[:MOE_INTER_LOCAL])
                self.r0[f"{prefix}.w13_hi"][e, :MOE_INTER_LOCAL].copy_(hi_p[:MOE_INTER_LOCAL])
                self.r0[f"{prefix}.w13_scale"][e, :MOE_INTER_LOCAL].copy_(sc[:MOE_INTER_LOCAL])
                self.r0[f"{prefix}.w13_bias"][e, :MOE_INTER_LOCAL].copy_(bi[:MOE_INTER_LOCAL])
                self.r1[f"{prefix}.w13_lo"][e, :MOE_INTER_LOCAL].copy_(lo_p[MOE_INTER_LOCAL:])
                self.r1[f"{prefix}.w13_hi"][e, :MOE_INTER_LOCAL].copy_(hi_p[MOE_INTER_LOCAL:])
                self.r1[f"{prefix}.w13_scale"][e, :MOE_INTER_LOCAL].copy_(sc[MOE_INTER_LOCAL:])
                self.r1[f"{prefix}.w13_bias"][e, :MOE_INTER_LOCAL].copy_(bi[MOE_INTER_LOCAL:])
            elif proj == "up_proj":
                self.r0[f"{prefix}.w13_lo"][e, MOE_INTER_LOCAL:].copy_(lo_p[:MOE_INTER_LOCAL])
                self.r0[f"{prefix}.w13_hi"][e, MOE_INTER_LOCAL:].copy_(hi_p[:MOE_INTER_LOCAL])
                self.r0[f"{prefix}.w13_scale"][e, MOE_INTER_LOCAL:].copy_(sc[:MOE_INTER_LOCAL])
                self.r0[f"{prefix}.w13_bias"][e, MOE_INTER_LOCAL:].copy_(bi[:MOE_INTER_LOCAL])
                self.r1[f"{prefix}.w13_lo"][e, MOE_INTER_LOCAL:].copy_(lo_p[MOE_INTER_LOCAL:])
                self.r1[f"{prefix}.w13_hi"][e, MOE_INTER_LOCAL:].copy_(hi_p[MOE_INTER_LOCAL:])
                self.r1[f"{prefix}.w13_scale"][e, MOE_INTER_LOCAL:].copy_(sc[MOE_INTER_LOCAL:])
                self.r1[f"{prefix}.w13_bias"][e, MOE_INTER_LOCAL:].copy_(bi[MOE_INTER_LOCAL:])
            else:
                c_lo = MOE_INTER_LOCAL // 4
                c_hi = MOE_INTER_LOCAL // 8
                c_g = MOE_INTER_LOCAL // self.group_size
                self.r0[f"{prefix}.w2_lo"][e].copy_(lo_p[:, :c_lo])
                self.r0[f"{prefix}.w2_hi"][e].copy_(hi_p[:, :c_hi])
                self.r0[f"{prefix}.w2_scale"][e].copy_(sc[:, :c_g])
                self.r0[f"{prefix}.w2_bias"][e].copy_(bi[:, :c_g])
                self.r1[f"{prefix}.w2_lo"][e].copy_(lo_p[:, c_lo:])
                self.r1[f"{prefix}.w2_hi"][e].copy_(hi_p[:, c_hi:])
                self.r1[f"{prefix}.w2_scale"][e].copy_(sc[:, c_g:])
                self.r1[f"{prefix}.w2_bias"][e].copy_(bi[:, c_g:])

        self.experts_done += 1


def remote_file_exists(host: str, path: str) -> bool:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"test -f '{path}'"], check=False)
    return r.returncode == 0


def list_remote_files(host: str, directory: str) -> set[str]:
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"ls -1 '{directory}' 2>/dev/null || true"],
        capture_output=True, text=True, check=False,
    )
    return {line.strip() for line in r.stdout.splitlines() if line.strip()}


def write_remote_text(host: str, remote_path: str, content: str) -> None:
    remote_dir = os.path.dirname(remote_path)
    tmp = remote_path + ".part"
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p '{remote_dir}' && cat > '{tmp}' && mv -f '{tmp}' '{remote_path}'"],
        input=content.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"write_remote_text failed: {proc.stderr.decode()}")


def copy_remote_file(host: str, local_path: str, remote_path: str) -> None:
    remote_dir = os.path.dirname(remote_path)
    tmp = remote_path + ".part"
    with open(local_path, "rb") as f:
        data = f.read()
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p '{remote_dir}' && cat > '{tmp}' && mv -f '{tmp}' '{remote_path}'"],
        input=data,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"copy_remote_file failed: {proc.stderr.decode()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-r0", default="/home/caf/models/GLM-5.4-strix")
    ap.add_argument("--out-r1", default="/home/caf/models/GLM-5.4-strix")
    ap.add_argument("--r1-host", default="amd-halo", help="SSH host for Rank 1 (empty = local only)")
    ap.add_argument("--tmp-dir", default="/home/caf/models/.glm54_tmp")
    ap.add_argument("--nk3-group-size", type=int, default=128)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--only-layers", default="", help="Comma-separated physical layer IDs (e.g. '3,26') for testing")
    ap.add_argument("--mxfp4-layers", default="", help="Comma-separated physical layer IDs to keep in MXFP4, or 'none' for all-NK3 (default: 26..53)")
    ap.add_argument("--overwrite-layers", default="", help="Comma-separated physical layer IDs to force-recompute and finalize")
    ap.add_argument("--skip-finalize", action="store_true")
    args = ap.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.mxfp4_layers.strip().lower() == "none":
        mxfp4_layers = []
    elif args.mxfp4_layers:
        mxfp4_layers = sorted({int(x.strip()) for x in args.mxfp4_layers.split(",") if x.strip()})
    else:
        mxfp4_layers = sorted(MXFP4_LAYERS_DEFAULT)
    mxfp4_set = set(mxfp4_layers)

    only_layers: set[int] | None = None
    if args.only_layers:
        only_layers = {int(x.strip()) for x in args.only_layers.split(",") if x.strip()}
    overwrite_layers: set[int] = set()
    if args.overwrite_layers:
        overwrite_layers = {int(x.strip()) for x in args.overwrite_layers.split(",") if x.strip()}

    os.makedirs(args.out_r0, exist_ok=True)
    os.makedirs(args.tmp_dir, exist_ok=True)

    print(f"[glm54] Loading index from {REPO} (device={device}, nk3_g={args.nk3_group_size}, mxfp4={len(mxfp4_layers)}L)")
    idx_path = hf_hub_download(REPO, "model.safetensors.index.json")
    wm: dict[str, str] = json.load(open(idx_path))["weight_map"]

    # Classify every needed LM tensor -> bucket ("globals" or layer int 0..77)
    bucket_tensors: dict[Any, list[str]] = defaultdict(list)
    shard_buckets: dict[str, set[Any]] = defaultdict(set)
    for name, shard in wm.items():
        if "model.visual." in name:
            continue
        m = RE_LAYER.match(name)
        if m is not None:
            li = int(m.group(1))
            if li >= NUM_PHYSICAL_LAYERS:
                continue  # skip MTP layer 78
            if only_layers is not None and li not in only_layers:
                continue
            bucket: Any = li
        else:
            if only_layers is not None:
                continue
            bucket = "globals"
        bucket_tensors[bucket].append(name)
        shard_buckets[shard].add(bucket)

    def bucket_fname(b: Any) -> str:
        return "globals.safetensors" if b == "globals" else f"layer-{b:03d}.safetensors"

    # Check already completed buckets on r0 (and r1 if r1_host set)
    r0_existing = set(os.listdir(args.out_r0))
    r1_existing = list_remote_files(args.r1_host, args.out_r1) if args.r1_host else r0_existing
    done_buckets = {
        b for b in bucket_tensors
        if bucket_fname(b) in r0_existing and bucket_fname(b) in r1_existing and b not in overwrite_layers
    }
    todo_buckets = [b for b in bucket_tensors if b not in done_buckets]
    print(f"[glm54] Buckets total={len(bucket_tensors)}, already_done={len(done_buckets)}, todo={len(todo_buckets)}")

    # Compute which shards are actually needed for todo_buckets, in shard number order
    needed_shards = sorted(
        {s for s, bs in shard_buckets.items() if any(b not in done_buckets for b in bs)},
        key=lambda s: int(s.split("-")[1]),
    )
    print(f"[glm54] Shards to stream: {len(needed_shards)} (out of 282)")

    # Track last shard for each bucket so we flush as soon as a bucket finishes
    bucket_last_shard: dict[Any, str] = {}
    for s in needed_shards:
        for b in shard_buckets[s]:
            if b not in done_buckets:
                bucket_last_shard[b] = s

    # Open accumulators lazily
    open_layers: dict[int, LayerAcc] = {}
    globals_r0: dict[str, torch.Tensor] = {}
    globals_r1: dict[str, torch.Tensor] = {}
    stats: dict[str, list[float]] = defaultdict(list)

    def download_shard(shard_name: str) -> tuple[str, str]:
        sdir = os.path.join(args.tmp_dir, shard_name.replace(".safetensors", ""))
        os.makedirs(sdir, exist_ok=True)
        path = hf_hub_download(REPO, shard_name, local_dir=sdir, cache_dir=os.path.join(sdir, ".cache"))
        return sdir, path

    def flush_bucket(b: Any, upload_ex: cf.ThreadPoolExecutor) -> cf.Future | None:
        fname = bucket_fname(b)
        meta = {"format": "pt", "strix_glm54": "1"}
        t0 = time.time()
        if b == "globals":
            r0_d, r1_d = globals_r0, globals_r1
        else:
            acc = open_layers.pop(b)
            assert not acc.pending_exp, f"Layer {b} still has unmatched expert parts: {list(acc.pending_exp)[:5]}"
            if acc.is_moe:
                assert acc.experts_done == NUM_EXPERTS * 3, f"Layer {b} incomplete experts: {acc.experts_done}"
            r0_d, r1_d = acc.r0, acc.r1

        p0 = os.path.join(args.out_r0, fname)
        n0 = save_safetensors_local(p0, r0_d, {**meta, "tp_rank": "0"})
        dt_w = time.time() - t0
        kind = "globals" if b == "globals" else ("MXFP4" if b in mxfp4_set else ("dense" if b < 3 else f"NK3-g{args.nk3_group_size}"))
        print(f"  [flush] {fname} ({kind}): r0={n0/1024**3:.3f} GiB written in {dt_w:.1f}s", flush=True)

        fut = None
        if args.r1_host:
            p1 = os.path.join(args.out_r1, fname)
            # Keep r1_d alive until upload completes, then release
            def _up(d=r1_d, path=p1, fn=fname):
                tu = time.time()
                n1 = stream_safetensors_ssh(args.r1_host, path, d, {**meta, "tp_rank": "1"})
                d.clear()
                print(f"  [r1-up] {fn}: {n1/1024**3:.3f} GiB streamed to {args.r1_host} in {time.time()-tu:.1f}s", flush=True)
            fut = upload_ex.submit(_up)
        else:
            r1_d.clear()
        r0_d.clear()
        gc.collect()
        return fut

    t_all = time.time()
    pending_uploads: list[cf.Future] = []

    with cf.ThreadPoolExecutor(max_workers=1) as dl_ex, cf.ThreadPoolExecutor(max_workers=1) as up_ex:
        next_fut = dl_ex.submit(download_shard, needed_shards[0]) if needed_shards else None

        for idx_s, shard in enumerate(needed_shards):
            t_s = time.time()
            assert next_fut is not None
            sdir, spath = next_fut.result()
            t_dl = time.time() - t_s

            # Prefetch next shard while we quantize this one
            if idx_s + 1 < len(needed_shards):
                next_fut = dl_ex.submit(download_shard, needed_shards[idx_s + 1])
            else:
                next_fut = None

            t_q0 = time.time()
            n_tensors = 0
            with safe_open(spath, framework="pt", device="cpu") as f:
                for name in f.keys():
                    if "model.visual." in name:
                        continue
                    m = RE_LAYER.match(name)
                    if m is not None:
                        li = int(m.group(1))
                        if li >= NUM_PHYSICAL_LAYERS:
                            continue
                        if only_layers is not None and li not in only_layers:
                            continue
                        if li in done_buckets:
                            continue
                        acc = open_layers.get(li)
                        if acc is None:
                            acc = LayerAcc(li, li in mxfp4_set, args.nk3_group_size)
                            open_layers[li] = acc
                        me = RE_EXPERT.match(name)
                        if me is not None:
                            e = int(me.group(2))
                            proj = me.group(3)
                            kind = me.group(4)
                            acc.add_expert_part(e, proj, kind, f.get_tensor(name), device, stats)
                        else:
                            acc.add_non_expert(name, f.get_tensor(name))
                        n_tensors += 1
                    else:
                        if only_layers is not None or "globals" in done_buckets:
                            continue
                        t = f.get_tensor(name)
                        dim = tp_slice_dim(name)
                        if dim is None:
                            tc = t.contiguous()
                            globals_r0[name] = tc
                            globals_r1[name] = tc
                        elif dim == 0:
                            half = t.shape[0] // 2
                            globals_r0[name] = t[:half].contiguous()
                            globals_r1[name] = t[half:].contiguous()
                        else:
                            half = t.shape[1] // 2
                            globals_r0[name] = t[:, :half].contiguous()
                            globals_r1[name] = t[:, half:].contiguous()
                        n_tensors += 1

            # Immediately delete temp HF shard to keep disk usage bounded!
            shutil.rmtree(sdir, ignore_errors=True)
            t_q = time.time() - t_q0
            elapsed = time.time() - t_all
            rate = (idx_s + 1) / max(elapsed, 1e-3)
            eta_min = (len(needed_shards) - idx_s - 1) / max(rate, 1e-9) / 60.0
            print(
                f"[{idx_s+1:3d}/{len(needed_shards)}] {shard}: {n_tensors} tensors, "
                f"dl_wait={t_dl:.1f}s quant={t_q:.1f}s open={sorted(open_layers.keys())} ETA={eta_min:.1f}m",
                flush=True,
            )

            # Flush any bucket whose last shard we just finished
            for b in list(shard_buckets[shard]):
                if b not in done_buckets and bucket_last_shard.get(b) == shard:
                    # Wait on previous upload before queuing another so RAM stays bounded
                    while pending_uploads:
                        pending_uploads.pop(0).result()
                    fut = flush_bucket(b, up_ex)
                    if fut is not None:
                        pending_uploads.append(fut)
                    done_buckets.add(b)

        while pending_uploads:
            pending_uploads.pop(0).result()

    if stats:
        print("\n=== Quantization Quality Check (sampled experts vs exact MXFP8) ===")
        for k, vs in sorted(stats.items()):
            print(f"  {k:12s}: mean={sum(vs)/len(vs):.6f} min={min(vs):.6f} max={max(vs):.6f} (n={len(vs)})")

    if args.skip_finalize or only_layers is not None:
        print("[glm54] Done (skip_finalize / only_layers mode).")
        return

    # Finalize metadata, index.json, config.json, tokenizer files, strix_tp_rank.json on BOTH nodes
    print("[glm54] Finalizing config.json, index.json, tokenizer files, and strix_tp_rank.json...")
    r0_weight_map: dict[str, str] = {}
    r0_total_size = 0
    for fn in sorted(os.listdir(args.out_r0)):
        if not fn.endswith(".safetensors"):
            continue
        fp = os.path.join(args.out_r0, fn)
        r0_total_size += os.path.getsize(fp)
        with safe_open(fp, framework="pt", device="cpu") as f:
            for k in f.keys():
                r0_weight_map[k] = fn

    index_json = json.dumps(
        {"metadata": {"total_size": r0_total_size}, "weight_map": r0_weight_map},
        indent=2,
    )
    with open(os.path.join(args.out_r0, "model.safetensors.index.json"), "w") as f:
        f.write(index_json)
    if args.r1_host:
        write_remote_text(args.r1_host, os.path.join(args.out_r1, "model.safetensors.index.json"), index_json)

    # Update config.json with strix_glm54 quantization_config
    cfg_path = hf_hub_download(REPO, "config.json")
    cfg = json.load(open(cfg_path))
    cfg["quantization_config"] = {
        "quant_method": "strix_glm54",
        "mxfp4_layers": mxfp4_layers,
        "nk3_group_size": args.nk3_group_size,
        "loop_prelude_layers": LOOP_PRELUDE,
        "loop_layers": LOOP_LAYERS,
        "loop_cycles": LOOP_CYCLES,
        "pre_sliced_tp": 2,
    }
    cfg_txt = json.dumps(cfg, indent=2)
    with open(os.path.join(args.out_r0, "config.json"), "w") as f:
        f.write(cfg_txt)
    if args.r1_host:
        write_remote_text(args.r1_host, os.path.join(args.out_r1, "config.json"), cfg_txt)

    # Copy tokenizer / chat template / processor / generation config files from zai-org/GLM-5.4
    api = HfApi()
    info = api.model_info(REPO)
    for sib in info.siblings:
        rf = sib.rfilename
        if rf.endswith(".safetensors") or rf in ("config.json", "model.safetensors.index.json"):
            continue
        if rf.startswith(".") or "/" in rf:
            continue
        lp = hf_hub_download(REPO, rf)
        dst0 = os.path.join(args.out_r0, rf)
        if os.path.exists(dst0):
            os.chmod(dst0, 0o644)
        shutil.copyfile(lp, dst0)
        if args.r1_host:
            copy_remote_file(args.r1_host, dst0, os.path.join(args.out_r1, rf))

    # Per-rank safety markers
    m0 = json.dumps({"tp_rank": 0, "tp_size": 2, "source": REPO, "mxfp4_layers": mxfp4_layers, "nk3_group_size": args.nk3_group_size}, indent=2)
    with open(os.path.join(args.out_r0, "strix_tp_rank.json"), "w") as f:
        f.write(m0)
    if args.r1_host:
        m1 = json.dumps({"tp_rank": 1, "tp_size": 2, "source": REPO, "mxfp4_layers": mxfp4_layers, "nk3_group_size": args.nk3_group_size}, indent=2)
        write_remote_text(args.r1_host, os.path.join(args.out_r1, "strix_tp_rank.json"), m1)

    shutil.rmtree(args.tmp_dir, ignore_errors=True)
    print(f"[glm54] ALL DONE! r0_total={r0_total_size/1024**3:.2f} GiB in {(time.time()-t_all)/60:.1f} min")


if __name__ == "__main__":
    main()
