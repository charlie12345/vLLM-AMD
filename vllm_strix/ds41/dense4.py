# SPDX-License-Identifier: Apache-2.0
"""Opt-in 4-bit dense weights for DeepSeek-V4.1 on gfx1151 (VLLM_STRIX_DS41_DENSE4=1). LOSSY.

The MXFP8 dense projections (wq_a, wq_b, wkv, wo_a, wo_b, shared expert) are ~6.5 GB of the ~7.5 GB each rank
streams per decode token. With this switch they are requantised at load, from the FP8 weights and their E8M0
32x32 block scales, to asymmetric INT4 with one bf16 scale and one integer zero point per 128 input columns
(~4.19 bits per weight), and served by strix::w4_linear (the W4A16 GEMV / dequant+GEMM kernels).

Each group's range is chosen by a small clipping search (shrink the [min, max] range by up to 20%, keep the
lowest squared error), i.e. round-to-nearest without calibration data. The routed experts stay MXFP4 as
released. Gate this on a KLD comparison against the FP8 weights (tests/kld_client.py).

VLLM_STRIX_DS41_DENSE4:
  - 0 (default): off
  - mtp / draft: DSpark draft dense layers only (target stays 100% lossless FP8/MXFP4, KLD=0)
  - 1 / gptq:<dir>: target dense layers only
  - all: target + DSpark draft dense layers
VLLM_STRIX_DS41_DENSE4_SKIP: comma-separated substrings of layer prefixes to keep in FP8 (e.g. "wq_a,wkv").
"""
from __future__ import annotations

import os
import re

import torch

GROUP = 128
_SHRINK = (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.80)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _target_num_layers() -> int:
    try:
        from vllm.config import get_current_vllm_config

        cfg = get_current_vllm_config().model_config.hf_text_config
        return int(getattr(cfg, "num_hidden_layers", 40))
    except Exception:
        return 40


def _is_draft_prefix(prefix: str) -> bool:
    if prefix.startswith("mtp.") or ".mtp." in prefix or "mtp" in prefix.split(".")[:2]:
        return True
    if "main_proj" in prefix or "markov_head" in prefix or "confidence_head" in prefix:
        return True
    m = _LAYER_RE.search(prefix)
    return m is not None and int(m.group(1)) >= _target_num_layers()


def mode() -> str:
    m = os.environ.get("VLLM_STRIX_DENSE4", "")
    if m:
        return m
    return os.environ.get("VLLM_STRIX_DS41_DENSE4", "0")


def wanted(prefix: str, K: int) -> bool:
    m = mode()
    if m.startswith("gptq:"):
        m = "1"
    if m == "0" or K % GROUP != 0 or "kv_b_proj" in prefix:
        return False
    is_draft = _is_draft_prefix(prefix)
    if m in ("mtp", "draft"):
        if not is_draft:
            return False
    elif m != "all" and is_draft:
        return False
    skip_raw = os.environ.get("VLLM_STRIX_DENSE4_SKIP", "") or os.environ.get("VLLM_STRIX_DS41_DENSE4_SKIP", "")
    skip = [s for s in skip_raw.split(",") if s]
    return not any(s in prefix for s in skip)


def fp8_block_to_f32(w: torch.Tensor, s: torch.Tensor, bn: int, rows: slice, bk: int = 32) -> torch.Tensor:
    """FP8 rows [rows] with f32 block scales s [ceil(N/bn)][ceil(K/bk)] -> f32 [n][K]."""
    wr = w[rows].float()
    n, K = wr.shape
    sr = s[rows.start // bn:(rows.stop + bn - 1) // bn] if bn > 1 else s[rows]
    sx = sr.repeat_interleave(bn, dim=0)[:n] if bn > 1 else sr
    return wr * sx.repeat_interleave(bk, dim=1)[:, :K]


@torch.no_grad()
def quantize_rows(W: torch.Tensor):
    """f32 [n][K] -> (uint8 [n][K/2] nibbles (low = even k), uint8 zeros [n][K/G], f32 scales [n][K/G])."""
    n, K = W.shape
    g = W.view(n, K // GROUP, GROUP)
    lo0, hi0 = g.amin(-1), g.amax(-1)
    best_err = torch.full(lo0.shape, float("inf"), device=W.device)
    best_s = torch.ones_like(lo0)
    best_z = torch.zeros_like(lo0)
    for f in _SHRINK:
        lo, hi = lo0 * f, hi0 * f
        s = ((hi - lo) / 15.0).clamp_min(1e-12)
        s = s.bfloat16().float()  # the kernel reads bf16 scales
        z = torch.round(-lo / s).clamp(0, 15)
        q = torch.clamp(torch.round(g / s.unsqueeze(-1)) + z.unsqueeze(-1), 0, 15)
        err = ((q - z.unsqueeze(-1)) * s.unsqueeze(-1) - g).square().sum(-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
        best_z = torch.where(better, z, best_z)
    q = torch.clamp(torch.round(g / best_s.unsqueeze(-1)) + best_z.unsqueeze(-1), 0, 15).to(torch.uint8).view(n, K)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return packed, best_z.to(torch.uint8).contiguous(), best_s.contiguous()


@torch.no_grad()
def requantize(w: torch.Tensor, s: torch.Tensor, bn: int, chunk_rows: int = 2048, bk: int = 32):
    """FP8 weight [N][K] + f32 block scales -> (w4 uint8 [N][K/2], zeros uint8 [N][K/G], scales bf16 [N][K/G])."""
    N, K = w.shape
    step = max(bn, (chunk_rows // bn) * bn) if bn > 1 else chunk_rows
    pw, pz, ps = [], [], []
    for r0 in range(0, N, step):
        W = fp8_block_to_f32(w, s, bn, slice(r0, min(N, r0 + step)), bk=bk)
        a, b, c = quantize_rows(W)
        pw.append(a)
        pz.append(b)
        ps.append(c)
    return torch.cat(pw), torch.cat(pz), torch.cat(ps).bfloat16()


# ---------------------------------------------------------------------------------------------------------------
# GPTQ (Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", 2022),
# written from the paper's algorithm: columns are quantised left to right and each column's rounding error is
# spread over the not-yet-quantised columns through the inverse Hessian of the layer input (H = sum x^T x).
# Group parameters (asymmetric INT4, bf16 scale, integer zero, 128 columns) are chosen when a group starts, from
# the error-updated weights, with the same clipping search as the RTN path.
@torch.no_grad()
def _group_params(Wg: torch.Tensor):
    lo0, hi0 = Wg.amin(-1), Wg.amax(-1)
    best_err = torch.full(lo0.shape, float("inf"), device=Wg.device)
    best_s, best_z = torch.ones_like(lo0), torch.zeros_like(lo0)
    for f in _SHRINK:
        lo, hi = lo0 * f, hi0 * f
        s = ((hi - lo) / 15.0).clamp_min(1e-12).bfloat16().float()
        z = torch.round(-lo / s).clamp(0, 15)
        q = torch.clamp(torch.round(Wg / s[:, None]) + z[:, None], 0, 15)
        err = ((q - z[:, None]) * s[:, None] - Wg).square().sum(-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
        best_z = torch.where(better, z, best_z)
    return best_s, best_z


@torch.no_grad()
def gptq(W: torch.Tensor, H: torch.Tensor, damp: float = 0.01):
    """W f32 [N][K] (modified in place), H f32 [K][K] -> (w4 uint8 [N][K/2], zeros uint8 [N][K/G], scales bf16)."""
    N, K = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += torch.eye(K, device=H.device) * (damp * torch.mean(torch.diag(H)))
    L = torch.linalg.cholesky(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    del L, H
    Q = torch.empty((N, K), dtype=torch.uint8, device=W.device)
    S = torch.empty((N, K // GROUP), dtype=torch.float32, device=W.device)
    Z = torch.empty((N, K // GROUP), dtype=torch.float32, device=W.device)
    for i1 in range(0, K, GROUP):
        i2 = i1 + GROUP
        W1 = W[:, i1:i2].clone()
        Err = torch.empty_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        s, z = _group_params(W1)
        S[:, i1 // GROUP], Z[:, i1 // GROUP] = s, z
        for i in range(GROUP):
            w = W1[:, i]
            q = torch.clamp(torch.round(w / s) + z, 0, 15)
            Q[:, i1 + i] = q.to(torch.uint8)
            e = (w - (q - z) * s) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None, :]
            Err[:, i] = e
        if i2 < K:
            W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    packed = (Q[:, 0::2] | (Q[:, 1::2] << 4)).contiguous()
    return packed, Z.to(torch.uint8).contiguous(), S.bfloat16().contiguous()


# ---------------------------------------------------------------------------------------------------------------
# Calibration inside the serving process (VLLM_STRIX_DS41_GPTQ_CALIB=dir, FP8 weights, DENSE4 off).
# Arm with `touch dir/ARM`, then send calibration prompts (tests/gptq_calib_client.py). Eager prefill forwards
# (>= 64 rows, not graph capture) add x^T x of each dense layer input for the current set of decoder layers;
# after GPTQ_TOKENS rows the set is quantised (both ranks see the same tokens, so they move in lockstep), saved
# to dir/r<rank>/<prefix>.pt, and the next set starts. dir/r<rank>/DONE marks the end. Run it with decoder
# replay off (VLLM_STRIX_DS41_REPLAY=0), or layers 21-39 only see each request's last 128 tokens.
import re as _re  # noqa: E402
import time as _time  # noqa: E402

_LAYER_RE = _re.compile(r"layers\.(\d+)\.")


class _Calib:
    def __init__(self, d: str):
        self.dir = d
        self.tokens = int(os.environ.get("VLLM_STRIX_GPTQ_TOKENS") or os.environ.get("VLLM_STRIX_DS41_GPTQ_TOKENS", "16384"))
        self.per = int(os.environ.get("VLLM_STRIX_GPTQ_LAYERS_PER_PASS") or os.environ.get("VLLM_STRIX_DS41_GPTQ_LAYERS_PER_PASS", "4"))
        max_env = os.environ.get("VLLM_STRIX_GPTQ_MAX_LAYER") or os.environ.get("VLLM_STRIX_DS41_GPTQ_MAX_LAYER", "")
        self.max_layer = int(max_env) if max_env else (_target_num_layers() - 1)
        self.first = 0
        self.H: dict[str, torch.Tensor] = {}
        self.layers: dict[str, tuple] = {}
        self.count = 0
        self.counter_key = None
        self.armed = False
        self._checked = 0.0
        self.rank = None

    def _rank(self):
        if self.rank is None:
            from vllm.distributed import get_tensor_model_parallel_rank

            self.rank = get_tensor_model_parallel_rank()
            os.makedirs(os.path.join(self.dir, f"r{self.rank}"), exist_ok=True)
        return self.rank

    def _is_armed(self):
        if not self.armed and _time.monotonic() - self._checked > 1.0:
            self._checked = _time.monotonic()
            self.armed = os.path.exists(os.path.join(self.dir, "ARM"))
        return self.armed

    def observe(self, layer, key: str, x: torch.Tensor, rows: tuple | None = None):
        if self.first > self.max_layer or x.shape[0] < 64 or x.shape[-1] % GROUP != 0 or torch.cuda.is_current_stream_capturing():
            return
        if not self._is_armed():
            return
        m = _LAYER_RE.search(key)
        if m is None:
            return
        li = int(m.group(1))
        if not (self.first <= li < self.first + self.per):
            return
        xf = x.reshape(-1, x.shape[-1]).float()
        h = self.H.get(key)
        if h is None:
            h = self.H[key] = torch.zeros((xf.shape[1], xf.shape[1]), dtype=torch.float32, device=x.device)
            self.layers[key] = (layer, rows)
        h.addmm_(xf.t(), xf)
        if self.counter_key is None:
            self.counter_key = key
        if key == self.counter_key:
            self.count += xf.shape[0]
            if self.count >= self.tokens:
                self._finish_pass()

    def _finish_pass(self):
        from vllm.logger import init_logger

        log = init_logger("vllm.strix.ds41")
        r = self._rank()
        t0 = _time.time()
        for key, h in self.H.items():
            layer, rows = self.layers[key]
            w_attr = getattr(layer, "strix_w_attr", "weight")
            w = getattr(layer, w_attr)
            s, bn, bk = layer.strix_s, layer.strix_bn, getattr(layer, "strix_bk", 32)
            sl = slice(0, w.shape[0]) if rows is None else slice(*rows)
            W = fp8_block_to_f32(w, s, bn, sl, bk=bk)
            w4, z4, s4 = gptq(W, h)
            torch.save({"w4": w4.cpu(), "z4": z4.cpu(), "s4": s4.cpu(), "rows": rows, "tokens": self.count},
                       os.path.join(self.dir, f"r{r}", f"{key}.pt"))
        log.info("strix ds41 gptq: layers %d-%d quantised (%d matrices, %d tokens) in %.1f s", self.first,
                 self.first + self.per - 1, len(self.H), self.count, _time.time() - t0)
        self.H.clear()
        self.layers.clear()
        torch.cuda.empty_cache()
        self.first += self.per
        self.count = 0
        self.counter_key = None
        if self.first > self.max_layer:
            open(os.path.join(self.dir, f"r{r}", "DONE"), "w").write(f"{_time.ctime()}\n")
            log.info("strix ds41 gptq: calibration DONE")
        else:
            open(os.path.join(self.dir, f"r{r}", "PROGRESS"), "w").write(f"{self.first}\n")


_CALIB = None


def calib():
    global _CALIB
    d = os.environ.get("VLLM_STRIX_GPTQ_CALIB", "") or os.environ.get("VLLM_STRIX_DS41_GPTQ_CALIB", "")
    if not d:
        return None
    if _CALIB is None:
        _CALIB = _Calib(d)
    return _CALIB


def load_gptq(prefix: str, rows: tuple | None = None):
    """DENSE4=gptq:<dir>: the saved INT4 tensors for this rank's layer (key = prefix, + #g<i> for wo_a groups)."""
    m = mode()
    if not m.startswith("gptq:"):
        return None
    from vllm.distributed import get_tensor_model_parallel_rank

    p = os.path.join(m[5:], f"r{get_tensor_model_parallel_rank()}", f"{prefix}.pt")
    if not os.path.exists(p):
        return None
    return torch.load(p, map_location="cuda")
