# SPDX-License-Identifier: Apache-2.0
"""Pure-torch (CPU) stand-ins for the TileLang kernels that DeepSeek's reference model.py imports
(`from kernel import ...`). Semantics follow the reference kernel.py of DeepSeek-V4.1-Flash-1017:
block-wise FP8 activation quant with power-of-2 (UE8M0) scales, E2M1 quant with E8M0/E4M3 scales,
FP8 x FP8 and FP8 x FP4 block-scaled GEMMs, sparse attention with sinks, and the HC Sinkhorn split.
Nothing here is copied from that file; it is a re-implementation for use as a numerical reference.

DS41_REF_ACTQ=0 ("exact" mode) skips the activation FP8 quantization in front of the GEMMs (weights stay
exactly as stored), which is what the gfx1151 kernels compute; in-place quant-dequant used by the model
to emulate its caches is always applied.
"""
import os

import torch

ACTQ = os.environ.get("DS41_REF_ACTQ", "1") == "1"
FP8_MAX = 448.0
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _pow2_ceil(v: torch.Tensor) -> torch.Tensor:
    """2^ceil(log2(v)) for positive fp32 v, by exponent/mantissa bits like the reference kernel."""
    bits = v.float().contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return torch.ldexp(torch.ones_like(v, dtype=torch.float32), e)


def _blocks(x, bs):
    return x.float().unflatten(-1, (-1, bs))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    xb = _blocks(x, block_size)
    amax = xb.abs().amax(-1).clamp_min(1e-4)
    s = _pow2_ceil(amax / FP8_MAX) if scale_fmt is not None else amax / FP8_MAX
    q = (xb / s.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * s.unsqueeze(-1)).flatten(-2).to(x.dtype))
        return x
    if not ACTQ:  # exact mode: hand the GEMM the unquantized activation
        return x, None
    return q.flatten(-2), s.to(scale_dtype)


def _e2m1_round(a: torch.Tensor) -> torch.Tensor:
    """Round |a| (already clamped to [0, 6]) to the E2M1 grid, ties to the even code."""
    code = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int()
            + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int())
    return E2M1[code]


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace, "the reference model only uses in-place FP4 quant"
    xb = _blocks(x, block_size)
    amax = xb.abs().amax(-1)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp_min(6 * 2.0 ** -9) / 6.0).to(torch.float8_e4m3fn).float()
    else:
        s = _pow2_ceil(amax.clamp_min(6 * 2.0 ** -126) / 6.0)
    v = (xb / s.unsqueeze(-1)).clamp(-6.0, 6.0)
    q = torch.sign(v) * _e2m1_round(v.abs())
    x.copy_((q * s.unsqueeze(-1)).flatten(-2).to(x.dtype))
    return x


def _deq_act(a, a_s, K):
    if a_s is None:
        return a.float().reshape(-1, K)
    bs = K // a_s.shape[-1]
    return (_blocks(a.reshape(-1, K), bs) * a_s.float().reshape(-1, K // bs, 1)).flatten(-2)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    K = a.size(-1)
    N = b.size(0)
    w = b.float().unflatten(0, (-1, block_size)).unflatten(-1, (-1, block_size))
    w = (w * b_s.float()[:, None, :, None]).flatten(2, 3).flatten(0, 1)[:N]
    c = _deq_act(a, a_s, K) @ w.t()
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], N)


def dequant_fp4(b, b_s):
    """[N, K/2] float4_e2m1fn_x2 (low nibble = even element) + [N, K/32] E8M0 -> fp32 [N, K]."""
    u = b.view(torch.uint8)
    codes = torch.stack([u & 0xF, u >> 4], -1).flatten(-2).long()
    v = E2M1[codes & 7] * (1 - 2 * (codes >> 3)).float()
    return (v.unflatten(-1, (-1, 32)) * b_s.float().unsqueeze(-1)).flatten(-2)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    K = a.size(-1)
    c = _deq_act(a, a_s, K) @ dequant_fp4(b, b_s).t()
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], b.size(0))


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """q [b,s,h,d], kv [b,n,d], topk_idxs [b,s,k] (-1 = none) -> [b,s,h,d]; sink joins the denominator."""
    b, s, h, d = q.shape
    idx = topk_idxs.long()
    valid = idx >= 0
    g = torch.gather(kv.float().unsqueeze(1).expand(b, s, -1, d), 2,
                     idx.clamp_min(0).unsqueeze(-1).expand(-1, -1, -1, d))  # [b,s,k,d]
    sc = torch.einsum("bshd,bskd->bshk", q.float(), g) * softmax_scale
    sc = sc.masked_fill(~valid.unsqueeze(2), float("-inf"))
    m = sc.amax(-1, keepdim=True).clamp_min(-1e30)
    p = torch.exp(sc - m)
    den = p.sum(-1, keepdim=True) + torch.exp(attn_sink.float().view(1, 1, h, 1) - m)
    o = torch.einsum("bshk,bskd->bshd", p.to(torch.bfloat16).float(), g) / den
    return o.to(q.dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    m = mixes.float()
    sc, base = hc_scale.float(), hc_base.float()
    pre = torch.sigmoid(m[..., :hc] * sc[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * sc[1] + base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * sc[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, -1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
