# SPDX-License-Identifier: Apache-2.0
"""Prefill accelerators for Tencent HY4.1-Flash on ROCm / gfx1151.

1. Fused FlashCompressedIndexer ops (12 DSA layers):
   - `fast_fwht_quantize`: single Triton WMMA/H128 butterfly + exp2 scale + FP8 E4M3FN quant
     (replaces 7-iteration PyTorch stack/reshape loop; ~28x faster, exact scales).
   - `fast_expand_groups`: single Triton front-packed history+tail expansion
     (replaces double int64 cumsum + scatter on [T, 2048]; ~53x faster, bit-exact).
   - `fast_select_groups`: skip topk+sort when width <= budget; in-place mask otherwise (bit-exact).
2. Fast prefill iHC (42 layers, T >= 64):
   - Replaces per-token reload of the 384 KB hc_fn weight in triton_ihc with one rocBLAS BF16 GEMM
     + single-pass Triton channel reduction / RMSNorm (avoids double-reading y[T, 4, 3072]).
"""

from __future__ import annotations

import math
import os
from functools import wraps

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from vllm.logger import init_logger

logger = init_logger("vllm.strix.hy4_prefill")

_H128_CACHE: dict[torch.device, torch.Tensor] = {}
_HC_W_BF16_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def _get_h128_bf16(device: torch.device) -> torch.Tensor:
    h = _H128_CACHE.get(device)
    if h is None:
        mat = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(7):
            mat = torch.cat([torch.cat([mat, mat], dim=1), torch.cat([mat, -mat], dim=1)], dim=0)
        h = mat.to(dtype=torch.bfloat16, device=device).contiguous()
        _H128_CACHE[device] = h
    return h


def _get_hc_w_bf16(weight: torch.Tensor) -> torch.Tensor:
    key = (weight.data_ptr(), weight.shape[0], weight.shape[1])
    w_bf = _HC_W_BF16_CACHE.get(key)
    if w_bf is None or w_bf.device != weight.device:
        w_bf = weight.to(torch.bfloat16).contiguous()
        _HC_W_BF16_CACHE[key] = w_bf
    return w_bf


# ---------------------------------------------------------------------------
# 1. Fused FlashCompressedIndexer ops
# ---------------------------------------------------------------------------

@triton.jit
def _fwht_quantize_128_kernel(
    X_ptr,
    H_ptr,
    Q_ptr,
    S_ptr,
    num_rows,
    stride_x,
    stride_q,
    INV_SQRT_128: tl.constexpr,
    INV_FP8_MAX: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < num_rows
    cols = tl.arange(0, 128)

    x = tl.load(X_ptr + rows[:, None].to(tl.int64) * stride_x + cols[None, :], mask=rmask[:, None], other=0.0).to(
        tl.bfloat16
    )
    h = tl.load(H_ptr + cols[:, None] * 128 + cols[None, :])
    y = tl.dot(x, h, out_dtype=tl.float32) * INV_SQRT_128

    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(amax * INV_FP8_MAX)))
    inv_scale = 1.0 / scale
    q = tl.clamp(y * inv_scale[:, None], -FP8_MAX, FP8_MAX).to(Q_ptr.dtype.element_ty)

    tl.store(Q_ptr + rows[:, None].to(tl.int64) * stride_q + cols[None, :], q, mask=rmask[:, None])
    tl.store(S_ptr + rows, scale, mask=rmask)


def fast_fwht_quantize(vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if vectors.ndim != 2 or vectors.shape[1] != 128:
        raise ValueError("IndexPool quantization requires [rows, 128] vectors")
    num_rows = vectors.shape[0]
    quant = torch.empty((num_rows, 128), dtype=torch.float8_e4m3fn, device=vectors.device)
    scale = torch.empty((num_rows,), dtype=torch.float32, device=vectors.device)
    if num_rows == 0:
        return quant, scale
    x_c = vectors if vectors.stride(1) == 1 else vectors.contiguous()
    h128 = _get_h128_bf16(vectors.device)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    bm = 32 if num_rows < 256 else 64
    grid = (triton.cdiv(num_rows, bm),)
    _fwht_quantize_128_kernel[grid](
        x_c,
        h128,
        quant,
        scale,
        num_rows,
        x_c.stride(0),
        quant.stride(0),
        INV_SQRT_128=1.0 / math.sqrt(128.0),
        INV_FP8_MAX=1.0 / fp8_max,
        FP8_MAX=fp8_max,
        BM=bm,
        num_warps=4,
        num_stages=2,
    )
    return quant, scale


@triton.jit
def _expand_groups_kernel(
    GIDS_ptr,
    POS_ptr,
    ACT_ptr,
    OUT_ptr,
    stride_g,
    stride_o,
    BUDGET: tl.constexpr,
    RATIO: tl.constexpr,
    OUT_W: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_O: tl.constexpr,
    HAS_ACTIVE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pos = tl.load(POS_ptr + row).to(tl.int32)
    live = pos >= 0
    if HAS_ACTIVE:
        live = live & (tl.load(ACT_ptr + row) != 0)
    upper = tl.where(live, pos // RATIO, 0)

    b_offs = tl.arange(0, BLOCK_B)
    b_mask = b_offs < BUDGET
    gids = tl.load(GIDS_ptr + row * stride_g + b_offs, mask=b_mask, other=-1).to(tl.int32)
    valid_g = live & b_mask & (gids >= 0) & (gids < upper)
    n_valid = tl.sum(valid_g.to(tl.int32))
    n_hist = n_valid * RATIO
    n_tail = tl.where(live, (pos - upper * RATIO) + 1, 0)
    n_tot = n_hist + n_tail

    for c0 in tl.static_range(0, OUT_W, BLOCK_O):
        c = c0 + tl.arange(0, BLOCK_O)
        cmask = c < OUT_W
        in_hist = c < n_hist
        in_tail = (c >= n_hist) & (c < n_tot)
        g_idx = tl.where(in_hist, c // RATIO, 0)
        rem = c - g_idx * RATIO
        gid = tl.load(GIDS_ptr + row * stride_g + g_idx, mask=in_hist & cmask, other=-1).to(tl.int32)
        h_val = gid * RATIO + rem
        t_val = upper * RATIO + (c - n_hist)
        val = tl.where(in_hist, h_val, tl.where(in_tail, t_val, -1))
        tl.store(OUT_ptr + row * stride_o + c, val, mask=cmask)


def fast_expand_groups(
    group_ids: torch.Tensor,
    positions: torch.Tensor,
    ratio: int,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    T, budget = group_ids.shape
    out_w = (budget + 1) * ratio
    out = torch.empty((T, out_w), dtype=torch.int32, device=group_ids.device)
    if T == 0:
        return out
    g_c = group_ids if group_ids.stride(1) == 1 else group_ids.contiguous()
    p_c = positions.contiguous()
    has_active = active is not None
    a_c = active.contiguous() if has_active else p_c
    block_b = triton.next_power_of_2(max(1, budget))
    block_o = 512 if out_w >= 512 else triton.next_power_of_2(max(1, out_w))
    _expand_groups_kernel[(T,)](
        g_c,
        p_c,
        a_c,
        out,
        g_c.stride(0),
        out.stride(0),
        BUDGET=budget,
        RATIO=ratio,
        OUT_W=out_w,
        BLOCK_B=block_b,
        BLOCK_O=block_o,
        HAS_ACTIVE=has_active,
        num_warps=4,
    )
    return out


@triton.jit
def _iota_groups_kernel(
    UPPER_ptr,
    OUT_ptr,
    stride_o,
    BUDGET: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    u = tl.load(UPPER_ptr + row).to(tl.int32)
    cols = tl.arange(0, BLOCK_B)
    mask = cols < BUDGET
    val = tl.where(cols < u, cols, -1).to(tl.int32)
    tl.store(OUT_ptr + row * stride_o + cols, val, mask=mask)


@triton.jit
def _mask_logits_inplace_kernel(
    LOGITS_ptr,
    UPPER_ptr,
    stride_l,
    W,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = cols < W
    u = tl.load(UPPER_ptr + row).to(tl.int32)
    oob = mask & (cols >= u)
    tl.store(LOGITS_ptr + row * stride_l + cols, float("-inf"), mask=oob)


def fast_select_groups(logits: torch.Tensor, upper: torch.Tensor, budget: int) -> torch.Tensor:
    T, W = logits.shape
    if T == 0:
        return torch.empty((0, budget), dtype=torch.int32, device=logits.device)
    if W <= budget:
        out = torch.empty((T, budget), dtype=torch.int32, device=logits.device)
        _iota_groups_kernel[(T,)](
            upper.contiguous(),
            out,
            out.stride(0),
            BUDGET=budget,
            BLOCK_B=triton.next_power_of_2(max(1, budget)),
            num_warps=4,
        )
        return out
    if logits.is_contiguous():
        block_w = 512
        _mask_logits_inplace_kernel[(T, triton.cdiv(W, block_w))](
            logits,
            upper.contiguous(),
            logits.stride(0),
            W,
            BLOCK_W=block_w,
            num_warps=4,
        )
        scores = logits
    else:
        columns = torch.arange(W, device=logits.device)
        scores = logits.masked_fill(columns[None] >= upper[:, None], -torch.inf)
    count = min(budget, W)
    values, indices = scores.topk(count, dim=-1)
    sentinel = torch.iinfo(torch.int32).max
    indices = torch.where(values != -torch.inf, indices, sentinel).int()
    indices = indices.sort(dim=-1).values
    indices.masked_fill_(indices == sentinel, -1)
    if count < budget:
        return F.pad(indices, (0, budget - count), value=-1)
    return indices


# ---------------------------------------------------------------------------
# 2. Fast prefill iHC (T >= 64): rocBLAS BF16 GEMM + single-pass Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _ihc_post_sumsq_kernel(
    X_ptr,
    RES_ptr,
    APOST_ptr,
    Y_ptr,
    SUMSQ_ptr,
    HIDDEN_SIZE: tl.constexpr,
    HC_MULT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    dmask = d < HIDDEN_SIZE
    x = tl.load(X_ptr + tok * HIDDEN_SIZE + d, mask=dmask, other=0.0).to(tl.float32)
    y_row = Y_ptr + tok * (HC_MULT * HIDDEN_SIZE)
    r_row = RES_ptr + tok * (HC_MULT * HIDDEN_SIZE)
    ss = tl.zeros((), dtype=tl.float32)
    for c in tl.static_range(HC_MULT):
        g = tl.load(APOST_ptr + tok * HC_MULT + c).to(tl.float32)
        res = tl.load(r_row + c * HIDDEN_SIZE + d, mask=dmask, other=0.0).to(tl.float32)
        y = (g * x + res).to(Y_ptr.dtype.element_ty)
        tl.store(y_row + c * HIDDEN_SIZE + d, y, mask=dmask)
        yf = y.to(tl.float32)
        ss += tl.sum(tl.where(dmask, yf * yf, 0.0), axis=0)
    tl.store(SUMSQ_ptr + tok, ss)


@triton.jit
def _ihc_pre_apply_4ch_kernel(
    Y_ptr,
    MIX_ptr,
    SUMSQ_ptr,
    SCALE_ptr,
    BASE_ptr,
    NORM_ptr,
    OUT_ptr,
    POST_ptr,
    HIDDEN_SIZE: tl.constexpr,
    K_TOTAL: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAGNITUDE: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    DO_RMS_NORM: tl.constexpr,
    COMPUTE_SUMSQ: tl.constexpr,
):
    """Single-read specialized hc_mult=4 kernel (keeps c0..c3 in bf16 registers when COMPUTE_SUMSQ)."""
    tok = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    dmask = d < HIDDEN_SIZE
    y_row = Y_ptr + tok * K_TOTAL

    c0 = tl.load(y_row + 0 * HIDDEN_SIZE + d, mask=dmask, other=0.0)
    c1 = tl.load(y_row + 1 * HIDDEN_SIZE + d, mask=dmask, other=0.0)
    c2 = tl.load(y_row + 2 * HIDDEN_SIZE + d, mask=dmask, other=0.0)
    c3 = tl.load(y_row + 3 * HIDDEN_SIZE + d, mask=dmask, other=0.0)

    if COMPUTE_SUMSQ:
        f0 = c0.to(tl.float32)
        f1 = c1.to(tl.float32)
        f2 = c2.to(tl.float32)
        f3 = c3.to(tl.float32)
        ss = tl.sum(tl.where(dmask, f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3, 0.0), axis=0)
    else:
        ss = tl.load(SUMSQ_ptr + tok)

    rr = tl.rsqrt(ss / K_TOTAL + NORM_EPS)
    pre_s = tl.load(SCALE_ptr)
    post_s = tl.load(SCALE_ptr + 1)
    mix_row = MIX_ptr + tok * 8

    p0 = tl.sigmoid(tl.load(mix_row + 0) * rr * pre_s + tl.load(BASE_ptr + 0)) + HC_EPS
    p1 = tl.sigmoid(tl.load(mix_row + 1) * rr * pre_s + tl.load(BASE_ptr + 1)) + HC_EPS
    p2 = tl.sigmoid(tl.load(mix_row + 2) * rr * pre_s + tl.load(BASE_ptr + 2)) + HC_EPS
    p3 = tl.sigmoid(tl.load(mix_row + 3) * rr * pre_s + tl.load(BASE_ptr + 3)) + HC_EPS

    hc_idx = tl.arange(0, 4)
    post_mix = tl.load(mix_row + 4 + hc_idx)
    post_base = tl.load(BASE_ptr + 4 + hc_idx)
    post = MAGNITUDE * tl.sigmoid(post_mix * rr * post_s + post_base) + HC_EPS
    tl.store(POST_ptr + tok * 4 + hc_idx, post)

    acc = p0 * c0.to(tl.float32) + p1 * c1.to(tl.float32) + p2 * c2.to(tl.float32) + p3 * c3.to(tl.float32)
    out_dt = OUT_ptr.dtype.element_ty
    if DO_RMS_NORM:
        acc = acc.to(out_dt).to(tl.float32)
        oss = tl.sum(tl.where(dmask, acc * acc, 0.0), axis=0)
        orr = tl.rsqrt(oss / HIDDEN_SIZE + NORM_EPS)
        nw = tl.load(NORM_ptr + d, mask=dmask, other=0.0).to(tl.float32)
        tl.store(OUT_ptr + tok * HIDDEN_SIZE + d, (acc * orr * nw).to(out_dt), mask=dmask)
    else:
        tl.store(OUT_ptr + tok * HIDDEN_SIZE + d, acc.to(out_dt), mask=dmask)


def fast_ihc_pre_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    T, hc_mult, H = x.shape
    k_total = hc_mult * H
    w_bf = _get_hc_w_bf16(weight)
    out = torch.empty((T, H), dtype=x.dtype, device=x.device)
    post = torch.empty((T, hc_mult), dtype=torch.float32, device=x.device)
    sc = scale.contiguous()
    bs = base.contiguous()
    block_d = triton.next_power_of_2(H)
    chunk_t = 1024 if T > 1024 else T
    for r0 in range(0, T, chunk_t):
        r1 = min(T, r0 + chunk_t)
        nt = r1 - r0
        xc = x[r0:r1]
        mixes = F.linear(xc.view(nt, k_total), w_bf).float().contiguous()
        _ihc_pre_apply_4ch_kernel[(nt,)](
            xc,
            mixes,
            post[r0:r1],
            sc,
            bs,
            out[r0:r1],
            out[r0:r1],
            post[r0:r1],
            HIDDEN_SIZE=H,
            K_TOTAL=k_total,
            BLOCK_D=block_d,
            MAGNITUDE=magnitude,
            NORM_EPS=norm_eps,
            HC_EPS=hc_eps,
            DO_RMS_NORM=False,
            COMPUTE_SUMSQ=True,
            num_warps=8,
        )
    return out, post


def fast_ihc_post_pre_rms_norm_prefill(
    x: torch.Tensor,
    residual: torch.Tensor,
    attn_post: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_weight: torch.Tensor,
    magnitude: float,
    hc_eps: float,
    norm_eps: float,
    inplace_res: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MALL-tiled (1024 tok = 24 MB < 32 MB L2) iHC post + GEMM + pre + RMSNorm (1.45x, bit-exact)."""
    x = x.contiguous()
    residual = residual.contiguous()
    attn_post = attn_post.contiguous()
    T, H = x.shape
    hc_mult = residual.shape[1]
    k_total = hc_mult * H
    y = residual if inplace_res else torch.empty_like(residual)
    out = torch.empty((T, H), dtype=x.dtype, device=x.device)
    post = torch.empty((T, hc_mult), dtype=torch.float32, device=x.device)
    w_bf = _get_hc_w_bf16(weight)
    sc = scale.contiguous()
    bs = base.contiguous()
    nwc = norm_weight.contiguous()
    block_d = triton.next_power_of_2(H)
    chunk_t = 1024 if T > 1024 else T
    sumsq = torch.empty((chunk_t,), dtype=torch.float32, device=x.device)
    for r0 in range(0, T, chunk_t):
        r1 = min(T, r0 + chunk_t)
        nt = r1 - r0
        yc = y[r0:r1]
        ssc = sumsq[:nt]
        _ihc_post_sumsq_kernel[(nt,)](
            x[r0:r1],
            residual[r0:r1],
            attn_post[r0:r1],
            yc,
            ssc,
            HIDDEN_SIZE=H,
            HC_MULT=hc_mult,
            BLOCK_D=block_d,
            num_warps=8,
        )
        mixes = F.linear(yc.view(nt, k_total), w_bf).float().contiguous()
        _ihc_pre_apply_4ch_kernel[(nt,)](
            yc,
            mixes,
            ssc,
            sc,
            bs,
            nwc,
            out[r0:r1],
            post[r0:r1],
            HIDDEN_SIZE=H,
            K_TOTAL=k_total,
            BLOCK_D=block_d,
            MAGNITUDE=magnitude,
            NORM_EPS=norm_eps,
            HC_EPS=hc_eps,
            DO_RMS_NORM=True,
            COMPUTE_SUMSQ=False,
            num_warps=8,
        )
    return out, post, y


# ---------------------------------------------------------------------------
# 3. Direct zero-spill HIP WMMA MHA prefill for SWA (30L) + short DSA (<=2K)
# ---------------------------------------------------------------------------

def _patch_hy4_swa_mha_prefill() -> None:
    if os.environ.get("VLLM_STRIX_HY4_SWA_MHA", "1") == "0":
        return
    try:
        from vllm.forward_context import get_forward_context
        from vllm.models.hy_v4_flash.amd.attention import HYV4FlashAttention
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
        from vllm_strix import _C
    except Exception as e:
        logger.debug("vllm_strix: SWA MHA prefill patch skipped (%s)", e)
        return

    if getattr(HYV4FlashAttention._indexer_and_attn, "_strix_swa_mha", False):
        return
    orig_ia = HYV4FlashAttention._indexer_and_attn

    @wraps(orig_ia)
    def _indexer_and_attn_swa_mha(self, hidden_states, q_c, positions, q, kv_c_normed, k_pe, out):
        T = q.shape[0]
        if (
            T >= 64
            and not torch.cuda.is_current_stream_capturing()
            and self.qk_nope_head_dim == 192
            and self.qk_rope_head_dim == 64
            and self.v_head_dim == 256
            and q.dtype == torch.bfloat16
            and kv_c_normed.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and not getattr(self, "skip_topk", False)
            and getattr(self, "topk_snapshot", None) is None
        ):
            fc = get_forward_context()
            am = fc.attn_metadata
            meta = am.get(self.mla_attn.layer_name) if isinstance(am, dict) else None
            if (
                meta is not None
                and meta.num_decodes == 0
                and meta.num_prefills > 0
                and meta.num_actual_tokens == T
                and getattr(meta, "query_start_loc", None) is not None
                and getattr(meta, "seq_lens", None) is not None
            ):
                is_swa = bool(self.is_window_layer)
                req_info = getattr(meta, "_strix_mha_req_info", None)
                if req_info is None:
                    n_reqs = int(meta.num_reqs)
                    req_info = (
                        meta.query_start_loc[: n_reqs + 1].tolist(),
                        meta.seq_lens[:n_reqs].tolist(),
                    )
                    meta._strix_mha_req_info = req_info
                q_starts, seq_lens = req_info
                if is_swa:
                    window = int(self.config.sliding_window)
                    eligible = window > 0
                else:
                    # DSA: exact causal MHA ONLY when every request's total seq_len fits strictly
                    # within topk budget (never trust meta.prefill_max_seq_len == 0!).
                    # Must still run self.indexer below to populate IndexPool cache!
                    window = 0
                    max_slen = max(seq_lens) if seq_lens else 0
                    topk_budget = int(getattr(meta, "topk_tokens", 0))
                    eligible = 0 < max_slen <= topk_budget
                if eligible:
                    if not is_swa and self.indexer is not None and self.is_sparse:
                        self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)

                    # Populate paged MLA KV cache so future chunks & decode tokens read exact KV.
                    mla = self.mla_attn
                    kv_cache = mla.kv_cache
                    if isinstance(kv_cache, (list, tuple)):
                        kv_cache = kv_cache[fc.virtual_engine]
                    slot_mapping = fc.slot_mapping
                    layer_slot_mapping = (
                        slot_mapping.get(mla.layer_name) if isinstance(slot_mapping, dict) else slot_mapping
                    )
                    mla.prepare_kv_cache_update(meta)
                    if mla.kv_sharing_target_layer_name is None:
                        mla.update_kv_cache(
                            kv_c_normed,
                            k_pe,
                            kv_cache,
                            layer_slot_mapping,
                            meta,
                            mla.kv_cache_dtype,
                            mla._k_scale,
                        )

                    kv_rows, block_stride_rows = flat_kv_row_view(kv_cache, meta.block_size)
                    block_size = int(meta.block_size)
                    H = int(self.num_local_heads)
                    scale = float(self.scaling)
                    sinks = self.learnable_sink_param
                    sinks_ptr = sinks.data_ptr() if sinks is not None else 0
                    stream = torch.cuda.current_stream(q.device).cuda_stream
                    q_c3 = q if q.is_contiguous() else q.contiguous()
                    out_v = out.view(T, H, 256)

                    for r, slen in enumerate(seq_lens):
                        q0 = int(q_starts[r])
                        q1 = int(q_starts[r + 1])
                        qlen = q1 - q0
                        if qlen <= 0:
                            continue
                        ctx = int(slen) - qlen
                        eff_ctx = min(ctx, window - 1) if (window > 0 and ctx > 0) else max(0, ctx)
                        if eff_ctx > 0:
                            pos = torch.arange(ctx - eff_ctx, ctx, device=q.device, dtype=torch.int64)
                            blk_ids = meta.block_table[r].index_select(0, pos // block_size).to(torch.int64)
                            slots = blk_ids * block_stride_rows + (pos % block_size)
                            ctx_kv = kv_rows.index_select(0, slots)
                            kv_c_src = torch.cat((ctx_kv[:, :512], kv_c_normed[q0:q1]), dim=0)
                            k_pe_src = torch.cat(
                                (ctx_kv[:, 512:], k_pe[q0:q1].reshape(qlen, 64)), dim=0
                            ).contiguous()
                        else:
                            kv_c_src = kv_c_normed[q0:q1]
                            k_pe_src = k_pe[q0:q1].reshape(qlen, 64).contiguous()
                        klen = eff_ctx + qlen
                        kv_b = self.kv_b_proj(kv_c_src)[0].view(klen, H, 448).contiguous()
                        qr = q_c3[q0:q1]
                        outr = out_v[q0:q1]
                        _C.mla_mha_prefill_256_bf16(
                            qr.data_ptr(), qr.stride(0), qr.stride(1),
                            kv_b.data_ptr(), kv_b.stride(0), kv_b.stride(1),
                            k_pe_src.data_ptr(), k_pe_src.stride(0),
                            sinks_ptr,
                            outr.data_ptr(), outr.stride(0), outr.stride(1),
                            qlen, klen, H, eff_ctx, window, scale, stream,
                        )
                    return
        return orig_ia(self, hidden_states, q_c, positions, q, kv_c_normed, k_pe, out)

    _indexer_and_attn_swa_mha._strix_swa_mha = True  # type: ignore[attr-defined]
    HYV4FlashAttention._indexer_and_attn = _indexer_and_attn_swa_mha
    logger.info("vllm_strix: enabled direct HIP WMMA MHA prefill for HY4.1 SWA (30L) + short DSA (<=2K)")


# ---------------------------------------------------------------------------
# 4. Cross-layer iHC fusion (37 non-Engram transitions, prefill + decode)
# ---------------------------------------------------------------------------

def _patch_hy4_cross_layer_ihc() -> None:
    if os.environ.get("VLLM_STRIX_HY4_CROSS_IHC", "1") == "0":
        return
    try:
        from vllm.models.hy_v4.amd import triton_ihc as tihc
        from vllm.models.hy_v4.common.mrope import set_token_rope
        from vllm.models.hy_v4_flash.amd.model import HYV4FlashModel
    except Exception as e:
        logger.debug("vllm_strix: cross-layer iHC patch skipped (%s)", e)
        return

    if getattr(HYV4FlashModel.forward, "_strix_cross_ihc", False):
        return
    orig_fwd = HYV4FlashModel.forward

    @wraps(orig_fwd)
    def _fused_model_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.engram_hash is None or not getattr(self, "enable_ihc", False):
            return orig_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, lookback_token_ids)
        hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        if input_ids is None:
            raise ValueError("Flash Engram requires original input token IDs")
        for rotary_emb in self.rotary_embs:
            set_token_rope(rotary_emb, positions, hidden)
        hashes = input_ids.new_empty(
            (
                len(self.config.engram_layer_ids),
                input_ids.numel(),
                self.engram_hash.offsets.shape[1],
            ),
            dtype=torch.int32,
        )
        self.engram_hash.prepare_hashes_with_output(
            input_ids,
            lookback_token_ids,
            self.layers[0].self_attn.mla_attn.layer_name,
            hashes,
        )
        hash_indices = {
            layer_id - 1: index for index, layer_id in enumerate(self.config.engram_layer_ids)
        }
        pending = None  # (mlp_out, residual, post_gates, prev_layer)
        for index, layer in enumerate(self.layers):
            if index in hash_indices:
                if pending is not None:
                    p_out, p_res, p_post, p_layer = pending
                    hidden = p_layer.hc_mlp_layer.post(p_out, p_res, p_post)
                    pending = None
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                hidden = layer.engram_layer(hidden, hashes[hash_indices[index]])

            if (
                pending is not None
                and layer.enable_ihc
                and tihc.triton_ihc_supported(pending[0])
                and pending[3].hc_mlp_layer.hc_post.hpc_op is None
                and layer.hc_attn_layer.hc_pre.hpc_op is None
            ):
                p_out, p_res, p_post, _ = pending
                if (
                    p_out.shape[0] >= 64
                    and p_res.shape[1] == 4
                    and p_out.dtype == torch.bfloat16
                    and p_out.shape[1] <= 4096
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    hidden_states, post_gates, residual = fast_ihc_post_pre_rms_norm_prefill(
                        p_out,
                        p_res,
                        p_post,
                        layer.hc_attn_layer.hc_pre.hc_fn.weight,
                        layer.hc_attn_layer.hc_pre.hc_scale,
                        layer.hc_attn_layer.hc_pre.hc_base,
                        layer.input_layernorm.weight,
                        layer.hc_attn_layer.hc_pre.magnitude,
                        layer.hc_attn_layer.hc_pre.hc_eps,
                        layer.hc_attn_layer.hc_pre.layernorm_epsilon,
                        inplace_res=True,
                    )
                else:
                    hidden_states, post_gates, residual = tihc.triton_ihc_post_pre_rms_norm(
                        p_out,
                        p_res,
                        p_post,
                        layer.hc_attn_layer.hc_pre.hc_fn.weight,
                        layer.hc_attn_layer.hc_pre.hc_scale,
                        layer.hc_attn_layer.hc_pre.hc_base,
                        layer.input_layernorm.weight,
                        layer.hc_attn_layer.hc_pre.magnitude,
                        layer.hc_attn_layer.hc_pre.hc_eps,
                        layer.hc_attn_layer.hc_pre.layernorm_epsilon,
                    )
                pending = None
            else:
                if pending is not None:
                    p_out, p_res, p_post, p_layer = pending
                    hidden = p_layer.hc_mlp_layer.post(p_out, p_res, p_post)
                    pending = None
                if not layer.enable_ihc:
                    hidden, _ = layer(positions, hidden, None)
                    continue
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                hidden_states, post_gates, residual = layer.hc_attn_layer.pre(hidden)
                hidden_states = layer.input_layernorm(hidden_states)

            attention_output = layer.self_attn(positions=positions, hidden_states=hidden_states)
            if (
                tihc.triton_ihc_supported(attention_output)
                and layer.hc_attn_layer.hc_post.hpc_op is None
                and layer.hc_mlp_layer.hc_pre.hpc_op is None
            ):
                if (
                    attention_output.shape[0] >= 64
                    and residual.shape[1] == 4
                    and attention_output.dtype == torch.bfloat16
                    and attention_output.shape[1] <= 4096
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    hidden_states, post_gates, residual = fast_ihc_post_pre_rms_norm_prefill(
                        attention_output,
                        residual,
                        post_gates,
                        layer.hc_mlp_layer.hc_pre.hc_fn.weight,
                        layer.hc_mlp_layer.hc_pre.hc_scale,
                        layer.hc_mlp_layer.hc_pre.hc_base,
                        layer.post_attention_layernorm.weight,
                        layer.hc_mlp_layer.hc_pre.magnitude,
                        layer.hc_mlp_layer.hc_pre.hc_eps,
                        layer.hc_mlp_layer.hc_pre.layernorm_epsilon,
                        inplace_res=True,
                    )
                else:
                    hidden_states, post_gates, residual = tihc.triton_ihc_post_pre_rms_norm(
                        attention_output,
                        residual,
                        post_gates,
                        layer.hc_mlp_layer.hc_pre.hc_fn.weight,
                        layer.hc_mlp_layer.hc_pre.hc_scale,
                        layer.hc_mlp_layer.hc_pre.hc_base,
                        layer.post_attention_layernorm.weight,
                        layer.hc_mlp_layer.hc_pre.magnitude,
                        layer.hc_mlp_layer.hc_pre.hc_eps,
                        layer.hc_mlp_layer.hc_pre.layernorm_epsilon,
                    )
            else:
                h_mid = layer.hc_attn_layer.post(attention_output, residual, post_gates)
                h_mid = layer.hc_mlp_layer.prepare_input(h_mid)
                hidden_states, post_gates, residual = layer.hc_mlp_layer.pre(h_mid)
                hidden_states = layer.post_attention_layernorm(hidden_states)

            mlp_out = layer.mlp(hidden_states)
            pending = (mlp_out, residual, post_gates, layer)

        if pending is not None:
            p_out, p_res, p_post, p_layer = pending
            hidden = p_layer.hc_mlp_layer.post(p_out, p_res, p_post)
        return self.norm(self.hc_head(hidden))

    _fused_model_forward._strix_cross_ihc = True  # type: ignore[attr-defined]
    HYV4FlashModel.forward = _fused_model_forward
    logger.info("vllm_strix: enabled cross-layer iHC fusion on HYV4FlashModel (37 non-Engram transitions)")


# ---------------------------------------------------------------------------
# 5. MoE prefill 4-chunk shared_experts + routed_up + USB4 AR overlap pipeline
# ---------------------------------------------------------------------------

_MOE_SCRATCH: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}


def _dequant_linear_bf16(
    mod: torch.nn.Module, slot: str, dtype: torch.dtype, use_shared_w8_scratch: bool = False
) -> torch.Tensor | None:
    from vllm_strix import _C
    from vllm_strix import ops as strix_ops

    if hasattr(mod, "strix_w") and hasattr(mod, "strix_s"):
        w = mod.strix_w.view(torch.uint8)
        fmt, smode, bn, bk = 1, 1, 1, 1
        scale = mod.strix_s
    elif hasattr(mod, "strix_s") and hasattr(mod, "strix_bn") and hasattr(mod, "strix_bk"):
        w_attr = getattr(mod, "strix_w_attr", "weight")
        w = getattr(mod, w_attr, None)
        if w is None:
            return None
        fmt, smode, bn, bk = 0, 2, int(mod.strix_bn), int(mod.strix_bk)
        scale = mod.strix_s
    else:
        w = getattr(mod, "weight", None)
        if w is not None and w.ndim == 2 and w.dtype == dtype:
            return w
        return None

    N, K = w.shape
    stream = torch.cuda.current_stream(w.device).cuda_stream
    if use_shared_w8_scratch:
        wd = strix_ops._get_w8_scratch(N, K, dtype, w.device)
    else:
        key = (slot, stream, dtype)
        buf = _MOE_SCRATCH.get(key)
        need = N * K
        if buf is None or buf.device != w.device or buf.numel() < need:
            buf = torch.empty(need, dtype=dtype, device=w.device)
            _MOE_SCRATCH[key] = buf
        wd = buf[:need].view(N, K)
    _C.w8_dequant(
        w.data_ptr(), fmt, scale.data_ptr(), smode, bn, bk,
        wd.data_ptr(), N, K, dtype == torch.bfloat16, stream, w.stride(0),
    )
    return wd


def _patch_hy4_attn_gate_o_pipe() -> None:
    """Chunk in-place sigmoid_gate_mul + o_proj + USB4 AR (8x on SWA -> 16 MB MALL-hot, 1/8 tail)."""
    if os.environ.get("VLLM_STRIX_HY4_ATTN_PIPE", "1") == "0":
        return
    try:
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.kernels.triton.fused_sigmoid_gate_mul import (
            _fused_sigmoid_gate_mul_kernel,
            fused_sigmoid_gate_mul,
        )
        from vllm.models.hy_v4.common.mrope import fused_mrope_norm, rope_into
        from vllm.models.hy_v4_flash.amd.attention import HYV4FlashAttention
        from vllm_strix import ops as strix_ops
    except Exception as e:
        logger.debug("vllm_strix: HY4 attn gate+o_proj pipe skipped (%s)", e)
        return

    if getattr(HYV4FlashAttention.forward, "_strix_attn_pipe", False):
        return
    orig_attn_fwd = HYV4FlashAttention.forward

    @wraps(orig_attn_fwd)
    def _piped_attn_forward(self, positions, hidden_states, llama_4_scaling=None):
        M = hidden_states.shape[0]
        if (
            M < strix_ops._PIPE_MIN_M
            or strix_ops._PIPE_CHUNKS < 2
            or getattr(self.o_proj, "tp_size", 1) != 2
            or not getattr(self.o_proj, "reduce_results", False)
            or getattr(self.o_proj, "bias", None) is not None
            or torch.cuda.is_current_stream_capturing()
        ):
            return orig_attn_fwd(self, positions, hidden_states, llama_4_scaling=llama_4_scaling)

        tp = get_tp_group()
        comm = getattr(tp, "device_communicator", None)
        ch = getattr(comm, "_usb4", None)
        dt = strix_ops._PIPE_DTYPES.get(hidden_states.dtype)
        if ch is None or dt is None:
            return orig_attn_fwd(self, positions, hidden_states, llama_4_scaling=llama_4_scaling)

        q_c = self.q_a_proj(hidden_states)[0]
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        q_shape = (-1, self.num_local_heads, self.qk_head_dim)
        if positions.ndim == 2:
            q_c, kv_c, k_pe, rope_pos, cos_sin = fused_mrope_norm(
                self.rotary_emb,
                positions,
                q_c,
                kv,
                self.q_a_layernorm,
                self.kv_a_layernorm,
            )
            q = self.q_b_proj(q_c)[0].reshape(q_shape)
            q_pe = q[..., self.qk_nope_head_dim :]
            rope_into(rope_pos, q_pe, cos_sin, q_pe)
        else:
            q_c = self.q_a_layernorm(q_c)
            q = self.q_b_proj(q_c)[0].reshape(q_shape)
            kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
            kv_c = self.kv_a_layernorm(kv_c)
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions,
                q[..., self.qk_nope_head_dim :],
                k_pe.unsqueeze(1),
            )
        if llama_4_scaling is not None:
            q *= llama_4_scaling
        D = self.num_local_heads * self.v_head_dim
        out = torch.empty((M, D), dtype=hidden_states.dtype, device=hidden_states.device)
        self._indexer_and_attn(hidden_states, q_c, positions, q, kv_c, k_pe, out)

        g = self.linear_gate(hidden_states)[0]
        w_o = _dequant_linear_bf16(self.o_proj, "o", hidden_states.dtype, use_shared_w8_scratch=True)
        if (
            w_o is not None
            and out.is_contiguous()
            and g.is_contiguous()
            and out.shape == g.shape
            and out.dtype == g.dtype
        ):
            cur = torch.cuda.current_stream(hidden_states.device)
            if strix_ops._PIPE_COMM_STREAM is None:
                strix_ops._PIPE_COMM_STREAM = torch.cuda.Stream(device=hidden_states.device)
            cstream = strix_ops._PIPE_COMM_STREAM
            prev = getattr(comm, "_last_stream", None)
            if prev is not None and prev.cuda_stream != cur.cuda_stream:
                cur.wait_stream(prev)

            chunks = 8 if (D > 4096 and M >= 4096) else strix_ops._PIPE_CHUNKS
            step = (M + chunks - 1) // chunks
            blk = 2048 if D > 4096 else (1024 if D > 1024 else triton.next_power_of_2(D))
            nw = 8 if D > 4096 else 4
            N = w_o.shape[0]
            res = torch.empty((M, N), dtype=hidden_states.dtype, device=hidden_states.device)
            res.record_stream(cstream)
            keep_alive: list[torch.Tensor] = []
            for c in range(chunks):
                r0 = c * step
                if r0 >= M:
                    break
                r1 = min(M, r0 + step)
                ac = out[r0:r1]
                gc = g[r0:r1]
                _fused_sigmoid_gate_mul_kernel[(r1 - r0, triton.cdiv(D, blk))](
                    ac,
                    gc,
                    gc,
                    ac,
                    D,
                    ac.stride(0),
                    gc.stride(0),
                    gc.stride(0),
                    BLOCK=blk,
                    QUANT_FP8=False,
                    num_warps=nw,
                )
                yc = F.linear(gc, w_o)
                ev = torch.cuda.Event()
                ev.record(cur)
                cstream.wait_event(ev)
                yc.record_stream(cstream)
                keep_alive.append(yc)
                ch.all_reduce(res[r0:r1].data_ptr(), yc.data_ptr(), yc.numel(), dt, cstream.cuda_stream, True)
            cur.wait_stream(cstream)
            comm._last_stream = cur
            return self.post_proj_norm(res) if self.post_proj_norm is not None else res

        out = fused_sigmoid_gate_mul(out, g)
        out = self.o_proj(out)[0]
        return self.post_proj_norm(out) if self.post_proj_norm is not None else out

    _piped_attn_forward._strix_attn_pipe = True  # type: ignore[attr-defined]
    HYV4FlashAttention.forward = _piped_attn_forward
    logger.info("vllm_strix: enabled MALL-tiled in-place sigmoid_gate_mul + o_proj + USB4 AR pipeline (8x SWA / 4x DSA)")


def _patch_hy4_moe_prefill_pipe() -> None:
    if os.environ.get("VLLM_STRIX_HY4_MOE_PIPE", "1") == "0":
        return
    try:
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.models.hy_v4_flash.amd.moe import HYV4FlashMoE
        from vllm_strix import ops as strix_ops
    except Exception as e:
        logger.debug("vllm_strix: MoE prefill AR pipe patch skipped (%s)", e)
        return

    if getattr(HYV4FlashMoE.forward, "_strix_moe_pipe", False):
        return
    orig_moe_fwd = HYV4FlashMoE.forward

    @wraps(orig_moe_fwd)
    def _piped_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, orig_shape[-1])
        M = x.shape[0]
        if (
            M >= strix_ops._PIPE_MIN_M
            and strix_ops._PIPE_CHUNKS >= 2
            and self.tp_size == 2
            and not torch.cuda.is_current_stream_capturing()
            and self.shared_experts is not None
            and self.routed_expert_up_proj is not None
            and self.routed_expert_down_proj is not None
            and getattr(self.routed_expert_up_proj, "bias", None) is None
            and getattr(self.shared_experts.down_proj, "bias", None) is None
            and not self.experts.routed_experts.quant_method.is_monolithic
            and not self.experts._fused_output_is_reduced
        ):
            tp = get_tp_group()
            comm = getattr(tp, "device_communicator", None)
            ch = getattr(comm, "_usb4", None)
            dt = strix_ops._PIPE_DTYPES.get(x.dtype)
            if ch is not None and dt is not None:
                w_up = _dequant_linear_bf16(self.routed_expert_up_proj, "up", x.dtype)
                w_gu = _dequant_linear_bf16(self.shared_experts.gate_up_proj, "gu", x.dtype)
                w_dn = _dequant_linear_bf16(self.shared_experts.down_proj, "dn", x.dtype)
                if w_up is not None and w_gu is not None and w_dn is not None:
                    runner = self.experts
                    router_logits, _ = self.gate(x)
                    routed_x, _ = self.routed_expert_down_proj(x)
                    topk_weights, topk_ids = runner.router.select_experts(
                        hidden_states=routed_x,
                        router_logits=router_logits,
                        topk_indices_dtype=runner._quant_method.topk_indices_dtype,
                    )
                    fused_out = runner.routed_experts.forward_modular(
                        x=routed_x,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        shared_experts=None,
                        shared_experts_input=None,
                    )
                    _, fused_out = runner._maybe_apply_routed_scale_to_output(None, fused_out)

                    cur = torch.cuda.current_stream(x.device)
                    if strix_ops._PIPE_COMM_STREAM is None:
                        strix_ops._PIPE_COMM_STREAM = torch.cuda.Stream(device=x.device)
                    cstream = strix_ops._PIPE_COMM_STREAM
                    prev = getattr(comm, "_last_stream", None)
                    if prev is not None and prev.cuda_stream != cur.cuda_stream:
                        cur.wait_stream(prev)

                    N = w_up.shape[0]
                    w_up_t = w_up.t()
                    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
                    out.record_stream(cstream)
                    chunks = strix_ops._PIPE_CHUNKS
                    step = (M + chunks - 1) // chunks
                    keep_alive: list[torch.Tensor] = []
                    act_fn = self.shared_experts.act_fn
                    for c in range(chunks):
                        r0 = c * step
                        if r0 >= M:
                            break
                        r1 = min(M, r0 + step)
                        gu_c = F.linear(x[r0:r1], w_gu)
                        sh_act = act_fn(gu_c)
                        yc = F.linear(sh_act, w_dn)
                        yc.addmm_(fused_out[r0:r1], w_up_t)
                        ev = torch.cuda.Event()
                        ev.record(cur)
                        cstream.wait_event(ev)
                        yc.record_stream(cstream)
                        keep_alive.append(yc)
                        ch.all_reduce(
                            out[r0:r1].data_ptr(), yc.data_ptr(), yc.numel(), dt, cstream.cuda_stream, True
                        )
                    cur.wait_stream(cstream)
                    comm._last_stream = cur
                    res = out.view(orig_shape)
                    return self.combine_output_norm(res) if self.combine_output_norm is not None else res
        return orig_moe_fwd(self, hidden_states)

    _piped_moe_forward._strix_moe_pipe = True  # type: ignore[attr-defined]
    HYV4FlashMoE.forward = _piped_moe_forward
    logger.info("vllm_strix: enabled 4-chunk HYV4FlashMoE prefill shared+up+USB4 AR pipeline")


def _patch_hy4_compressed_indexer_fused() -> None:
    """Fuse FlashCompressedIndexer prefill scoring into next_n=64 tiles per request (2.3-2.5x faster at 48K-192K, bit-exact).

    Upstream passes `quant_q[:, None]` (`B=tokens, next_n=1`), reloading the entire compressed FP8
    K-cache once per query token. Tiling contiguous same-request tokens into `next_n=64` lets
    `strix::indexer_logits` load each K-cache block once per 64 queries (`diff = 0.0`), and skips
    scoring completely when `width <= group_budget` (<=2K) while still populating IndexPool caches.
    """
    if os.environ.get("VLLM_STRIX_HY4_IDX_FUSE", "1") == "0":
        return
    try:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context
        from vllm.models.hy_v4_flash.amd import compressed_indexer as ci
        from vllm.models.hy_v4_flash.amd.indexpool_ops import (
            INDEX_DIM,
            gated_pool,
            rotate_indexer,
            write_pool,
        )
        from vllm.models.hy_v4_flash.amd.indexpool_prepare import prepare_groups, write_tails
        from vllm.models.hy_v4_flash.common.indexpool_cache import POOL_PAGE_SIZE, IndexPoolMetadata
        from vllm.utils.math_utils import cdiv, next_power_of_2
    except Exception as e:
        logger.debug("vllm_strix: FlashCompressedIndexer fused scoring patch skipped (%s)", e)
        return

    cls = ci.FlashCompressedIndexer
    if getattr(cls.forward, "_strix_idx_fused", False):
        return
    orig_fwd = cls.forward

    @wraps(orig_fwd)
    def _fused_indexer_forward(self, hidden_states, q_c, positions, rope=None):
        if hidden_states.shape[0] < 16 or torch.cuda.is_current_stream_capturing():
            return orig_fwd(self, hidden_states, q_c, positions, rope=rope)
        fc = get_forward_context()
        metadata = fc.attn_metadata
        if not isinstance(metadata, dict) or fc.cudagraph_runtime_mode == CUDAGraphMode.FULL:
            return orig_fwd(self, hidden_states, q_c, positions, rope=rope)
        km = metadata.get(self.k_cache.prefix)
        tm = metadata.get(self.tail_cache.prefix)
        if not isinstance(km, IndexPoolMetadata) or not isinstance(tm, IndexPoolMetadata):
            return orig_fwd(self, hidden_states, q_c, positions, rope=rope)
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        output.fill_(-1)
        tokens = km.num_actual_tokens
        if tokens == 0 or km.seq_lens.numel() == 0:
            return output

        # Populate IndexPool K-cache and tail-cache identically to upstream.
        keys = self.token_key_norm(self.token_key_projection(hidden_states)[0]).bfloat16()
        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        (
            raw,
            group_positions,
            group_owner,
            groups,
            group_live,
            owner,
            logical,
            upper,
            live,
        ) = prepare_groups(
            keys,
            positions,
            tail,
            tm.block_table,
            km.query_start_loc,
            km.seq_lens,
            tokens,
            self.ratio,
        )
        if raw.shape[0]:
            values = self.key_value_projection(raw.float())
            gates = self.key_gate_projection(raw.float())
            pooled = gated_pool(
                values, gates, self.intra_group_ape, self.key_norm.weight, self.eps
            ).bfloat16()
            quant, scales = fast_fwht_quantize(
                rotate_indexer(
                    pooled,
                    group_positions,
                    self.rope_dim,
                    self.rope_parameters,
                    self.rope_inverse,
                )
            )
            write_pool(cache, km.block_table, group_owner, groups, group_live, quant, scales)
        write_tails(keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens)

        width = max(
            POOL_PAGE_SIZE,
            cdiv(km.max_seq_len, self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE,
        )
        # Fast path: when all history groups fit in group_budget (<=2K ctx), scoring is unnecessary.
        if width <= self.group_budget:
            recalled = fast_select_groups(
                hidden_states.new_empty((tokens, width), dtype=torch.float32), upper, self.group_budget
            )
            output[:tokens].copy_(fast_expand_groups(recalled, logical, self.ratio, active=live))
            return output

        query = self.query_projection(q_c)[0][:tokens].reshape(tokens, self.num_heads, INDEX_DIM)
        query = rotate_indexer(
            query,
            positions[..., :tokens],
            self.rope_dim,
            self.rope_parameters,
            self.rope_inverse,
        )
        quant_q, scales_q = fast_fwht_quantize(query.reshape(-1, INDEX_DIM).bfloat16())
        heads = max(16, next_power_of_2(self.num_heads))
        quant_q = quant_q.reshape(tokens, self.num_heads, INDEX_DIM)
        weights = self.head_weight_projection(hidden_states)[0][:tokens].float()
        weights = weights * (self.num_heads**-0.5 * INDEX_DIM**-0.5)
        weights = weights * scales_q.reshape(tokens, self.num_heads)
        if heads != self.num_heads:
            quant_q = torch.cat(
                (quant_q, quant_q.new_zeros(tokens, heads - self.num_heads, INDEX_DIM)), 1
            )
            weights = torch.cat((weights, weights.new_zeros(tokens, heads - self.num_heads)), 1)

        if self.logits_budget < width:
            raise ValueError("IndexPool logits budget cannot hold a single scoring row")
        chunk = max(1, self.logits_budget // width)
        cache_u2 = cache.unsqueeze(2)
        score_fn = ci.rocm_fp8_paged_mqa_logits
        bt = km.block_table
        num_reqs = bt.shape[0]
        tile = 64

        def _score_span(s0: int, s1: int, req_id: int) -> None:
            n = s1 - s0
            if n <= 0:
                return
            bt_row = bt[req_id : req_id + 1]
            n_full = n // tile
            if n_full > 0:
                c = n_full * tile
                q_t = quant_q[s0 : s0 + c].reshape(n_full, tile, heads, INDEX_DIM).contiguous()
                w_t = weights[s0 : s0 + c].contiguous()
                b_t = upper[s0 : s0 + c]
                len_t = b_t.clamp_min(1).int().reshape(n_full, tile).contiguous()
                bt_t = bt_row.expand(n_full, -1).contiguous()
                logits = score_fn(q_t, cache_u2, w_t, len_t, bt_t, None, width, cache_layout="NORMAL")
                recalled = fast_select_groups(logits, b_t, self.group_budget)
                output[s0 : s0 + c].copy_(
                    fast_expand_groups(recalled, logical[s0 : s0 + c], self.ratio, active=live[s0 : s0 + c])
                )
                s0 += c
                n -= c
            if n > 0:
                q_t = quant_q[s0:s1].reshape(1, n, heads, INDEX_DIM).contiguous()
                w_t = weights[s0:s1].contiguous()
                b_t = upper[s0:s1]
                len_t = b_t.clamp_min(1).int().reshape(1, n).contiguous()
                bt_t = bt_row.contiguous()
                logits = score_fn(q_t, cache_u2, w_t, len_t, bt_t, None, width, cache_layout="NORMAL")
                recalled = fast_select_groups(logits, b_t, self.group_budget)
                output[s0:s1].copy_(
                    fast_expand_groups(recalled, logical[s0:s1], self.ratio, active=live[s0:s1])
                )

        for begin in range(0, tokens, chunk):
            end = min(tokens, begin + chunk)
            if num_reqs == 1:
                _score_span(begin, end, 0)
            else:
                owners = owner[begin:end].tolist()
                r0 = 0
                cur_req = owners[0]
                for i in range(1, len(owners)):
                    if owners[i] != cur_req:
                        _score_span(begin + r0, begin + i, cur_req)
                        r0 = i
                        cur_req = owners[i]
                _score_span(begin + r0, end, cur_req)
        return output

    _fused_indexer_forward._strix_idx_fused = True  # type: ignore[attr-defined]
    cls.forward = _fused_indexer_forward
    logger.info("vllm_strix: enabled fused next_n=64 FlashCompressedIndexer prefill scoring (2.3-2.5x faster >=48K)")


# ---------------------------------------------------------------------------
# Registration hook (called from vllm_strix.hy4flash.register)
# ---------------------------------------------------------------------------

def patch_hy4_prefill() -> None:
    if os.environ.get("VLLM_STRIX_HY4_PREFILL_OPT", "1") == "0":
        return

    # 1) Patch FlashCompressedIndexer ops (fwht_quantize, expand_groups, select_groups)
    try:
        from vllm.models.hy_v4_flash.amd import compressed_indexer as ci
        from vllm.models.hy_v4_flash.amd import indexpool_ops as iops

        if not getattr(iops, "_strix_fast_idx", False):
            iops.fwht_quantize = fast_fwht_quantize
            iops.expand_groups = fast_expand_groups
            iops.select_groups = fast_select_groups
            ci.fwht_quantize = fast_fwht_quantize
            ci.expand_groups = fast_expand_groups
            ci.select_groups = fast_select_groups
            iops._strix_fast_idx = True  # type: ignore[attr-defined]
            logger.info("vllm_strix: enabled fused Triton FlashCompressedIndexer ops (fwht/select/expand)")
    except Exception as e:
        logger.debug("vllm_strix: FlashCompressedIndexer patch skipped (%s)", e)

    # 2) Patch triton_ihc prefill (T >= 64, hc_mult == 4, eager only)
    try:
        from vllm.models.hy_v4.amd import hc as hy4_hc
        from vllm.models.hy_v4.amd import model as hy4_model
        from vllm.models.hy_v4.amd import triton_ihc as tihc

        if not getattr(tihc, "_strix_fast_ihc", False):
            orig_pre = tihc.triton_ihc_pre
            orig_post_pre = tihc.triton_ihc_post_pre_rms_norm
            min_t = int(os.environ.get("VLLM_STRIX_IHC_GEMM_MIN_T", "64"))

            @wraps(orig_pre)
            def _fast_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps):
                if (
                    x.shape[0] >= min_t
                    and x.shape[1] == 4
                    and x.dtype == torch.bfloat16
                    and x.shape[2] <= 4096
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    return fast_ihc_pre_prefill(x, weight, scale, base, magnitude, hc_eps, norm_eps)
                return orig_pre(x, weight, scale, base, magnitude, hc_eps, norm_eps)

            @wraps(orig_post_pre)
            def _fast_post_pre(x, residual, attn_post, weight, scale, base, norm_weight, magnitude, hc_eps, norm_eps):
                if (
                    x.shape[0] >= min_t
                    and residual.shape[1] == 4
                    and x.dtype == torch.bfloat16
                    and x.shape[1] <= 4096
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    return fast_ihc_post_pre_rms_norm_prefill(
                        x, residual, attn_post, weight, scale, base, norm_weight, magnitude, hc_eps, norm_eps
                    )
                return orig_post_pre(
                    x, residual, attn_post, weight, scale, base, norm_weight, magnitude, hc_eps, norm_eps
                )

            tihc.triton_ihc_pre = _fast_pre
            tihc.triton_ihc_post_pre_rms_norm = _fast_post_pre
            hy4_hc.triton_ihc_pre = _fast_pre
            hy4_model.triton_ihc_post_pre_rms_norm = _fast_post_pre
            tihc._strix_fast_ihc = True  # type: ignore[attr-defined]
            logger.info("vllm_strix: enabled single-read GEMM-backed prefill iHC (T >= %d)", min_t)
    except Exception as e:
        logger.debug("vllm_strix: iHC prefill patch skipped (%s)", e)

    # 3) Direct zero-spill HIP WMMA MHA prefill for SWA (30L) + short DSA (<=2K)
    _patch_hy4_swa_mha_prefill()
    # 4) Cross-layer iHC fusion (37 non-Engram layer transitions)
    _patch_hy4_cross_layer_ihc()
    # 5) Attention prefill in-place sigmoid_gate_mul + o_proj + USB4 AR pipeline (42 layers)
    _patch_hy4_attn_gate_o_pipe()
    # 6) MoE prefill 4-chunk shared_experts + routed_up + USB4 AR pipeline
    _patch_hy4_moe_prefill_pipe()
    # 7) Fused next_n=64 FlashCompressedIndexer prefill scoring (2.3-2.5x faster >=48K)
    _patch_hy4_compressed_indexer_fused()
