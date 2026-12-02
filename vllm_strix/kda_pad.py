# SPDX-License-Identifier: Apache-2.0
"""Anti-aliasing head padding for Triton FLA chunk_kda prefill on gfx1151.

On AMD Strix / Gorgon Halo (gfx1151), LPDDR5X / MALL channels alias strongly when
2D/4D token-major tensors have a row stride that is a multiple of 4 KiB (e.g.
H=32, K=128 -> stride 8,192 B in BF16 and 16,384 B in FP32).  Padding the head
dimension H -> H+1 for prefill chunks (T >= 128) breaks the 4 KiB stride alignment
across all 6 Triton KDA kernels (cumsum, scaled_dot_kkt, solve_tril, recompute_w_u,
fwd_h, fwd_o), delivering ~2.7-3.4x faster KDA prefill with bit-exact (~1e-8) outputs.
"""

from __future__ import annotations

import logging
import os
from functools import wraps

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)
_REGISTERED = False


def _should_pad(q: torch.Tensor, min_tokens: int) -> bool:
    if q.ndim != 4 or not q.is_cuda:
        return False
    _, T, H, K = q.shape
    if T < min_tokens:
        return False
    return (H * K * q.element_size()) % 4096 == 0


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_STRIX_KDA_PAD", "1") == "0":
        return
    try:
        from vllm.third_party.flash_linear_attention.ops import kda as kda_mod
    except ImportError:
        return

    min_tokens = int(os.environ.get("VLLM_STRIX_KDA_PAD_MIN_T", "128"))

    orig_chunk_kda_fwd = getattr(kda_mod, "chunk_kda_fwd", None)
    if orig_chunk_kda_fwd is not None and not getattr(orig_chunk_kda_fwd, "_strix_kda_pad", False):

        @wraps(orig_chunk_kda_fwd)
        def _padded_chunk_kda_fwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            scale: float,
            initial_state: torch.Tensor | None,
            output_final_state: bool,
            cu_seqlens: torch.Tensor | None = None,
            checkpoint_state: torch.Tensor | None = None,
            checkpoint_offsets: torch.Tensor | None = None,
        ):
            if not _should_pad(q, min_tokens):
                return orig_chunk_kda_fwd(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    cu_seqlens=cu_seqlens,
                    checkpoint_state=checkpoint_state,
                    checkpoint_offsets=checkpoint_offsets,
                )
            H = q.shape[2]
            qp = F.pad(q, (0, 0, 0, 1))
            kp = F.pad(k, (0, 0, 0, 1))
            vp = F.pad(v, (0, 0, 0, 1))
            gp = F.pad(g, (0, 0, 0, 1))
            bp = F.pad(beta, (0, 1))
            sp = F.pad(initial_state, (0, 0, 0, 0, 0, 1)) if initial_state is not None else None
            cp_pad = None
            if checkpoint_state is not None:
                # Shape: [num_seqs, H, V, K]
                cp_pad = torch.empty(
                    (checkpoint_state.shape[0], H + 1, checkpoint_state.shape[2], checkpoint_state.shape[3]),
                    dtype=checkpoint_state.dtype,
                    device=checkpoint_state.device,
                )
            o, final_state = orig_chunk_kda_fwd(
                q=qp,
                k=kp,
                v=vp,
                g=gp,
                beta=bp,
                scale=scale,
                initial_state=sp,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                checkpoint_state=cp_pad,
                checkpoint_offsets=checkpoint_offsets,
            )
            if checkpoint_state is not None and cp_pad is not None:
                checkpoint_state.copy_(cp_pad[:, :H, :, :])
            o_out = o[:, :, :H, :].contiguous()
            s_out = final_state[:, :H, :, :].contiguous() if final_state is not None else None
            return o_out, s_out

        _padded_chunk_kda_fwd._strix_kda_pad = True  # type: ignore[attr-defined]
        kda_mod.chunk_kda_fwd = _padded_chunk_kda_fwd
        logger.info(
            "vllm-strix: enabled gfx1151 KDA prefill anti-aliasing head pad (H->H+1 for 4KiB-aligned strides, T>=%d)",
            min_tokens,
        )

    orig_fused = getattr(kda_mod, "chunk_kda_with_fused_gate_fwd", None)
    if orig_fused is not None and not getattr(orig_fused, "_strix_kda_pad", False):

        @wraps(orig_fused)
        def _padded_chunk_kda_with_fused_gate_fwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            raw_g: torch.Tensor,
            beta: torch.Tensor,
            A_log: torch.Tensor,
            g_bias: torch.Tensor | None,
            scale: float,
            initial_state: torch.Tensor | None,
            output_final_state: bool,
            lower_bound: float | None = None,
            cu_seqlens: torch.Tensor | None = None,
        ):
            if not _should_pad(q, min_tokens):
                return orig_fused(
                    q=q,
                    k=k,
                    v=v,
                    raw_g=raw_g,
                    beta=beta,
                    A_log=A_log,
                    g_bias=g_bias,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    lower_bound=lower_bound,
                    cu_seqlens=cu_seqlens,
                )
            H = q.shape[2]
            qp = F.pad(q, (0, 0, 0, 1))
            kp = F.pad(k, (0, 0, 0, 1))
            vp = F.pad(v, (0, 0, 0, 1))
            gp = F.pad(raw_g, (0, 0, 0, 1))
            bp = F.pad(beta, (0, 1))
            ap = F.pad(A_log, (0, 1))
            gbp = None
            if g_bias is not None:
                if g_bias.ndim == 1:
                    gbp = F.pad(g_bias, (0, q.shape[3]))
                else:
                    gbp = F.pad(g_bias, (0, 0, 0, 1))
            sp = F.pad(initial_state, (0, 0, 0, 0, 0, 1)) if initial_state is not None else None
            o, final_state = orig_fused(
                q=qp,
                k=kp,
                v=vp,
                raw_g=gp,
                beta=bp,
                A_log=ap,
                g_bias=gbp,
                scale=scale,
                initial_state=sp,
                output_final_state=output_final_state,
                lower_bound=lower_bound,
                cu_seqlens=cu_seqlens,
            )
            o_out = o[:, :, :H, :].contiguous()
            s_out = final_state[:, :H, :, :].contiguous() if final_state is not None else None
            return o_out, s_out

        _padded_chunk_kda_with_fused_gate_fwd._strix_kda_pad = True  # type: ignore[attr-defined]
        kda_mod.chunk_kda_with_fused_gate_fwd = _padded_chunk_kda_with_fused_gate_fwd

    _REGISTERED = True
