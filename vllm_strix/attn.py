# SPDX-License-Identifier: Apache-2.0
"""WMMA prefill attention (csrc/kernels/attn_prefill.hip) for the ROCM_ATTN and
ROCM_SEGMENTED_ATTN backends.

ROCM_ATTN: replaces vllm.v1.attention.ops.chunked_prefill_paged_decode.context_attention_fwd.
ROCM_SEGMENTED_ATTN (opt-in, VLLM_STRIX_ATTN_SEG=1): wraps segmented_attention; single-sequence
prefill steps (max_query_len >= SEG_MIN_Q) go to the WMMA kernel. Off by default: segmented's own
kernel measured faster (ctx 5000 + 2048: 7.2 vs 10.4 ms).
Both only in the common case (f16/bf16, head_dim 128, cache block 16, GQA group dividing 16,
causal, no ALiBi / sliding window / sinks / softcap / FP8); everything else goes to vLLM."""

from __future__ import annotations

import os

import torch

_orig = None
_orig_seg = None
SEG_MIN_Q = int(os.environ.get("VLLM_STRIX_ATTN_SEG_MIN_Q", "16"))


def _supported(q, k_cache, v_cache, kv_cache_dtype, alibi_slopes, sliding_window, sinks, fp8_out_scale,
               interleaved_v_pack_factor, causal, skip_decode) -> bool:
    if alibi_slopes is not None or sinks is not None or fp8_out_scale is not None or not causal:
        return False
    if sliding_window is not None and sliding_window > 0:
        return False
    if interleaved_v_pack_factor or not skip_decode:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16) or k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        return False
    if str(kv_cache_dtype) not in ("auto", "float16", "bfloat16", "half"):
        return False
    if q.dim() != 3 or q.shape[2] != 128 or q.stride(2) != 1:
        return False
    if k_cache.dim() != 5 or v_cache.dim() != 4:
        return False
    x = k_cache.shape[4]
    if k_cache.shape[3] != 16 or v_cache.shape[3] != 16 or x * k_cache.element_size() != 16:
        return False
    if k_cache.stride(4) != 1 or k_cache.stride(3) != x or k_cache.stride(2) != 16 * x:
        return False
    if v_cache.stride(3) != 1 or v_cache.stride(2) != 16:
        return False
    hq, hkv = q.shape[1], k_cache.shape[1]
    return hq % hkv == 0 and 16 % (hq // hkv) == 0


def context_attention_fwd(q, k, v, o, kv_cache_dtype, k_cache, v_cache, b_loc, b_start_loc, b_seq_len, max_seq_len,
                          max_input_len, k_scale, v_scale, alibi_slopes=None, sliding_window=None, sm_scale=None,
                          skip_decode=False, fp8_out_scale=None, sinks=None, interleaved_v_pack_factor=0, causal=True,
                          **kw):
    if kw or not _supported(q, k_cache, v_cache, kv_cache_dtype, alibi_slopes, sliding_window, sinks, fp8_out_scale,
                            interleaved_v_pack_factor, causal, skip_decode):
        return _orig(q, k, v, o, kv_cache_dtype, k_cache, v_cache, b_loc, b_start_loc, b_seq_len, max_seq_len,
                     max_input_len, k_scale, v_scale, alibi_slopes=alibi_slopes, sliding_window=sliding_window,
                     sm_scale=sm_scale, skip_decode=skip_decode, fp8_out_scale=fp8_out_scale, sinks=sinks,
                     interleaved_v_pack_factor=interleaved_v_pack_factor, causal=causal, **kw)
    from vllm_strix import _C

    if sm_scale is None:
        sm_scale = 1.0 / (q.shape[2] ** 0.5)
    i32 = lambda t: (t if t.dtype == torch.int32 else t.to(torch.int32)).contiguous()  # noqa: E731
    bt, qs, sl = i32(b_loc), i32(b_start_loc), i32(b_seq_len)
    _C.attn_prefill(q.data_ptr(), q.stride(0), q.stride(1), k_cache.data_ptr(), v_cache.data_ptr(), k_cache.stride(0),
                    k_cache.stride(1), v_cache.stride(0), v_cache.stride(1), bt.data_ptr(), bt.stride(0), qs.data_ptr(),
                    sl.data_ptr(), o.data_ptr(), o.stride(0), o.stride(1), q.shape[1], k_cache.shape[1], 128, 16,
                    sl.numel(), int(max_input_len), float(sm_scale), q.dtype == torch.bfloat16,
                    torch.cuda.current_stream().cuda_stream)


def segmented_attention(query, key, value, output, kv_cache_dtype, key_cache, value_cache, block_table,
                        query_start_loc, seq_lens, max_seq_len, max_query_len, k_scale, v_scale, sm_scale, *,
                        sliding_window=-1, output_scale=None, sinks=None, causal=True, softcap=0.0, workspace=None,
                        use_tuned_config=True):
    """key_cache / value_cache: token-major [blocks, 16, Hkv, 128]."""
    if (max_query_len >= SEG_MIN_Q and seq_lens.numel() == 1 and causal is True and sinks is None
            and output_scale is None and not softcap and (sliding_window is None or sliding_window < 0)
            and query.dtype in (torch.float16, torch.bfloat16) and key_cache.dtype == query.dtype
            and value_cache.dtype == query.dtype and output.dtype == query.dtype and query.dim() == 3
            and query.shape[2] == 128 and query.stride(2) == 1 and output.stride(2) == 1
            and key_cache.dim() == 4 and value_cache.dim() == 4 and key_cache.shape[1] == 16
            and value_cache.shape[1] == 16 and key_cache.shape[3] == 128 and key_cache.stride(3) == 1
            and value_cache.stride(3) == 1 and query.shape[1] % key_cache.shape[2] == 0
            and 16 % (query.shape[1] // key_cache.shape[2]) == 0
            and block_table.dtype == torch.int32 and query_start_loc.dtype == torch.int32
            and seq_lens.dtype == torch.int32):
        from vllm_strix import _C

        _C.attn_prefill(query.data_ptr(), query.stride(0), query.stride(1), key_cache.data_ptr(),
                        value_cache.data_ptr(), key_cache.stride(0), key_cache.stride(2), value_cache.stride(0),
                        value_cache.stride(2), block_table.data_ptr(), block_table.stride(0),
                        query_start_loc.data_ptr(), seq_lens.data_ptr(), output.data_ptr(), output.stride(0),
                        output.stride(1), query.shape[1], key_cache.shape[2], 128, 16, 1, int(max_query_len),
                        float(sm_scale), query.dtype == torch.bfloat16, torch.cuda.current_stream().cuda_stream,
                        1, key_cache.stride(1), value_cache.stride(1))
        return
    _orig_seg(query, key, value, output, kv_cache_dtype, key_cache, value_cache, block_table, query_start_loc,
              seq_lens, max_seq_len, max_query_len, k_scale, v_scale, sm_scale, sliding_window=sliding_window,
              output_scale=output_scale, sinks=sinks, causal=causal, softcap=softcap, workspace=workspace,
              use_tuned_config=use_tuned_config)


def register() -> None:
    global _orig
    if os.environ.get("VLLM_STRIX_ATTN", "1") == "0":
        return
    import vllm.v1.attention.ops.chunked_prefill_paged_decode as cppd

    if cppd.context_attention_fwd is not context_attention_fwd:
        _orig = cppd.context_attention_fwd
        cppd.context_attention_fwd = context_attention_fwd
    global _orig_seg
    if os.environ.get("VLLM_STRIX_ATTN_SEG", "0") != "1":
        return
    try:
        import vllm.v1.attention.backends.rocm_segmented_attn as rsa
    except ImportError:
        return
    if rsa.segmented_attention is not segmented_attention:
        _orig_seg = rsa.segmented_attention
        rsa.segmented_attention = segmented_attention
