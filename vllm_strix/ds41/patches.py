# SPDX-License-Identifier: Apache-2.0
"""Small fixes to vLLM 0.34's DeepSeek-V4.1 ROCm path on gfx1151 (RDNA 3.5).

1. Decode inverse RoPE. On architectures other than gfx942/gfx950, vLLM's sparse MLA decode runs an
   untuned Triton kernel that returns before the fused inverse-RoPE epilogue, yet
   rocm_sparse_attn_decode still reports every decode row as rotated, so the 64 RoPE dims of each
   decode token's attention output reach wo_a unrotated (wrong output, also in DSpark drafts). The
   wrapper drops the fused-RoPE request there; the caller's standalone pass then covers those rows.

2. Indexer gate. SparseAttnIndexer.forward_hip raises unless aiter is enabled for CDNA, RDNA-aiter
   is enabled, or the GPU is gfx950, although the op it would call (rocm_aiter_sparse_attn_indexer:
   local Triton/C++ insert, MQA logits with a torch fallback, _C top-k) is registered on gfx1151.
   The patched method calls that op directly (same arguments as vLLM's forward_hip).
"""
from __future__ import annotations

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.strix.ds41")


def patch_decode_inv_rope() -> None:
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if getattr(ops, "_ON_GFX942", False) or getattr(ops, "_ON_GFX950", False):
        return
    orig = ops.rocm_sparse_attn_decode
    if getattr(orig, "_strix", False):
        return

    def rocm_sparse_attn_decode(*args, **kwargs):
        if kwargs.get("output_mxfp8") is None:
            kwargs["inv_rope_positions"] = None
            kwargs["inv_rope_cos_sin_cache"] = None
        return orig(*args, **kwargs)

    rocm_sparse_attn_decode._strix = True
    ops.rocm_sparse_attn_decode = rocm_sparse_attn_decode
    import importlib

    for mod in ("vllm.models.deepseek_v41.amd.rocm", "vllm.models.deepseek_v4.amd.rocm"):
        try:
            m = importlib.import_module(mod)
        except Exception as e:
            logger.debug("strix ds41: %s not patched (%s)", mod, e)
            continue
        if getattr(m, "rocm_sparse_attn_decode", None) is orig:
            m.rocm_sparse_attn_decode = rocm_sparse_attn_decode


def patch_indexer() -> None:
    from vllm.model_executor.layers import sparse_attn_indexer as sai
    from vllm.platforms.rocm import on_gfx950

    if on_gfx950() or getattr(sai.SparseAttnIndexer.forward_hip, "_strix", False):
        return
    from vllm.utils.torch_utils import _encode_layer_name

    import os

    stub = os.environ.get("VLLM_STRIX_DS41_INDEXER_STUB", "0") == "1"  # speed experiments only: no compressed keys

    def forward_hip(self, hidden_states, q_quant, k, weights):
        if stub:
            self.topk_indices_buffer[: hidden_states.shape[0]].fill_(-1)
            return self.topk_indices_buffer
        assert not self.use_fp4_cache, "strix ds41: FP4 indexer cache not supported"
        assert isinstance(q_quant, torch.Tensor)
        return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
            hidden_states, _encode_layer_name(self.k_cache.prefix), self.k_cache.kv_cache, q_quant, k, weights,
            self.quant_block_size, self.scale_fmt, self.topk_tokens, self.head_dim, self.max_model_len,
            self.max_total_seq_len, self.topk_indices_buffer, skip_k_cache_insert=self.skip_k_cache_insert,
            compress_ratio=self.compress_ratio, candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size, candidate_write=self.candidate_write)

    forward_hip._strix = True
    sai.SparseAttnIndexer.forward_hip = forward_hip


def patch_indexer_logits() -> None:
    """Paged FP8 MQA logits for the indexer's decode/verify path on gfx1151 (strix::indexer_logits): replaces
    vLLM's torch fallback, which syncs with the host per sequence and breaks CUDA-graph capture."""
    import os

    if os.environ.get("VLLM_STRIX_DS41_INDEXER", "1") != "1":
        return
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if getattr(ops, "_ON_GFX942", False) or getattr(ops, "_ON_GFX950", False):
        return
    orig = ops.rocm_fp8_paged_mqa_logits
    if getattr(orig, "_strix", False):
        return
    import vllm_strix.ops  # noqa: F401

    _CHECK = os.environ.get("VLLM_STRIX_DS41_INDEXER_CHECK", "0") == "1"

    def rocm_fp8_paged_mqa_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, schedule_metadata,
                                  max_model_len, *, compress_ratio=1, **layout_kw):
        # vLLM > 0.34 passes cache_layout ("NORMAL" = block-flat rows, else the shuffled 16x16 layout)
        cache_layout = layout_kw.get("cache_layout")
        if ops._indexer_k_is_c4a_block_flat(compress_ratio) or q_fp8.shape[-1] > 128 or q_fp8.shape[2] > 64:
            return orig(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, schedule_metadata, max_model_len,
                        compress_ratio=compress_ratio, **layout_kw)
        shuffled = (cache_layout != "NORMAL") if cache_layout is not None else ops.indexer_k_cache_is_shuffled(
            kv_cache_fp8.shape[1])
        out = torch.ops.strix.indexer_logits(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                                             max_model_len, shuffled)
        if _CHECK and not torch.cuda.is_current_stream_capturing():  # debug: compare with vLLM's reference
            ref = ops.fp8_paged_mqa_logits_torch(q_fp8, kv_cache_fp8, weights, context_lens, block_tables,
                                                 max_model_len, shuffled=shuffled)
            fin = torch.isfinite(ref)
            mism = int((fin != torch.isfinite(out)).sum())
            d = float((out[fin] - ref[fin]).abs().max()) if bool(fin.any()) else 0.0
            k = min(512, int(fin.sum(-1).min()))
            ov = 1.0
            if k > 0:
                a, b = out.topk(k, -1).indices.sort(-1).values, ref.topk(k, -1).indices.sort(-1).values
                ov = float((a == b).float().mean())
            logger.warning("strix ds41 indexer check: rows=%d next_n=%d ctx=%s max|diff|=%.3g mask_mismatch=%d "
                           "top%d_overlap=%.4f", out.shape[0], q_fp8.shape[1], context_lens.flatten()[:4].tolist(),
                           d, mism, k, ov)
        return out

    rocm_fp8_paged_mqa_logits._strix = True
    ops.rocm_fp8_paged_mqa_logits = rocm_fp8_paged_mqa_logits

    # Prefill indexer logits: vLLM's torch fallback materializes [H, M, N] fp32 (28+ GiB at 12K ctx,
    # 136+ GiB at 64K ctx), which OOM-kills amd-halo on long prompts. Tile over (N, M) so peak
    # scratch stays <= 64 MiB at any context length with exact parity, and reuse one flat output
    # buffer across prefill chunks so varying (M, N) sizes do not fragment GTT up to 256K+.
    orig_prefill = ops.rocm_fp8_mqa_logits
    if not getattr(orig_prefill, "_strix", False):
        _logits_buf: list[torch.Tensor | None] = [None]

        def _fp8_mqa_logits_tiled(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
            k_fp8, scale = kv
            M, H, _ = q.shape
            N = k_fp8.shape[0]
            device = q.device
            need = M * N
            if need == 0:
                return torch.empty((M, N), dtype=torch.float32, device=device)
            buf = _logits_buf[0]
            if buf is None or buf.device != device or buf.numel() < need:
                buf = torch.empty(need, dtype=torch.float32, device=device)
                _logits_buf[0] = buf
            out = buf[:need].view(M, N)
            q_bf16 = q.to(torch.bfloat16)
            s_flat = scale.reshape(-1)
            bm, bn = 64, 4096
            for ns in range(0, N, bn):
                ne = min(ns + bn, N)
                kn_t = k_fp8[ns:ne].to(torch.bfloat16).t().contiguous()
                sn = s_flat[ns:ne]
                cols = torch.arange(ns, ne, device=device)[None, :]
                for ms in range(0, M, bm):
                    me = min(ms + bm, M)
                    qm = q_bf16[ms:me].transpose(0, 1)  # [H, bm, D]
                    wm = weights[ms:me].transpose(0, 1).unsqueeze(-1)  # [H, bm, 1]
                    score = torch.matmul(qm, kn_t).float()
                    score.mul_(sn)
                    score.relu_()
                    score.mul_(wm)
                    tile = score.sum(dim=0)
                    ks_m = cu_seqlen_ks[ms:me, None]
                    ke_m = cu_seqlen_ke[ms:me, None]
                    tile.masked_fill_((cols < ks_m) | (cols >= ke_m), float("-inf"))
                    out[ms:me, ns:ne] = tile
            return out

        _fp8_mqa_logits_tiled._strix = True
        ops.fp8_mqa_logits_torch = _fp8_mqa_logits_tiled
        ops.rocm_fp8_mqa_logits = _fp8_mqa_logits_tiled


def patch_prefill_chunk_size() -> None:
    """Cap DeepseekV4Attention.PREFILL_CHUNK_SIZE on non-CDNA GPUs (gfx1151).

    Stock PREFILL_CHUNK_SIZE=4 reserves a (4, M, 512) bf16 gather workspace (~1.08 GiB at 256K)
    even when max_num_seqs <= 2. Capping to 1 cuts that workspace 4x with identical outputs.
    """
    import os

    from vllm.platforms import current_platform
    if not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import get_cdna_version
    if get_cdna_version() in (3, 4):
        return
    chunk = int(os.environ.get("VLLM_STRIX_DS41_PREFILL_CHUNK", "1"))
    if chunk <= 0:
        return
    from vllm.models.deepseek_v41 import attention as a
    if getattr(a.DeepseekV4Attention, "PREFILL_CHUNK_SIZE", 4) > chunk:
        a.DeepseekV4Attention.PREFILL_CHUNK_SIZE = chunk
        logger.info("strix ds41: capped DeepseekV4Attention.PREFILL_CHUNK_SIZE to %d", chunk)


def patch_decoder_replay() -> None:
    """Keep vLLM's DeepSeek-V4.1 "decoder SWA bounded replay" off where its attention side is off.

    For long eager prefills, DeepseekV4Model replays layers after the last KV-source layer (21-39) on each
    request's last sliding-window tokens only. The attention layers disable their half of it on ROCm GPUs that
    are not CDNA3/4 ("relies on the AITER sparse-MLA and Triton gather paths clamping to replay_start"), but
    the model-level replay stays on, so on gfx1151 those layers read sliding-window KV rows that were never
    written. Result: prompts longer than decoder_replay_trim_threshold (768) were corrupted (a 1.3K-token
    needle test answered with wrong digits, 15K tokens could not read the last line). VLLM_STRIX_DS41_REPLAY=1
    forces the stock behaviour; VLLM_STRIX_DS41_REPLAY=2 also turns the attention side on (sliding-window KV
    spec with bounded replay, so prefix-cache hits replay the window too), i.e. the CDNA3/4 behaviour.
    """
    import os

    mode = os.environ.get("VLLM_STRIX_DS41_REPLAY", "0")
    if mode == "2":
        from vllm.models.deepseek_v41 import attention as a

        acls = a.DeepseekV4Attention
        if not getattr(acls.__init__, "_strix", False):
            orig_init = acls.__init__

            def __init__(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                from vllm.config import get_current_vllm_config

                if get_current_vllm_config().cache_config.swa_bounded_replay:
                    self.swa_cache_layer.bounded_replay = True

            __init__._strix = True
            acls.__init__ = __init__
        logger.warning_once("strix ds41: decoder SWA bounded replay ON with attention-side replay (mode 2)")
    if mode in ("1", "2"):
        return
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() in (3, 4):
        return
    from vllm.models.deepseek_v41.amd import model as m

    cls = m.DeepseekV4Model
    if getattr(cls._decoder_replay_supported, "_strix", False):
        return

    def _decoder_replay_supported(self, vllm_config, cut):
        logger.warning_once("strix ds41: decoder SWA bounded replay disabled (sliding-window gathers on this GPU "
                            "do not clamp to replay_start; replay would read unwritten KV rows)")
        return False

    _decoder_replay_supported._strix = True
    cls._decoder_replay_supported = _decoder_replay_supported


def patch_reasoning_effort_aliases() -> None:
    """Accept OpenAI-style reasoning_effort values for DeepSeek-V4.1 chat requests.

    vLLM's V4.1 renderer accepts low/high/xhigh/max (or 1-100) and rejects anything else with HTTP 400. Agent
    harnesses such as Hermes send "medium" (OpenAI's default level) and every turn failed ("Your request was
    not processed"). "medium" maps to DeepSeek's default "high", "minimal" to "low".
    """
    from vllm.tokenizers import deepseek_v41_encoding as enc

    m = enc.REASONING_EFFORT_MAPPINGS
    if "high" in m:
        m.setdefault("medium", m["high"])
    if "low" in m:
        m.setdefault("minimal", m["low"])
