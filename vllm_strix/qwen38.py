# SPDX-License-Identifier: Apache-2.0
"""ROCm/gfx1151 optimizations for Qwen4Exp (Qwen3.8-Flash-Next).

1. Route QSA paged sparse GQA (head_dim=256, group_size<=16, BF16) to the native
   8-wave RDNA 3.5 WMMA HIP kernel ``strix::qsa_sparse_gqa_bf16`` (4-6x faster than
   Triton on 4K prefill chunks, zero VGPR spills).
2. Enable ``StrixInt8LMHeadMethod`` on ``Qwen4ExpForConditionalGeneration`` and
   ``Qwen4ExpMTP`` when ``VLLM_STRIX_LMHEAD_W8=1`` (default), since Qwen4Exp constructs
   ``ParallelLMHead`` without passing ``quant_config``.
"""

from __future__ import annotations

import os
from functools import wraps

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.strix.qwen38")


def _patch_qsa_attention() -> None:
    if os.environ.get("VLLM_STRIX_QSA_WMMA", "1") == "0":
        return
    try:
        import vllm.models.qwen4_exp.amd.ops.qsa as qsa_ops
    except ImportError:
        return
    if getattr(qsa_ops, "_strix_qsa_wmma", False):
        return

    orig = qsa_ops.qsa_sparse_paged_attention

    @wraps(orig)
    def qsa_sparse_paged_attention(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        logical_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            q.is_cuda
            and q.dtype == torch.bfloat16
            and k_cache.dtype == torch.bfloat16
            and v_cache.dtype == torch.bfloat16
            and q.ndim == 3
            and q.shape[2] == 256
            and q.shape[1] % k_cache.shape[2] == 0
            and (q.shape[1] // k_cache.shape[2]) <= 16
        ):
            if out is None:
                out = torch.empty_like(q)
            if q.shape[0] > 0:
                torch.ops.strix.qsa_sparse_gqa_bf16(
                    q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, 0
                )
            return out
        return orig(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)

    qsa_ops.qsa_sparse_paged_attention = qsa_sparse_paged_attention
    qsa_ops._strix_qsa_wmma = True
    logger.info("vllm-strix: Qwen4Exp QSA sparse paged attention routed to strix::qsa_sparse_gqa_bf16")


def _patch_lm_head() -> None:
    if os.environ.get("VLLM_STRIX_LMHEAD_W8", "1") != "1":
        return
    try:
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            UnquantizedEmbeddingMethod,
        )
        from vllm.models.qwen4_exp.amd import model as q4_model
        from vllm.models.qwen4_exp.amd import mtp as q4_mtp
        from vllm_strix.quant.w8 import StrixInt8LMHeadMethod
    except ImportError:
        return

    def _wrap_init(cls):
        if getattr(cls, "_strix_lmhead_w8", False):
            return
        orig_init = cls.__init__

        @wraps(orig_init)
        def init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            head = getattr(self, "lm_head", None)
            if (
                isinstance(head, ParallelLMHead)
                and type(getattr(head, "quant_method", None)) is UnquantizedEmbeddingMethod
            ):
                head.quant_method = StrixInt8LMHeadMethod()
                logger.info("vllm-strix: enabled StrixInt8LMHeadMethod on %s.lm_head", cls.__name__)

        cls.__init__ = init
        cls._strix_lmhead_w8 = True

    for cls in (
        getattr(q4_model, "Qwen4ExpForConditionalGeneration", None),
        getattr(q4_model, "Qwen4ExpForCausalLM", None),
        getattr(q4_mtp, "Qwen4ExpMTP", None),
    ):
        if cls is not None:
            _wrap_init(cls)


def _patch_qsa_ring_capacity() -> None:
    """Ensure QSARawKeyCache ring capacity divides vLLM's Mamba-aligned attention block size.

    For MTP k=5 with compress_ratio=4, span=9 rounds to 12, which does not divide the
    64-aligned attention block size (1664). Rounding capacity up to the smallest multiple
    of compress_ratio that divides block_size (16) satisfies both CircularBufferManager
    and every kernel reading state_cache.shape[1].
    """
    try:
        from vllm.models.qwen4_exp.common import qsa_indexer as qi
        from vllm.utils.math_utils import round_up
        from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
        from vllm.v1.kv_cache_interface import AttentionSpec
    except ImportError:
        return

    cls = qi.QSARawKeyCache
    if getattr(cls, "_strix_ring_cap", False):
        return
    orig = cls.get_kv_cache_config

    @wraps(orig)
    def get_kv_cache_config(self, vllm_config):
        span = self.compress_ratio + vllm_config.num_speculative_tokens
        capacity = round_up(span, self.compress_ratio)
        bs = self.cache_config.block_size
        if bs % capacity == 0:
            return orig(self, vllm_config)
        # Pick the smallest multiple of compress_ratio >= capacity that divides block_size.
        cap = capacity
        while cap <= bs and bs % cap != 0:
            cap += self.compress_ratio
        if cap > bs:
            return orig(self, vllm_config)
        logger.info(
            "vllm-strix: widened QSA ring capacity %d -> %d to divide attention block_size %d",
            capacity, cap, bs,
        )
        spec = AttentionSpec(
            block_size=cap,
            num_kv_heads=1,
            head_size=self.head_size,
            head_size_v=0,
            dtype=self.dtype,
        )
        return CircularBufferManager.layer_config(spec)

    cls.get_kv_cache_config = get_kv_cache_config
    cls._strix_ring_cap = True


def register() -> None:
    if os.environ.get("VLLM_STRIX_QWEN38", "1") == "0":
        return
    _patch_qsa_attention()
    _patch_lm_head()
    _patch_qsa_ring_capacity()
