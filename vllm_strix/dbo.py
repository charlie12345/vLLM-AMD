# SPDX-License-Identifier: Apache-2.0
"""Dual-batch overlap for tensor parallelism alone (opt-in: VLLM_STRIX_TP_DBO=1 plus --enable-dbo).

vLLM 0.34 only microbatches when data_parallel_size > 1 (the split is agreed over the DP group).
With TP alone every rank sees the same scheduler output, so each can decide by itself. This builds
the microbatch runner for DP = 1 and splits prefill steps above dbo_prefill_token_threshold into
two microbatches; StrixCommunicator.all_reduce then overlaps one microbatch's USB4 reduction with
the other's compute. Decode steps (uniform) are never split.

Measured 2026-11-25 (dummy Qwen3-235B-AWQ TP=2): works with ROCM_ATTN (outputs identical) but is
SLOWER, prefill 2K 779 -> 663 and 7K 703 -> 596 tok/s; with ROCM_SEGMENTED_ATTN it fails (the
segmented workspace is only pre-allocated per microbatch by a DP-coordinated warmup). Kept opt-in."""

from __future__ import annotations

import os


def register() -> None:
    if os.environ.get("VLLM_STRIX_TP_DBO", "0") != "1":
        return
    # vLLM reserves VLLM_DBO_COMM_SMS (default 20) compute units for comm kernels; gfx1151 reports
    # 20 units (WGPs) and our transfer runs on the CPU / NHI, so reserve none.
    os.environ.setdefault("VLLM_DBO_COMM_SMS", "0")
    dbg = int(os.environ.get("VLLM_STRIX_DBO_DEBUG", "0"))
    if dbg > 0:  # dump every thread's stack every dbg seconds (hang diagnosis)
        import faulthandler
        import sys

        faulthandler.dump_traceback_later(dbg, repeat=True, file=sys.stderr)
    import vllm.v1.worker.gpu.model_runner as mr
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu import ubatch_utils as uu
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds, get_num_ubatches

    if getattr(mr, "_strix_tp_dbo", False):
        return
    mr._strix_tp_dbo = True
    orig_build = mr.maybe_build_ubatch_runner
    orig_dispatch = mr.dispatch_cg_and_sync_dp

    def maybe_build_ubatch_runner(vllm_config, device, model_state, attn_groups, kv_cache_config, max_num_reqs):
        pc = vllm_config.parallel_config
        if pc.use_ubatching and pc.data_parallel_size <= 1:
            return uu.UBatchRunner(vllm_config, device, model_state, attn_groups, kv_cache_config, max_num_reqs)
        return orig_build(vllm_config, device, model_state, attn_groups, kv_cache_config, max_num_reqs)

    def dispatch_cg_and_sync_dp(cudagraph_manager, num_reqs, num_tokens, uniform_token_count, dp_size, dp_rank,
                                *args, **kw):
        pc = kw.get("parallel_config")
        if (dp_size == 1 and pc is not None and kw.get("allow_ubatching") and not kw.get("uniform_decode")
                and kw.get("dp_sync_state") is None and num_tokens >= 2
                and check_ubatch_thresholds(pc, num_tokens, uniform_decode=False)):
            return BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs,
                                            num_active_loras=kw.get("num_active_loras", 0),
                                            num_ubatches=get_num_ubatches(pc)), None
        return orig_dispatch(cudagraph_manager, num_reqs, num_tokens, uniform_token_count, dp_size, dp_rank,
                             *args, **kw)

    class _DPMetadataShim:
        """ubatch_utils builds per-microbatch DP metadata unconditionally; with DP = 1 there is
        none (DPMetadata.make asserts data_parallel_size > 1)."""

        @staticmethod
        def make(parallel_config, num_tokens, num_tokens_across_dp_cpu):
            if parallel_config.data_parallel_size <= 1 and not parallel_config.use_sequence_parallel_moe:
                return None
            return _DPMetadata.make(parallel_config, num_tokens, num_tokens_across_dp_cpu)

    _DPMetadata = uu.DPMetadata
    uu.DPMetadata = _DPMetadataShim
    mr.maybe_build_ubatch_runner = maybe_build_ubatch_runner
    mr.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp
