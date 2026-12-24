# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree platform for AMD Strix Halo (gfx1151): ROCm with a dual-USB4 communicator."""

from __future__ import annotations

import os

from vllm.platforms.rocm import RocmPlatform


def _has_gfx1151() -> bool:
    root = "/sys/class/kfd/kfd/topology/nodes"
    try:
        for node in os.listdir(root):
            try:
                with open(os.path.join(root, node, "properties")) as f:
                    for line in f:
                        if line.startswith("gfx_target_version") and line.split()[1] == "110501":
                            return True
            except OSError:
                continue
    except OSError:
        pass
    return False


def register() -> str | None:
    """vllm.platform_plugins entry point: active only on a gfx1151 machine."""
    if os.environ.get("VLLM_STRIX_PLATFORM", "1") == "0":
        return None
    return "vllm_strix.platform.StrixRocmPlatform" if _has_gfx1151() else None


class StrixRocmPlatform(RocmPlatform):
    # The tensor-parallel collectives run over USB4 (vllm_strix.communicator); the device
    # process groups are only a fallback, so keep them on gloo instead of bringing RCCL up over
    # Ethernet between the two machines.
    dist_backend: str = os.environ.get("VLLM_STRIX_DIST_BACKEND", "gloo")

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm_strix.communicator.StrixCommunicator"

    @classmethod
    def check_and_update_config(cls, vllm_config) -> None:
        super().check_and_update_config(vllm_config)
        # The AR+RMSNorm fusion (vllm_strix.arfuse) changes the traced graph (Qwen3-MoE all-reduce
        # moved out of the MoE op) and adds a post-grad pass that vLLM's compile-cache key does not
        # see; a no-op custom_ops entry (hashed, "not present, has no effect") separates the caches.
        if os.environ.get("VLLM_STRIX_AR_RMS", "1") == "1":
            cc = vllm_config.compilation_config
            if "+strix_ar_rms_v1" not in cc.custom_ops:
                cc.custom_ops.append("+strix_ar_rms_v1")

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config):
        cfg = super().get_default_ir_op_priority(vllm_config)
        # On gfx1151 (AITER=0), RocmPlatform defaults to ["native"] when Inductor is active,
        # which runs unfused 6-kernel PyTorch x.float().pow(2).mean() on every RMSNorm (9x slower
        # than torch.ops._C.rms_norm on both prefill and decode!). Prioritize vllm_c ahead of native.
        if os.environ.get("VLLM_STRIX_VLLM_C_RMSNORM", "1") != "0":
            if "vllm_c" not in cfg.rms_norm:
                cfg.rms_norm = ["vllm_c", *cfg.rms_norm]
            if "vllm_c" not in cfg.fused_add_rms_norm:
                cfg.fused_add_rms_norm = ["vllm_c", *cfg.fused_add_rms_norm]
        return cfg

    @classmethod
    def get_attn_backend_cls(cls, selected_backend, attn_selector_config, num_heads=None):
        # Default attention backend when none is selected: ROCM_SEGMENTED_ATTN measured fastest on
        # gfx1151 (prefill 7K 593 -> 707 tok/s vs ROCM_ATTN, decode after 7K +6%).
        # VLLM_STRIX_DEFAULT_ATTN=<backend name> picks another, an empty value keeps vLLM's choice.
        name = os.environ.get("VLLM_STRIX_DEFAULT_ATTN", "ROCM_SEGMENTED_ATTN")
        if selected_backend is None and name:
            from vllm.platforms import rocm
            from vllm.v1.attention.backends.registry import AttentionBackendEnum

            try:
                backend = AttentionBackendEnum[name]
                reasons = rocm._get_invalid_reasons(backend.get_class(), cls.get_device_capability(),
                                                    attn_selector_config, is_turboquant_run=False,
                                                    is_ultraquant_run=False)
            except Exception as e:  # unknown name, import error
                reasons = [repr(e)]
            if not reasons:
                return backend.get_path()
        return super().get_attn_backend_cls(selected_backend, attn_selector_config, num_heads)
