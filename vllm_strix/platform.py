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
