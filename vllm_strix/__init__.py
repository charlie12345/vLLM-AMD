# SPDX-License-Identifier: Apache-2.0
"""vllm-strix: vLLM plugin for AMD Strix Halo (gfx1151).

* vllm.platform_plugins -> vllm_strix.platform:register (ROCm platform + USB4 communicator)
* vllm.general_plugins  -> vllm_strix:register_general (quantization methods)
"""

__version__ = "0.1.0"


def register_general() -> None:
    import os

    if os.environ.get("VLLM_STRIX_QUANT", "1") == "0":
        return
    from vllm_strix.platform import _has_gfx1151

    if not _has_gfx1151():
        return
    import vllm_strix.quant.w4  # noqa: F401  (registers strix_awq / strix_gptq)
    from vllm_strix.quant import w8

    w8.register()
