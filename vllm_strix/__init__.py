# SPDX-License-Identifier: Apache-2.0
"""vllm-strix: vLLM plugin for AMD Strix Halo (gfx1151).

* vllm.platform_plugins -> vllm_strix.platform:register (ROCm platform + USB4 communicator)
* vllm.general_plugins  -> vllm_strix:register_general (quantization methods)
"""

__version__ = "0.1.0"


def register_general() -> None:
    import os

    sd = int(os.environ.get("VLLM_STRIX_STACK_DUMP", "0"))
    if sd > 0:  # diagnosis: dump every thread's stack every sd seconds to stderr
        import faulthandler
        import sys

        faulthandler.dump_traceback_later(sd, repeat=True, file=sys.stderr)
    if os.environ.get("VLLM_STRIX_LOAD_CLONE", "0") == "1":
        _patch_weight_clone()
    from vllm_strix import dbo

    dbo.register()  # independent of the quant kernels
    from vllm_strix import arfuse

    arfuse.register()
    cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
    if os.path.isdir(cfg):  # gfx1151-tuned Triton fused-MoE configs (tests/tune_moe.py)
        os.environ.setdefault("VLLM_TUNED_CONFIG_FOLDER", cfg)
    if os.environ.get("VLLM_STRIX_QUANT", "1") == "0":
        return
    from vllm_strix.platform import _has_gfx1151

    if not _has_gfx1151():
        return
    import vllm_strix.quant.w4  # noqa: F401  (registers strix_awq / strix_gptq)
    from vllm_strix.quant import w8

    w8.register()
    from vllm_strix import attn

    attn.register()


def _patch_weight_clone() -> None:
    """Give every CPU weight tensor its own allocation before vLLM copies it to the GPU.

    Eager safetensors loading hands out views into one multi-GB buffer per shard; the per-expert
    .to(device) copies from those views grew GPU-visible (GTT) memory by ~35 GiB per shard on
    gfx1151 / ROCm 10.2 (2026-11-25, OOM while loading Qwen3-235B over sshfs). Small private
    copies keep each transfer's source small and short-lived."""
    import vllm.model_executor.model_loader.default_loader as dl

    if getattr(dl, "_strix_clone", False):
        return
    orig = dl.safetensors_weights_iterator

    def safetensors_weights_iterator(*args, **kwargs):
        import torch
        from vllm.logger import init_logger

        log = init_logger("vllm.strix.load")
        for i, (name, t) in enumerate(orig(*args, **kwargs)):
            yield name, (t.clone() if t.device.type == "cpu" else t)
            if i % 256 == 255:
                a, r = torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30
                torch.cuda.empty_cache()
                log.info("strix load: %d tensors, allocated %.1f GiB, reserved %.1f -> %.1f GiB (%s)", i + 1, a, r,
                         torch.cuda.memory_reserved() / 2**30, name)

    dl.safetensors_weights_iterator = safetensors_weights_iterator
    dl._strix_clone = True
