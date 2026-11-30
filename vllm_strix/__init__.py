# SPDX-License-Identifier: Apache-2.0
"""vllm-strix: vLLM plugin for AMD Strix Halo (gfx1151).

* vllm.platform_plugins -> vllm_strix.platform:register (ROCm platform + USB4 communicator)
* vllm.general_plugins  -> vllm_strix:register_general (quantization methods)
"""

__version__ = "0.1.0"


def register_general() -> None:
    import os

    _patch_distributed_timeout()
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
    from vllm_strix import ds41

    ds41.register()
    from vllm_strix import inkling2

    inkling2.register()
    from vllm_strix import hy4flash

    hy4flash.register()
    from vllm_strix import glm53

    glm53.register()
    from vllm_strix import qwen38

    qwen38.register()
    from vllm_strix import ernie55

    ernie55.register()


def _patch_distributed_timeout() -> None:
    """Let implicit group timeouts inherit vLLM's configured startup timeout.

    vLLM creates CPU groups with timeout=None even when --distributed-timeout-seconds
    is set. Their message-queue barrier can expire while another rank loads over sshfs.
    Explicit per-group timeouts and PyTorch's unconfigured default are preserved.
    """
    from functools import wraps

    import torch.distributed as dist

    if getattr(dist.new_group, "_strix_timeout", False):
        return
    orig = dist.new_group

    @wraps(orig)
    def new_group(ranks=None, timeout=None, *args, **kwargs):
        if timeout is None:
            from vllm.distributed.utils import get_distributed_timeout_or_none

            timeout = get_distributed_timeout_or_none()
        return orig(ranks, timeout, *args, **kwargs)

    new_group._strix_timeout = True
    dist.new_group = new_group


def _patch_weight_clone() -> None:
    """Give every CPU weight tensor its own allocation before vLLM copies it to the GPU.

    Eager safetensors loading hands out views into one multi-GB buffer per shard; the per-expert
    .to(device) copies from those views grew GPU-visible (GTT) memory by ~35 GiB per shard on
    gfx1151 / ROCm 10.2 (2026-11-25, OOM while loading Qwen3-235B over sshfs). Small private
    copies keep each transfer's source small and short-lived."""
    import os

    import vllm.model_executor.model_loader.default_loader as dl

    if getattr(dl, "_strix_clone", False):
        return
    orig = dl.safetensors_weights_iterator
    # Distilled 3-bit experts come from the MLX checkpoint (VLLM_STRIX_W3_MLX): the main checkpoint's
    # routed experts (~95% of its bytes) would only be loaded to be discarded, so skip them and tell
    # vLLM's load tracking that the expert parameters are accounted for.
    skip_experts = bool(os.environ.get("VLLM_STRIX_W3_MLX"))
    if skip_experts:
        orig_track = dl.DefaultModelLoader.track_weights_loading

        def track_weights_loading(self, model, loaded_weights, quantized=False):
            if loaded_weights is not None:
                loaded_weights = set(loaded_weights) | {n for n, _ in model.named_parameters() if ".mlp.experts." in n}
            return orig_track(self, model, loaded_weights, quantized)

        dl.DefaultModelLoader.track_weights_loading = track_weights_loading

    def safetensors_weights_iterator(*args, **kwargs):
        import torch
        from vllm.logger import init_logger

        log = init_logger("vllm.strix.load")
        for i, (name, t) in enumerate(orig(*args, **kwargs)):
            if skip_experts and ".mlp.experts." in name:
                continue
            yield name, (t.clone() if (t.device.type == "cpu" and t.nbytes < (256 << 20)) else t)
            if i % 256 == 255:
                a, r = torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30
                torch.cuda.empty_cache()
                log.info("strix load: %d tensors, allocated %.1f GiB, reserved %.1f -> %.1f GiB (%s)", i + 1, a, r,
                         torch.cuda.memory_reserved() / 2**30, name)

    dl.safetensors_weights_iterator = safetensors_weights_iterator

    # Filter safetensors shards when loading MTP draft models so rank 0 does not re-read
    # the entire main checkpoint over sshfs just to pick out MTP / lm_head / embed_tokens.
    orig_load = dl.DefaultModelLoader.load_weights
    orig_prep = dl.DefaultModelLoader._prepare_weights

    def _load_weights(self, model, model_config):
        self._strix_loading_model = model
        try:
            return orig_load(self, model, model_config)
        finally:
            self._strix_loading_model = None

    def _prepare_weights(self, *args, **kwargs):
        hf_folder, hf_weights_files, use_safetensors, index_file = orig_prep(self, *args, **kwargs)
        model = getattr(self, "_strix_loading_model", None)
        if (
            model is not None
            and use_safetensors
            and len(hf_weights_files) > 1
            and type(model).__name__.endswith("MTP")
        ):
            import json
            from vllm.logger import init_logger

            idx_path = os.path.join(hf_folder, index_file)
            if os.path.isfile(idx_path):
                with open(idx_path) as f:
                    wm = json.load(f).get("weight_map", {})
                mtp_start = getattr(getattr(model, "model", None), "mtp_start_layer_idx", None)
                if mtp_start is None:
                    mtp_start = getattr(model, "mtp_start_layer_idx", None)
                need_shards = set()
                for k, shard in wm.items():
                    if ("mtp" in k or "embed_tokens" in k or "lm_head" in k or "shared_head" in k):
                        need_shards.add(shard)
                    elif mtp_start is not None and ".layers." in k:
                        part = k.split(".layers.", 1)[1].split(".", 1)[0]
                        if part.isdigit() and int(part) >= int(mtp_start):
                            need_shards.add(shard)
                if need_shards:
                    filtered = [p for p in hf_weights_files if os.path.basename(p) in need_shards]
                    if filtered:
                        init_logger("vllm.strix.load").info(
                            "strix load: MTP shard filter kept %d/%d shards for %s",
                            len(filtered), len(hf_weights_files), type(model).__name__,
                        )
                        hf_weights_files = filtered
        return hf_folder, hf_weights_files, use_safetensors, index_file

    dl.DefaultModelLoader.load_weights = _load_weights
    dl.DefaultModelLoader._prepare_weights = _prepare_weights
    dl._strix_clone = True
