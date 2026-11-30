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

    def _iter_remote_shards(remote_items):
        import concurrent.futures
        import urllib.request
        import safetensors.torch as st
        import torch
        from vllm.logger import init_logger

        st._TYPES.setdefault("F8_E8M0", torch.float8_e8m0fnu)
        log = init_logger("vllm.strix.load")

        def _fetch(url: str) -> bytes:
            with urllib.request.urlopen(url, timeout=600) as resp:
                return resp.read()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_fetch, remote_items[0][1]) if remote_items else None
            for idx, (fname, _url) in enumerate(remote_items):
                data = fut.result()
                if idx + 1 < len(remote_items):
                    fut = pool.submit(_fetch, remote_items[idx + 1][1])
                else:
                    fut = None
                log.info("strix load: remote shard %d/%d (%s, %.1f MiB)", idx + 1, len(remote_items), fname, len(data) / (1 << 20))
                tensors = st.load(data)
                del data
                for name, t in tensors.items():
                    yield name, t
                del tensors
                torch.cuda.empty_cache()

    def safetensors_weights_iterator(*args, **kwargs):
        import json
        import torch
        from vllm.logger import init_logger

        log = init_logger("vllm.strix.load")
        hf_files = args[0] if args else kwargs.get("hf_weights_files", [])
        remote_map = {}
        if hf_files:
            rmap_path = os.path.join(os.path.dirname(os.path.abspath(hf_files[0])), ".strix_remote.json")
            if os.path.isfile(rmap_path):
                with open(rmap_path) as f:
                    remote_map = json.load(f)

        def _raw_iter():
            if not remote_map:
                yield from orig(*args, **kwargs)
                return
            local_files = [p for p in hf_files if os.path.basename(p) not in remote_map]
            remote_items = [(os.path.basename(p), remote_map[os.path.basename(p)]) for p in hf_files if os.path.basename(p) in remote_map]
            if local_files:
                if args:
                    yield from orig(local_files, *args[1:], **kwargs)
                else:
                    kw = dict(kwargs)
                    kw["hf_weights_files"] = local_files
                    yield from orig(**kw)
            if remote_items:
                yield from _iter_remote_shards(remote_items)

        for i, (name, t) in enumerate(_raw_iter()):
            if skip_experts and ".mlp.experts." in name:
                continue
            yield name, (t.clone() if (t.device.type == "cpu" and t.nbytes < (256 << 20)) else t)
            if i % 256 == 255:
                a, r = torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30
                torch.cuda.empty_cache()
                log.info("strix load: %d tensors, allocated %.1f GiB, reserved %.1f -> %.1f GiB (%s)", i + 1, a, r,
                         torch.cuda.memory_reserved() / 2**30, name)

    dl.safetensors_weights_iterator = safetensors_weights_iterator

    # Avoid safe_open() on 0-byte remote HTTP placeholder shards inside vLLM's
    # filter_safetensors_files_by_weight_name: consult model.safetensors.index.json instead.
    from vllm.model_executor.model_loader import weight_utils as wu

    orig_filter_st = getattr(dl, "filter_safetensors_files_by_weight_name", None)
    if orig_filter_st is not None:
        def _filter_st_remote_safe(hf_weights_files, is_unused_weight):
            import json
            from collections import defaultdict

            if hf_weights_files:
                base_dir = os.path.dirname(os.path.abspath(hf_weights_files[0]))
                rmap_path = os.path.join(base_dir, ".strix_remote.json")
                idx_path = os.path.join(base_dir, "model.safetensors.index.json")
                if os.path.isfile(rmap_path) and os.path.isfile(idx_path):
                    with open(idx_path) as f:
                        wm = json.load(f).get("weight_map", {})
                    by_shard = defaultdict(list)
                    for k, shard in wm.items():
                        by_shard[shard].append(k)
                    kept = [
                        p for p in hf_weights_files
                        if not all(is_unused_weight(k) for k in by_shard.get(os.path.basename(p), ()))
                    ]
                    return kept if kept else hf_weights_files
            return orig_filter_st(hf_weights_files, is_unused_weight)

        dl.filter_safetensors_files_by_weight_name = _filter_st_remote_safe
        wu.filter_safetensors_files_by_weight_name = _filter_st_remote_safe

    # Filter safetensors shards when loading MTP / bundled DSpark draft models so neither rank
    # re-reads all main checkpoint shards just to pick out draft / embed / lm_head tensors.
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
        mname = type(model).__name__ if model is not None else ""
        if (
            model is not None
            and use_safetensors
            and len(hf_weights_files) > 1
            and (mname.endswith("MTP") or "DSpark" in mname)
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
                    if ("mtp" in k or "embed_tokens" in k or "lm_head" in k or "shared_head" in k or "multimax" in k):
                        need_shards.add(shard)
                    elif mtp_start is not None and ".layers." in k:
                        part = k.split(".layers.", 1)[1].split(".", 1)[0]
                        if part.isdigit() and int(part) >= int(mtp_start):
                            need_shards.add(shard)
                if need_shards:
                    filtered = [p for p in hf_weights_files if os.path.basename(p) in need_shards]
                    if filtered:
                        init_logger("vllm.strix.load").info(
                            "strix load: draft shard filter kept %d/%d shards for %s",
                            len(filtered), len(hf_weights_files), mname,
                        )
                        hf_weights_files = filtered
        return hf_folder, hf_weights_files, use_safetensors, index_file

    dl.DefaultModelLoader.load_weights = _load_weights
    dl.DefaultModelLoader._prepare_weights = _prepare_weights
    dl._strix_clone = True
