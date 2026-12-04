# SPDX-License-Identifier: Apache-2.0
"""ROCm / gfx1151 adapter for Kimi-K3.1-Pro REAP MLX-MXFP4 checkpoints (`KimiK31ForConditionalGeneration`).

1. Wires `vllm-strix`'s gfx1151 DSA sparse indexer (`strix::indexer_logits` + Triton WMMA
   prefill MQA logits), native HIP WMMA sparse MLA (`strix::sparse_mla_bf16`), and
   Adaptive Verification support onto Kimi-K3.1's 24 DSA layers.
2. Wraps `KimiK3ForConditionalGeneration.load_weights` & `KimiLinearModel.load_weights`
   to load `pipenetwork/Kimi-K3.1-Pro-REAP*-MLX-mxfp4-q8` (and `-q4`) checkpoints directly
   with zero disk conversion:
   - Remaps root `model.*` / `lm_head.*` -> `language_model.*`
   - Remaps MLX AttnRes (`*.{proj,norm}_weight`), KDA conv1d (`*_conv.conv.weight` transposed),
     and MoE `e_score_correction_bias`
   - Zero-copy TP-sharded loading of stacked MXFP4 `switch_mlp.{gate,up,down}_proj.{weight,scales}`
   - On-the-fly BF16 reconstruction (TP-sharded where applicable) of `embed_tokens`, `kv_b_proj`
     (from MLX's split `embed_q` + `unembed_out`), `block_sparse_moe.gate`,
     `routed_expert_down_proj`, and `routed_expert_up_proj`
   - Zero-copy `uint32 -> int32` view for all MLX 8-bit/4-bit affine dense, attention, shared
     expert, and `lm_head` weights.
"""

from __future__ import annotations

import logging
import os
import re
from functools import wraps
from typing import Iterable

import torch

logger = logging.getLogger(__name__)
_REGISTERED = False

_RE_SWITCH = re.compile(
    r"^layers\.(\d+)\.block_sparse_moe\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales)$"
)
_RE_KV_SPLIT = re.compile(
    r"^layers\.(\d+)\.self_attn\.(embed_q|unembed_out)\.(weight|scales|biases)$"
)
_RE_BF16_TRIPLE = re.compile(
    r"^(layers\.(\d+)\.block_sparse_moe\.(gate))\.(weight|scales|biases)$"
)
_RE_ATTN_RES = re.compile(
    r"^(layers\.\d+\.(?:self_attention_res|mlp_res)|output_attn_res)\.(proj|norm)_weight$"
)
_RE_CONV = re.compile(
    r"^(layers\.\d+\.self_attn\.(?:q|k|v)_conv)\.conv\.weight$"
)


def _quant_bits_and_group(hf_config, key: str) -> tuple[int, int]:
    """Read (bits, group_size) for a checkpoint key from hf_config's quantization dict."""
    qcfg = getattr(hf_config, "quantization_config", None) or getattr(hf_config, "quantization", None)
    if not isinstance(qcfg, dict):
        return 8, 64
    entry = qcfg.get(key) or qcfg.get(f"model.{key}")
    if isinstance(entry, dict):
        return int(entry.get("bits", 8)), int(entry.get("group_size", 64))
    return int(qcfg.get("bits", 8)), int(qcfg.get("group_size", 64))


def _patch_kimi_k31_loader() -> None:
    try:
        from vllm.models.kimi_k3.amd import linear as k3_lin
        from vllm.models.kimi_k3.amd import model as k3_mdl
    except ImportError:
        return

    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm_strix.quant.mlx_mxfp4 import (
        StrixMlx6EmbeddingMethod,
        dequant_mlx_affine_to_bf16,
    )

    # 0a. Keep routed_expert_down_proj (KimiRoutedInputLinear) in native MLX W8/W6 affine
    #     on strix_mlx_mxfp4 checkpoints (saves 2.2-2.6 GiB/node + 2-2.5x decode bandwidth).
    if hasattr(k3_lin, "KimiRoutedInputLinear") and not getattr(
        k3_lin.KimiRoutedInputLinear.__init__, "_strix_kimi_k31", False
    ):
        orig_in_init = k3_lin.KimiRoutedInputLinear.__init__

        @wraps(orig_in_init)
        def _in_init(self, *args, **kwargs):
            if kwargs.get("quant_config") is None:
                from vllm.config import get_current_vllm_config

                qcfg = get_current_vllm_config().quant_config
                if qcfg is not None and qcfg.get_name() == "strix_mlx_mxfp4":
                    kwargs["quant_config"] = qcfg
            return orig_in_init(self, *args, **kwargs)

        _in_init._strix_kimi_k31 = True  # type: ignore[attr-defined]
        k3_lin.KimiRoutedInputLinear.__init__ = _in_init

    # 0b. Keep routed_expert_up_proj in native MLX W6/W8 affine (saves 1.1-1.3 GiB/node
    #     + 2-2.5x decode bandwidth) and support quantized up_proj in _shard_up_proj_tail.
    for lin_cls in (ColumnParallelLinear, ReplicatedLinear):
        if not getattr(lin_cls.__init__, "_strix_kimi_up_proj", False):
            orig_lin_init = lin_cls.__init__

            @wraps(orig_lin_init)
            def _up_init(self, *args, _orig=orig_lin_init, **kwargs):
                pref = kwargs.get("prefix", "")
                if kwargs.get("quant_config") is None and isinstance(pref, str) and pref.endswith(".routed_expert_up_proj"):
                    from vllm.config import get_current_vllm_config

                    qcfg = get_current_vllm_config().quant_config
                    if qcfg is not None and qcfg.get_name() == "strix_mlx_mxfp4":
                        kwargs["quant_config"] = qcfg
                return _orig(self, *args, **kwargs)

            _up_init._strix_kimi_up_proj = True  # type: ignore[attr-defined]
            lin_cls.__init__ = _up_init

    # 0b2. Keep language_model.model.embed_tokens in native MLX W6 affine (~0.64 GiB/node saved,
    #      zero loss, shared seamlessly with DSpark via VocabParallelEmbedding.forward).
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if not getattr(VocabParallelEmbedding.__init__, "_strix_kimi_embed", False):
        orig_emb_init = VocabParallelEmbedding.__init__

        @wraps(orig_emb_init)
        def _emb_init(self, *args, **kwargs):
            pref = kwargs.get("prefix", "")
            if (
                type(self) is VocabParallelEmbedding
                and kwargs.get("quant_config") is None
                and pref == "language_model.model.embed_tokens"
            ):
                from vllm.config import get_current_vllm_config

                qcfg = get_current_vllm_config().quant_config
                if qcfg is not None and qcfg.get_name() == "strix_mlx_mxfp4":
                    kwargs["quant_config"] = qcfg
            return orig_emb_init(self, *args, **kwargs)

        _emb_init._strix_kimi_embed = True  # type: ignore[attr-defined]
        VocabParallelEmbedding.__init__ = _emb_init

    # 0b3. Release temporary unshared BF16 embed_tokens/lm_head (~2.2 GiB/node) immediately
    #      after load_dflash_model replaces them with the target's shared modules.
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash import utils as _dflash_utils

        if not getattr(_dflash_utils.load_dflash_model, "_strix_empty_cache", False):
            _orig_load_dflash = _dflash_utils.load_dflash_model

            @wraps(_orig_load_dflash)
            def _load_dflash_and_gc(*args, **kwargs):
                m = _orig_load_dflash(*args, **kwargs)
                torch.cuda.empty_cache()
                return m

            _load_dflash_and_gc._strix_empty_cache = True  # type: ignore[attr-defined]
            _dflash_utils.load_dflash_model = _load_dflash_and_gc
    except ImportError:
        pass

    try:
        from vllm.models.kimi_k3.amd import latent_moe_runner as k3_lmr

        lmr_cls = getattr(k3_lmr, "ROCmLatentMoERunner", None) or getattr(k3_lmr, "KimiLatentMoERunner", None)
        if lmr_cls is not None and not getattr(lmr_cls._shard_up_proj_tail, "_strix_kimi_k31", False):
            orig_tail = lmr_cls._shard_up_proj_tail

            @wraps(orig_tail)
            def _quant_shard_up_proj_tail(
                self,
                fused_output: torch.Tensor,
                shared_output: torch.Tensor,
                trunc_size: int | None,
            ) -> torch.Tensor:
                transform = self.routed_output_transform
                up_proj = getattr(transform, "up_proj", None)
                qm = getattr(up_proj, "quant_method", None)
                if (
                    up_proj is None
                    or qm is None
                    or isinstance(qm, UnquantizedLinearMethod)
                    or not self._up_proj_preshard
                ):
                    return orig_tail(self, fused_output, shared_output, trunc_size)

                latent = tensor_model_parallel_all_reduce(fused_output)
                if transform.norm is not None:
                    latent = transform.norm(latent)

                shard_size = self._up_proj_shard_size
                shard_start = get_tensor_model_parallel_rank() * shard_size
                hidden_shard = shared_output.narrow(-1, shard_start, shard_size)
                up_out = qm.apply(up_proj, latent)
                hidden_shard.add_(up_out)
                return self._maybe_reduce_final_output(
                    shared_output, trunc_size, output_is_reduced=False
                )

            _quant_shard_up_proj_tail._strix_kimi_k31 = True  # type: ignore[attr-defined]
            lmr_cls._shard_up_proj_tail = _quant_shard_up_proj_tail
    except ImportError:
        pass

    # 0c. Skip allocating vision_tower + mm_projector (~0.82 GiB/node) in text-only mode
    #     (--limit-mm-per-prompt '{"image":0,"video":0}').
    cg_cls = k3_mdl.KimiK3ForConditionalGeneration
    if not getattr(cg_cls.__init__, "_strix_skip_mm", False):
        orig_cg_init = cg_cls.__init__

        @wraps(orig_cg_init)
        def _cg_init_skip_mm(self, vllm_config, prefix: str = ""):
            mm_cfg = getattr(vllm_config.model_config, "multimodal_config", None)
            skip_mm = False
            if mm_cfg is not None:
                try:
                    skip_mm = (
                        mm_cfg.get_limit_per_prompt("image") == 0
                        and mm_cfg.get_limit_per_prompt("video") == 0
                    )
                except Exception:
                    skip_mm = False
            if not skip_mm:
                self._strix_mm_skipped = False
                return orig_cg_init(self, vllm_config, prefix=prefix)

            class _DummyMM(torch.nn.Module):
                def __init__(self, *a, **kw):
                    super().__init__()

            orig_vit = k3_mdl.MoonViT3dPretrainedModel
            orig_proj = k3_mdl.KimiK25MultiModalProjector
            k3_mdl.MoonViT3dPretrainedModel = _DummyMM  # type: ignore[assignment]
            k3_mdl.KimiK25MultiModalProjector = _DummyMM  # type: ignore[assignment]
            try:
                orig_cg_init(self, vllm_config, prefix=prefix)
            finally:
                k3_mdl.MoonViT3dPretrainedModel = orig_vit
                k3_mdl.KimiK25MultiModalProjector = orig_proj
            self._strix_mm_skipped = True
            logger.info("vllm_strix: skipped unused Kimi-K3.1 vision_tower & mm_projector in text-only mode (~0.82 GiB saved)")

        _cg_init_skip_mm._strix_skip_mm = True  # type: ignore[attr-defined]
        cg_cls.__init__ = _cg_init_skip_mm

    # 1. Wrap KimiK3ForConditionalGeneration.load_weights:
    #    prepend `language_model.` to root `model.*` / `lm_head.*` MLX tensors
    #    and clean up buffered partial dicts when load completes.
    if not getattr(cg_cls.load_weights, "_strix_kimi_k31", False):
        orig_cg_load = cg_cls.load_weights

        @wraps(orig_cg_load)
        def _cg_load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            # Propagate top-level quantization dict onto text_config for per-layer bit lookup
            top_q = getattr(self.config, "quantization_config", None) or getattr(
                self.config, "quantization", None
            )
            if isinstance(top_q, dict) and not getattr(self.language_model.model.config, "_strix_top_q", None):
                self.language_model.model.config._strix_top_q = top_q
            mm_skipped = bool(getattr(self, "_strix_mm_skipped", False))

            def _remap_top():
                for name, tensor in weights:
                    if mm_skipped and (name.startswith("vision_tower.") or name.startswith("mm_projector.")):
                        continue
                    if tensor.dtype == torch.uint32:
                        tensor = tensor.view(torch.int32)
                    if name.startswith("model.") or name.startswith("lm_head."):
                        yield f"language_model.{name}", tensor
                    else:
                        yield name, tensor

            try:
                loaded = orig_cg_load(self, _remap_top())
            finally:
                mdl = getattr(self.language_model, "model", None)
                if mdl is not None:
                    for attr in ("_strix_embed_parts", "_strix_kv_parts", "_strix_bf16_parts"):
                        if hasattr(mdl, attr):
                            delattr(mdl, attr)
            return loaded

        _cg_load_weights._strix_kimi_k31 = True  # type: ignore[attr-defined]
        cg_cls.load_weights = _cg_load_weights

    # 2. Wrap KimiLinearModel.load_weights to intercept MLX-MXFP4 + MLX-8bit/4bit tensors.
    mdl_cls = k3_lin.KimiLinearModel
    if getattr(mdl_cls.load_weights, "_strix_kimi_k31", False):
        return
    orig_mdl_load = mdl_cls.load_weights

    @wraps(orig_mdl_load)
    def _mdl_load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        num_heads = int(self.config.num_attention_heads)
        heads_per_rank = num_heads // tp_size
        h0 = tp_rank * heads_per_rank
        h1 = h0 + heads_per_rank
        kv_lora_rank = int(self.config.kv_lora_rank)
        top_q = getattr(self.config, "_strix_top_q", None) or getattr(
            self.config, "quantization_config", None
        ) or getattr(self.config, "quantization", None)

        def _bits_group(ck_key: str) -> tuple[int, int]:
            if isinstance(top_q, dict):
                e = top_q.get(ck_key) or top_q.get(f"model.{ck_key}")
                if isinstance(e, dict):
                    return int(e.get("bits", 8)), int(e.get("group_size", 64))
            return 8, 64

        extra_loaded: set[str] = set()
        embed_parts: dict[str, torch.Tensor] = getattr(self, "_strix_embed_parts", None)
        if embed_parts is None:
            embed_parts = {}
            self._strix_embed_parts = embed_parts
        kv_parts: dict[int, dict[str, torch.Tensor]] = getattr(self, "_strix_kv_parts", None)
        if kv_parts is None:
            kv_parts = {}
            self._strix_kv_parts = kv_parts
        bf16_parts: dict[str, dict[str, torch.Tensor]] = getattr(self, "_strix_bf16_parts", None)
        if bf16_parts is None:
            bf16_parts = {}
            self._strix_bf16_parts = bf16_parts

        def _maybe_finish_embed() -> None:
            if len(embed_parts) != 3:
                return
            w = embed_parts.pop("weight")
            s = embed_parts.pop("scales")
            b = embed_parts.pop("biases")
            param = params_dict["embed_tokens.weight"]
            emb_mod = self.embed_tokens
            v0 = emb_mod.shard_indices.org_vocab_start_index
            v1 = emb_mod.shard_indices.org_vocab_end_index
            bits, gs = _bits_group("model.embed_tokens")
            w_loc = w[v0:v1].to(device=param.device)
            s_loc = s[v0:v1].to(device=param.device, dtype=torch.bfloat16)
            b_loc = b[v0:v1].to(device=param.device, dtype=torch.bfloat16)
            bf = dequant_mlx_affine_to_bf16(w_loc, s_loc, b_loc, bits=bits, group_size=gs)
            param.data[: v1 - v0].copy_(bf.to(param.dtype))
            if v1 - v0 < param.data.shape[0]:
                param.data[v1 - v0 :].zero_()
            extra_loaded.add("embed_tokens.weight")

        def _maybe_finish_kv(layer_idx: int) -> None:
            parts = kv_parts.get(layer_idx)
            if parts is None or len(parts) != 6:
                return
            kv_parts.pop(layer_idx)
            pname = f"layers.{layer_idx}.self_attn.kv_b_proj.weight"
            if pname not in params_dict:
                return
            param = params_dict[pname]
            dev = param.device
            bits_q, gs_q = _bits_group(f"model.layers.{layer_idx}.self_attn.embed_q")
            bits_v, gs_v = _bits_group(f"model.layers.{layer_idx}.self_attn.unembed_out")
            wk = dequant_mlx_affine_to_bf16(
                parts["embed_q.weight"][h0:h1].to(dev),
                parts["embed_q.scales"][h0:h1].to(dev, dtype=torch.bfloat16),
                parts["embed_q.biases"][h0:h1].to(dev, dtype=torch.bfloat16),
                bits=bits_q,
                group_size=gs_q,
            )  # [H_local, kv_lora_rank, qk_nope_head_dim]
            wv = dequant_mlx_affine_to_bf16(
                parts["unembed_out.weight"][h0:h1].to(dev),
                parts["unembed_out.scales"][h0:h1].to(dev, dtype=torch.bfloat16),
                parts["unembed_out.biases"][h0:h1].to(dev, dtype=torch.bfloat16),
                bits=bits_v,
                group_size=gs_v,
            )  # [H_local, v_head_dim, kv_lora_rank]
            kv_b = torch.cat([wk.transpose(-1, -2), wv], dim=1).reshape(-1, kv_lora_rank)
            assert kv_b.shape == param.data.shape, (
                f"kv_b_proj shape mismatch layer {layer_idx}: {kv_b.shape} vs {param.data.shape}"
            )
            param.data.copy_(kv_b.to(param.dtype))
            extra_loaded.add(pname)

        def _maybe_finish_bf16_triple(prefix: str) -> None:
            parts = bf16_parts.get(prefix)
            if parts is None or len(parts) != 3:
                return
            bf16_parts.pop(prefix)
            pname = f"{prefix}.weight"
            if pname not in params_dict:
                return
            param = params_dict[pname]
            dev = param.device
            w = parts["weight"]
            s = parts["scales"]
            b = parts["biases"]
            bits, gs = _bits_group(f"model.{prefix}")
            full_n = w.shape[0]
            local_n = param.data.shape[0]
            # TP-shard output rows if the target module is ColumnParallelLinear (e.g. routed_expert_up_proj)
            if local_n != full_n:
                assert local_n * tp_size == full_n, (
                    f"{pname}: unexpected shape {param.data.shape} vs checkpoint rows {full_n}"
                )
                r0 = tp_rank * local_n
                r1 = r0 + local_n
                w = w[r0:r1]
                s = s[r0:r1]
                b = b[r0:r1]
            bf = dequant_mlx_affine_to_bf16(
                w.to(dev),
                s.to(dev, dtype=torch.bfloat16),
                b.to(dev, dtype=torch.bfloat16),
                bits=bits,
                group_size=gs,
            )
            param.data.copy_(bf.to(param.dtype))
            extra_loaded.add(pname)

        def _filter_weights():
            for name, tensor in weights:
                if tensor.dtype == torch.uint32:
                    tensor = tensor.view(torch.int32)

                # 1. AttnRes key remap: `*.{proj,norm}_weight` -> `*_{proj,norm}.weight`
                mres = _RE_ATTN_RES.match(name)
                if mres is not None:
                    yield f"{mres.group(1)}_{mres.group(2)}.weight", tensor
                    continue

                # 2. KDA short conv1d remap: `[C, K, 1]` -> `[C, 1, K]` and `*_conv.conv.weight` -> `*_conv1d.weight`
                mconv = _RE_CONV.match(name)
                if mconv is not None:
                    if tensor.ndim == 3 and tensor.shape[2] == 1:
                        tensor = tensor.transpose(1, 2).contiguous()
                    yield f"{mconv.group(1)}1d.weight", tensor
                    continue

                # 3. MoE e_score_correction_bias remap
                if name.endswith(".block_sparse_moe.e_score_correction_bias"):
                    yield name.replace(
                        ".block_sparse_moe.e_score_correction_bias",
                        ".block_sparse_moe.gate.e_score_correction_bias",
                    ), tensor
                    continue

                # 4. Quantized embed_tokens -> native W6 (zero BF16 expansion) or TP-sharded BF16
                if name in ("embed_tokens.weight", "embed_tokens.scales", "embed_tokens.biases"):
                    emb_mod = self.embed_tokens
                    if isinstance(getattr(emb_mod, "quant_method", None), StrixMlx6EmbeddingMethod):
                        param = params_dict[name]
                        v0 = emb_mod.shard_indices.org_vocab_start_index
                        v1 = emb_mod.shard_indices.org_vocab_end_index
                        param.data[: v1 - v0].copy_(tensor[v0:v1].to(device=param.device, dtype=param.dtype))
                        if v1 - v0 < param.data.shape[0]:
                            param.data[v1 - v0 :].zero_()
                        extra_loaded.add(name)
                        continue
                    if name == "embed_tokens.weight" and tensor.dtype != torch.int32:
                        yield name, tensor
                        continue
                    embed_parts[name.split(".", 1)[1]] = tensor
                    _maybe_finish_embed()
                    continue

                # 5. Split embed_q + unembed_out -> TP-sharded BF16 kv_b_proj.weight
                mkv = _RE_KV_SPLIT.match(name)
                if mkv is not None:
                    lidx = int(mkv.group(1))
                    kv_parts.setdefault(lidx, {})[f"{mkv.group(2)}.{mkv.group(3)}"] = tensor
                    _maybe_finish_kv(lidx)
                    continue

                # 6. BF16-reconstructed MLX triples (router gate, latent down/up proj)
                mbf = _RE_BF16_TRIPLE.match(name)
                if mbf is not None:
                    pref = mbf.group(1)
                    kind = mbf.group(4)
                    if kind == "weight" and tensor.dtype != torch.int32:
                        yield name, tensor
                        continue
                    bf16_parts.setdefault(pref, {})[kind] = tensor
                    _maybe_finish_bf16_triple(pref)
                    continue

                # 7. Stacked MXFP4 routed experts -> StrixMlxMxfp4MoEMethod w13/w2 uint8 params
                msw = _RE_SWITCH.match(name)
                if msw is not None:
                    lidx = int(msw.group(1))
                    proj = msw.group(2)
                    kind = msw.group(3)  # weight | scales
                    suffix = "weight" if kind == "weight" else "weight_scale"
                    t_u8 = tensor.view(torch.uint8) if tensor.dtype == torch.int32 else tensor
                    if proj in ("gate_proj", "up_proj"):
                        pname = f"layers.{lidx}.block_sparse_moe.experts.routed_experts.w13_{suffix}"
                        if pname not in params_dict:
                            pname = f"layers.{lidx}.block_sparse_moe.experts.w13_{suffix}"
                        param = params_dict[pname]
                        i_tp = param.data.shape[1] // 2
                        sl = slice(tp_rank * i_tp, (tp_rank + 1) * i_tp)
                        dst = param.data[:, :i_tp, :] if proj == "gate_proj" else param.data[:, i_tp:, :]
                        dst.copy_(t_u8[:, sl, :].to(device=dst.device, dtype=dst.dtype))
                        extra_loaded.add(pname)
                    else:  # down_proj
                        pname = f"layers.{lidx}.block_sparse_moe.experts.routed_experts.w2_{suffix}"
                        if pname not in params_dict:
                            pname = f"layers.{lidx}.block_sparse_moe.experts.w2_{suffix}"
                        param = params_dict[pname]
                        k_tp = param.data.shape[2]
                        sl = slice(tp_rank * k_tp, (tp_rank + 1) * k_tp)
                        param.data.copy_(t_u8[:, :, sl].to(device=param.device, dtype=param.dtype))
                        extra_loaded.add(pname)
                    continue

                yield name, tensor

        loaded = orig_mdl_load(self, _filter_weights())
        loaded.update(extra_loaded)
        return loaded

    _mdl_load_weights._strix_kimi_k31 = True  # type: ignore[attr-defined]
    mdl_cls.load_weights = _mdl_load_weights
    logger.info("vllm_strix: registered MLX-MXFP4 loader on KimiK3ForConditionalGeneration / KimiLinearModel")


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_STRIX_KIMI_K31", "1") == "0":
        return
    _REGISTERED = True
    from vllm_strix.glm53_reap import (
        _patch_deepseek_v32_indexer,
        _patch_sparse_mla_adaptive_verification,
    )

    _patch_deepseek_v32_indexer()
    _patch_sparse_mla_adaptive_verification()
    _patch_kimi_k31_loader()
