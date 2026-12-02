# SPDX-License-Identifier: Apache-2.0
"""ROCm / gfx1151 adapter for full GLM-5.3 REAP MLX-4bit (`GlmMoeDsaForCausalLM`).

1. Lifts the gfx950/AITER-only gate in `SparseAttnIndexer.forward_hip` on gfx1151 and wires
   `vllm-strix`'s native WMMA paged FP8 MQA indexer (`strix::indexer_logits`) + Triton WMMA
   prefill MQA logits + native HIP WMMA sparse MLA (`strix::sparse_mla_bf16`).
2. Wraps `DeepseekV32ForCausalLM.load_weights` / `DeepseekV32Model.load_weights` to load
   MLX affine 4-bit checkpoints (`pipenetwork/GLM-5.3-REAP*-MLX-4bit`) directly with zero
   disk conversion:
   - Zero-copy `uint32 -> int32` bit view for all MLX packed 4-bit weights (dense, MoE, `lm_head`)
   - TP-sharded fast loading of stacked `mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`
   - On-the-fly TP-sharded BF16 reconstruction of `embed_tokens` and `kv_b_proj` (from MLX's
     split `embed_q` + `unembed_out`)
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
    r"^layers\.(\d+)\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)
_RE_KV_SPLIT = re.compile(
    r"^layers\.(\d+)\.self_attn\.(embed_q|unembed_out)\.(weight|scales|biases)$"
)


def _patch_deepseek_v32_indexer() -> None:
    """Lift AITER/gfx950-only gate in SparseAttnIndexer.forward_hip on gfx1151."""
    try:
        from vllm.model_executor.layers import sparse_attn_indexer as sai
    except ImportError:
        return

    from vllm_strix.ds41.patches import patch_indexer_logits
    from vllm_strix.hy4flash import _patch_sparse_mla_backend

    patch_indexer_logits()
    _patch_sparse_mla_backend()

    cls = getattr(sai, "SparseAttnIndexer", None)
    if cls is None or getattr(cls.forward_hip, "_strix_glm53_reap", False):
        return

    from vllm.utils.torch_utils import _encode_layer_name

    def _forward_hip_gfx1151(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ):
        assert not self.use_fp4_cache, "AMD platform doesn't support fp4 cache yet"
        assert isinstance(q_quant, torch.Tensor), (
            "AMD sparse_attn_indexer expects a single FP8 q_quant tensor"
        )
        return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q_quant,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            skip_k_cache_insert=self.skip_k_cache_insert,
            compress_ratio=self.compress_ratio,
            candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size,
            candidate_write=self.candidate_write,
            use_pcp=self.use_pcp,
            pcp_shard_decode_requests=self.pcp_shard_decode_requests,
            cache_layout=self.cache_layout,
            dcp_rank=self.dcp_rank,
            dcp_world_size=self.dcp_world_size,
            cp_interleave=self._parallel_config.cp_kv_cache_interleave_size,
        )

    _forward_hip_gfx1151._strix_glm53_reap = True  # type: ignore[attr-defined]
    cls.forward_hip = _forward_hip_gfx1151
    logger.info("vllm_strix: patched SparseAttnIndexer.forward_hip for gfx1151")


def _patch_sparse_mla_adaptive_verification() -> None:
    """Enable Adaptive Verification (e.g. DSpark k=8) on ROCM_AITER_MLA_SPARSE +
    DeepseekV32IndexerBackend on stock upstream vLLM without patching vLLM core."""
    try:
        from vllm.platforms import current_platform
        from vllm.v1.attention.backend import AttentionCGSupport
        from vllm.v1.attention.backends.mla import indexer as dsa_idx
        from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as rms
    except ImportError:
        return

    # 1. DeepseekV32IndexerBackend: allow device/CPU query-len mismatch on ROCm
    idx_cls = getattr(dsa_idx, "DeepseekV32IndexerBackend", None)
    if idx_cls is not None and not getattr(idx_cls, "_strix_adaptive_ver", False):
        orig_idx_sup = idx_cls.supports_device_cpu_query_lens_mismatch.__func__

        @classmethod  # type: ignore[misc]
        def _idx_supports_mismatch(cls) -> bool:
            return bool(current_platform.is_rocm() or orig_idx_sup(cls))

        idx_cls.supports_device_cpu_query_lens_mismatch = _idx_supports_mismatch
        idx_cls._strix_adaptive_ver = True  # type: ignore[attr-defined]

    # 2. ROCMAiterMLASparseBackend: allow device/CPU query-len mismatch
    be_cls = getattr(rms, "ROCMAiterMLASparseBackend", None)
    if be_cls is not None and not getattr(be_cls, "_strix_adaptive_ver", False):
        be_cls.supports_device_cpu_query_lens_mismatch = classmethod(lambda cls: True)
        be_cls._strix_adaptive_ver = True  # type: ignore[attr-defined]

    # 3. ROCMAiterMLASparseMetadataBuilder: FULL cudagraph + GPU-side req_id_per_token
    mb_cls = getattr(rms, "ROCMAiterMLASparseMetadataBuilder", None)
    if mb_cls is not None and not getattr(mb_cls, "_strix_adaptive_ver", False):
        @classmethod  # type: ignore[misc]
        def _get_cg_support(cls, vllm_config, kv_cache_spec):
            spec_cfg = vllm_config.speculative_config
            if (
                spec_cfg is not None
                and getattr(spec_cfg, "enable_adaptive_verification", False)
                and vllm_config.parallel_config.decode_context_parallel_size == 1
            ):
                return AttentionCGSupport.ALWAYS
            return cls._cudagraph_support

        @classmethod  # type: ignore[misc]
        def _get_varlen_max_qlen(cls, vllm_config, kv_cache_spec):
            spec_cfg = vllm_config.speculative_config
            if (
                spec_cfg is not None
                and getattr(spec_cfg, "enable_adaptive_verification", False)
                and vllm_config.parallel_config.decode_context_parallel_size == 1
            ):
                return 1 + vllm_config.num_speculative_tokens
            return None

        orig_build = mb_cls.build

        @wraps(orig_build)
        def _build_adaptive(self, common_prefix_len, common_attn_metadata, fast_build: bool = False):
            meta = orig_build(self, common_prefix_len, common_attn_metadata, fast_build=fast_build)
            spec_cfg = self.vllm_config.speculative_config
            dcp = self.vllm_config.parallel_config.decode_context_parallel_size > 1
            if (
                spec_cfg is not None
                and getattr(spec_cfg, "enable_adaptive_verification", False)
                and not dcp
                and getattr(meta, "num_prefills", 0) == 0
                and getattr(meta, "decode", None) is not None
            ):
                num_reqs = int(common_attn_metadata.num_reqs)
                num_tokens = int(common_attn_metadata.num_actual_tokens)
                if num_tokens > 0 and num_reqs > 0:
                    q_end = common_attn_metadata.query_start_loc[1 : num_reqs + 1]
                    row_ids = torch.arange(num_tokens, device=self.device, dtype=torch.int32)
                    req_ids_gpu = (
                        (row_ids[:, None] >= q_end[None, :])
                        .sum(dim=1, dtype=torch.int32)
                        .clamp(max=max(0, num_reqs - 1))
                    )
                    self.req_id_per_token_buffer[:num_tokens].copy_(req_ids_gpu)
            return meta

        mb_cls.get_cudagraph_support = _get_cg_support
        mb_cls.get_varlen_cudagraph_max_query_len = _get_varlen_max_qlen
        mb_cls.build = _build_adaptive
        mb_cls._strix_adaptive_ver = True  # type: ignore[attr-defined]
        logger.info("vllm_strix: enabled Adaptive Verification runtime patch on ROCM_AITER_MLA_SPARSE")


def _patch_deepseek_v32_mlx4_loader() -> None:
    """Enable zero-copy MLX-4bit loading on DeepseekV32ForCausalLM / DeepseekV32Model."""
    try:
        from vllm.models.deepseek_v32.amd import model as dsv32_amd
    except ImportError:
        return

    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm_strix.quant.mlx4 import dequant_mlx4_to_bf16

    # 1. Wrap DeepseekV32ForCausalLM.load_weights to zero-copy cast uint32 -> int32
    #    (covers lm_head.weight as well as all model.* weights).
    lm_cls = dsv32_amd.DeepseekV32ForCausalLM
    if not getattr(lm_cls.load_weights, "_strix_mlx4", False):
        orig_lm_load = lm_cls.load_weights

        @wraps(orig_lm_load)
        def _lm_load_weights(
            self, weights: Iterable[tuple[str, torch.Tensor]]
        ) -> set[str]:
            def _cast_u32(it):
                for name, tensor in it:
                    if tensor.dtype == torch.uint32:
                        tensor = tensor.view(torch.int32)
                    yield name, tensor

            loaded = orig_lm_load(self, _cast_u32(weights))
            mdl = getattr(self, "model", None)
            if mdl is not None:
                rem_emb = getattr(mdl, "_strix_embed_parts", None)
                rem_kv = getattr(mdl, "_strix_kv_parts", None)
                if rem_emb:
                    raise RuntimeError(
                        f"Incomplete MLX-4bit embed_tokens parts after load: {sorted(rem_emb.keys())}"
                    )
                if rem_kv:
                    raise RuntimeError(
                        f"Incomplete MLX-4bit kv_b_proj parts after load: "
                        f"{ {k: sorted(v.keys()) for k, v in rem_kv.items()} }"
                    )
                if hasattr(mdl, "_strix_embed_parts"):
                    delattr(mdl, "_strix_embed_parts")
                if hasattr(mdl, "_strix_kv_parts"):
                    delattr(mdl, "_strix_kv_parts")
            return loaded

        _lm_load_weights._strix_mlx4 = True  # type: ignore[attr-defined]
        lm_cls.load_weights = _lm_load_weights

    # 2. Wrap DeepseekV32Model.load_weights to intercept MLX-4bit embed_tokens,
    #    split embed_q/unembed_out (-> kv_b_proj), and stacked switch_mlp experts.
    mdl_cls = dsv32_amd.DeepseekV32Model
    if getattr(mdl_cls.load_weights, "_strix_mlx4", False):
        return
    orig_mdl_load = mdl_cls.load_weights

    @wraps(orig_mdl_load)
    def _mdl_load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        params_dict = dict(self.named_parameters())
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        num_heads = int(self.config.num_attention_heads)
        heads_per_rank = num_heads // tp_size
        h0 = tp_rank * heads_per_rank
        h1 = h0 + heads_per_rank
        kv_lora_rank = int(self.config.kv_lora_rank)
        group_size = int(
            (getattr(self.config, "quantization_config", None) or {}).get("group_size", 64)
        )

        extra_loaded: set[str] = set()
        # Persist across repeated AutoWeightsLoader._groupby_prefix calls when a shard
        # interleaves `lm_head.*` between `model.*` tensors (e.g. data_offsets order).
        embed_parts: dict[str, torch.Tensor] = getattr(self, "_strix_embed_parts", None)
        if embed_parts is None:
            embed_parts = {}
            self._strix_embed_parts = embed_parts
        kv_parts: dict[int, dict[str, torch.Tensor]] = getattr(self, "_strix_kv_parts", None)
        if kv_parts is None:
            kv_parts = {}
            self._strix_kv_parts = kv_parts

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
            # Slice to local TP vocab shard before dequantizing
            w_loc = w[v0:v1].to(device=param.device)
            s_loc = s[v0:v1].to(device=param.device, dtype=torch.bfloat16)
            b_loc = b[v0:v1].to(device=param.device, dtype=torch.bfloat16)
            bf = dequant_mlx4_to_bf16(w_loc, s_loc, b_loc, group_size=group_size)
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
            # Slice local TP heads [h0:h1] BEFORE dequantizing
            wk = dequant_mlx4_to_bf16(
                parts["embed_q.weight"][h0:h1].to(dev),
                parts["embed_q.scales"][h0:h1].to(dev, dtype=torch.bfloat16),
                parts["embed_q.biases"][h0:h1].to(dev, dtype=torch.bfloat16),
                group_size=group_size,
            )  # [H_local, kv_lora_rank, qk_nope_head_dim]
            wv = dequant_mlx4_to_bf16(
                parts["unembed_out.weight"][h0:h1].to(dev),
                parts["unembed_out.scales"][h0:h1].to(dev, dtype=torch.bfloat16),
                parts["unembed_out.biases"][h0:h1].to(dev, dtype=torch.bfloat16),
                group_size=group_size,
            )  # [H_local, v_head_dim, kv_lora_rank]
            kv_b = torch.cat([wk.transpose(-1, -2), wv], dim=1).reshape(-1, kv_lora_rank)
            assert kv_b.shape == param.data.shape, (
                f"kv_b_proj shape mismatch layer {layer_idx}: {kv_b.shape} vs {param.data.shape}"
            )
            param.data.copy_(kv_b.to(param.dtype))
            extra_loaded.add(pname)

        def _filter_weights():
            for name, tensor in weights:
                if tensor.dtype == torch.uint32:
                    tensor = tensor.view(torch.int32)

                # 1. Quantized embed_tokens -> BF16
                if name in ("embed_tokens.weight", "embed_tokens.scales", "embed_tokens.biases"):
                    if name == "embed_tokens.weight" and tensor.dtype != torch.int32:
                        # Standard unquantized BF16 checkpoint: pass through untouched
                        yield name, tensor
                        continue
                    embed_parts[name.split(".", 1)[1]] = tensor
                    _maybe_finish_embed()
                    continue

                # 2. MLX split embed_q + unembed_out -> BF16 kv_b_proj.weight
                mkv = _RE_KV_SPLIT.match(name)
                if mkv is not None:
                    lidx = int(mkv.group(1))
                    key = f"{mkv.group(2)}.{mkv.group(3)}"
                    kv_parts.setdefault(lidx, {})[key] = tensor
                    _maybe_finish_kv(lidx)
                    continue

                # 3. Stacked MLX switch_mlp experts -> StrixMlx4MoEMethod w13/w2 params
                msw = _RE_SWITCH.match(name)
                if msw is not None:
                    lidx = int(msw.group(1))
                    proj = msw.group(2)
                    kind = msw.group(3)  # weight | scales | biases
                    if proj in ("gate_proj", "up_proj"):
                        pname = f"layers.{lidx}.mlp.experts.routed_experts.w13_{kind}"
                        if pname not in params_dict:
                            pname = f"layers.{lidx}.mlp.experts.w13_{kind}"
                        if pname not in params_dict:
                            raise KeyError(
                                f"StrixMlx4 MoE param not found for {name}: tried routed_experts.w13_{kind} and w13_{kind}"
                            )
                        param = params_dict[pname]
                        i_tp = param.data.shape[1] // 2
                        sl = slice(tp_rank * i_tp, (tp_rank + 1) * i_tp)
                        dst = param.data[:, :i_tp, :] if proj == "gate_proj" else param.data[:, i_tp:, :]
                        dst.copy_(tensor[:, sl, :].to(device=dst.device, dtype=dst.dtype))
                        extra_loaded.add(pname)
                    else:  # down_proj
                        pname = f"layers.{lidx}.mlp.experts.routed_experts.w2_{kind}"
                        if pname not in params_dict:
                            pname = f"layers.{lidx}.mlp.experts.w2_{kind}"
                        if pname not in params_dict:
                            raise KeyError(
                                f"StrixMlx4 MoE param not found for {name}: tried routed_experts.w2_{kind} and w2_{kind}"
                            )
                        param = params_dict[pname]
                        k_tp = param.data.shape[2]
                        sl = slice(tp_rank * k_tp, (tp_rank + 1) * k_tp)
                        param.data.copy_(tensor[:, :, sl].to(device=param.device, dtype=param.dtype))
                        extra_loaded.add(pname)
                    continue

                yield name, tensor

        loaded = orig_mdl_load(self, _filter_weights())
        loaded.update(extra_loaded)
        return loaded

    _mdl_load_weights._strix_mlx4 = True  # type: ignore[attr-defined]
    mdl_cls.load_weights = _mdl_load_weights
    logger.info("vllm_strix: registered MLX-4bit loader on DeepseekV32Model / GlmMoeDsaForCausalLM")


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_STRIX_GLM53_REAP", "1") == "0":
        return
    _patch_deepseek_v32_indexer()
    _patch_sparse_mla_adaptive_verification()
    _patch_deepseek_v32_mlx4_loader()
    _REGISTERED = True
