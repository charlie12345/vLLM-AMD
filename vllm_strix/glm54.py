# SPDX-License-Identifier: Apache-2.0
"""ROCm / gfx1151 adapter & Loop-Aware Mixed Quantization for GLM-5.4 (`GlmLoopForCausalLM`).

1. Quantization config `strix_glm54` (`@register_quantization_config("strix_glm54")`):
   - Looped MoE layers (physical L26..53, executed 2x per token): 4-bit MXFP4 (`E2M1` + `UE8M0/32`)
     via `torch.ops.strix.moe_mxfp4` (dedup HIP decode + RDNA 3.5 WMMA / W4A4 prefill).
   - Outer MoE layers (physical L3..25, L54..77): 3-bit affine NK3 (`w = q * s + b`, `g128`)
     via `torch.ops.strix.moe_w3` (`W3_DEDUP` HIP decode + RDNA 3.5 WMMA `bfmt=4` prefill).
   - Dense FFNs (L0..2), MLA projections, DSA indexers, shared experts (75L): exact 1x32 MXFP8
     via `torch.ops.strix.w8_linear` (`kv_b_proj` dequantized to exact BF16 for `W_UK_T` / `W_UV`).
   - Embeddings, norms, router gates, loop damp gates: exact BF16/FP32 (`lm_head`: INT8 W8 optional).
   - Supports pre-sliced per-rank TP=2 local NVMe checkpoints (zero sshfs traffic!).

2. ROCm / gfx1151 dual-bank sparse MLA patch:
   - Routes `ROCMAiterMLASparseImpl.forward_sparse_bank` directly to native RDNA 3.5 WMMA
     `torch.ops.strix.sparse_mla_bf16` (returning exact `(output, natural-log lse)`) when AITER
     is disabled on gfx1151.
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
from functools import wraps
from typing import Any, Iterable

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.utils import set_weight_attrs

import vllm_strix.ops  # noqa: F401

logger = init_logger("vllm.strix.glm54")
_REGISTERED = False

_RE_LAYER_SLOT = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_RE_STACKED_EXPERT = re.compile(
    r"^(layers\.\d+\.mlp\.experts)\.(w13_weight|w13_weight_scale|w2_weight|w2_weight_scale|"
    r"w13_lo|w13_hi|w13_scale|w13_bias|w2_lo|w2_hi|w2_scale|w2_bias|"
    r"fitq_gu_streams|fitq_gu_offs|fitq_gu_codes|fitq_gu_srow|fitq_gu_out_signs|fitq_gu_units|fitq_gu_sign_in|"
    r"fitq_dn_streams|fitq_dn_offs|fitq_dn_codes|fitq_dn_srow|fitq_dn_out_signs|fitq_dn_units|fitq_dn_sign_in)$"
)


def _enabled() -> bool:
    return os.environ.get("VLLM_STRIX_QUANT", "1") != "0" and os.environ.get("VLLM_STRIX_GLM54", "1") != "0"


def _effective_to_physical(slot: int, prelude: int, loop_layers: int, cycles: int) -> int:
    first_coda = prelude + cycles * loop_layers
    if slot < prelude:
        return slot
    if slot < first_coda:
        return prelude + (slot - prelude) % loop_layers
    return slot - (cycles - 1) * loop_layers


_GLM54_DENSE4_STATS = {"gptq": 0, "rtn": 0, "mxfp8": 0}
_GLM54_CALIB: "_Glm54GptqCalib | None" = None
_GLM54_CALIB_CHECKED = False


def _glm54_dense4_mode() -> str:
    return os.environ.get("VLLM_STRIX_GLM54_DENSE4", "0").strip()


def _glm54_dense4_skip_list() -> list[str]:
    raw = os.environ.get("VLLM_STRIX_GLM54_DENSE4_SKIP", "kv_b_proj,indexer")
    return [s.strip() for s in raw.split(",") if s.strip()]


def _glm54_dense4_wanted(prefix: str, K: int) -> bool:
    m = _glm54_dense4_mode()
    if not m or m in ("0", "off", "none") or K % 128 != 0:
        return False
    return not any(sk in prefix for sk in _glm54_dense4_skip_list())


def _dequant_mxfp8_to_f32(w: torch.Tensor, s_u8: torch.Tensor, rows: slice | None = None) -> torch.Tensor:
    """Exact FP32 dequantization of 1x32 MXFP8 (E4M3FN + UE8M0), honoring padded row strides."""
    ws = w if rows is None else w[rows]
    ss = s_u8 if rows is None else s_u8[rows]
    N, K = ws.shape
    wf = ws.contiguous().float()
    exp = ss.contiguous().to(torch.int32)
    sf = torch.bitwise_left_shift(exp, 23).view(torch.float32)
    sf = torch.where(exp == 0, torch.zeros_like(sf), sf)
    return (wf.view(N, K // 32, 32) * sf.unsqueeze(-1)).reshape(N, K)


def _quantize_mxfp8_to_w4_rtn(w: torch.Tensor, s_u8: torch.Tensor, chunk_rows: int = 1024):
    """Online clipped-RTN INT4 g128 fallback from native 1x32 MXFP8."""
    from vllm_strix.ds41 import dense4

    N, _K = w.shape
    pw, pz, ps = [], [], []
    for r0 in range(0, N, chunk_rows):
        W = _dequant_mxfp8_to_f32(w, s_u8, slice(r0, min(N, r0 + chunk_rows)))
        a, b, c = dense4.quantize_rows(W)
        del W
        pw.append(a)
        pz.append(b)
        ps.append(c)
    return torch.cat(pw), torch.cat(pz), torch.cat(ps).bfloat16().contiguous()


class _Glm54GptqCalib:
    """In-process Hessian GPTQ INT4 (g128) calibrator for GLM-5.4 MXFP8 dense/MLA/shared linears.

    Region-aligned pass schedule keeps non-looped prelude (0..25), looped (26..53, 2x/token),
    and coda (82..105) slots separate so every matrix in a pass sees identical token counts
    and looped matrices calibrate jointly across cycle 0 + cycle 1 in lockstep across TP ranks.
    """

    def __init__(self, out_dir: str) -> None:
        self.dir = out_dir
        self.tokens = int(os.environ.get("VLLM_STRIX_GPTQ_TOKENS", "12288"))
        self.per = max(1, int(os.environ.get("VLLM_STRIX_GPTQ_LAYERS_PER_PASS", "10")))
        self.skip = _glm54_dense4_skip_list()

        # Build region-aligned passes over the 78 physical slots: prelude 0..25, loop 26..53, coda 82..105.
        self.passes: list[tuple[list[int], bool]] = []
        for slots, is_loop in (
            (list(range(0, 26)), False),
            (list(range(26, 54)), True),
            (list(range(82, 106)), False),
        ):
            for i in range(0, len(slots), self.per):
                self.passes.append((slots[i : i + self.per], is_loop))

        self.pass_idx = 0
        self.H: dict[str, torch.Tensor] = {}
        self.layers: dict[str, torch.nn.Module] = {}
        self.count = 0
        self._counter_calls = 0
        self.armed = False
        self._checked = 0.0
        self.rank: int | None = None
        self._active_set: set[int] = set(self.passes[0][0]) if self.passes else set()
        self._counter_slot: int = max(self.passes[0][0]) if self.passes else -1
        self._is_loop: bool = self.passes[0][1] if self.passes else False

    def _rank(self) -> int:
        if self.rank is None:
            self.rank = get_tensor_model_parallel_rank()
            os.makedirs(os.path.join(self.dir, f"r{self.rank}"), exist_ok=True)
        return self.rank

    def _is_armed(self) -> bool:
        if not self.armed and time.monotonic() - self._checked > 1.0:
            self._checked = time.monotonic()
            self.armed = os.path.exists(os.path.join(self.dir, "ARM"))
        return self.armed

    def observe(self, layer: torch.nn.Module, key: str, x: torch.Tensor) -> None:
        if (
            self.pass_idx >= len(self.passes)
            or x.shape[0] < 64
            or x.shape[-1] % 128 != 0
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        if not key or any(sk in key for sk in self.skip):
            return
        if not self._is_armed():
            return
        m = _RE_LAYER_SLOT.search(key)
        if m is None:
            return
        slot = int(m.group(1))
        if slot not in self._active_set:
            return
        xf = x.reshape(-1, x.shape[-1]).float()
        h = self.H.get(key)
        if h is None:
            h = self.H[key] = torch.zeros(
                (xf.shape[1], xf.shape[1]), dtype=torch.float32, device=x.device
            )
            self.layers[key] = layer
        h.addmm_(xf.t(), xf)
        # Count on the last projection (.down_proj) of the last slot in the pass so every
        # matrix in the pass (and both loop cycles for looped passes) completes the batch first.
        if slot == self._counter_slot and key.endswith(".down_proj"):
            self.count += xf.shape[0]
            self._counter_calls += 1
            target = self.tokens * (2 if self._is_loop else 1)
            parity_ok = (self._counter_calls % 2 == 0) if self._is_loop else True
            if self.count >= target and parity_ok:
                self._finish_pass()

    def _finish_pass(self) -> None:
        from vllm_strix.ds41 import dense4

        r = self._rank()
        slots, is_loop = self.passes[self.pass_idx]
        t0 = time.time()
        n_mat = len(self.H)
        for key, h in self.H.items():
            layer = self.layers[key]
            W = _dequant_mxfp8_to_f32(layer.weight.data, layer.strix_s)
            w4 = z4 = s4 = None
            for damp in (0.01, 0.05, 0.1):
                try:
                    w4, z4, s4 = dense4.gptq(W.clone() if damp < 0.1 else W, h, damp=damp)
                    break
                except RuntimeError as exc:
                    if damp >= 0.1:
                        raise
                    logger.warning(
                        "strix glm54 gptq: %s cholesky failed at damp=%.2f (%s), retrying higher damp",
                        key,
                        damp,
                        exc,
                    )
            assert w4 is not None and z4 is not None and s4 is not None
            torch.save(
                {
                    "w4": w4.cpu(),
                    "z4": z4.cpu(),
                    "s4": s4.cpu(),
                    "tokens": self.count,
                    "looped": is_loop,
                },
                os.path.join(self.dir, f"r{r}", f"{key}.pt"),
            )
            del W, w4, z4, s4
            torch.cuda.empty_cache()

        logger.info(
            "strix glm54 gptq: pass %d/%d slots %d..%d%s quantised (%d matrices, %d tokens) in %.1f s",
            self.pass_idx + 1,
            len(self.passes),
            slots[0],
            slots[-1],
            " [2x-loop]" if is_loop else "",
            n_mat,
            self.count,
            time.time() - t0,
        )
        self.H.clear()
        self.layers.clear()
        torch.cuda.empty_cache()
        self.pass_idx += 1
        self.count = 0
        self._counter_calls = 0
        if self.pass_idx >= len(self.passes):
            self._active_set = set()
            with open(os.path.join(self.dir, f"r{r}", "DONE"), "w") as f:
                f.write(f"{time.ctime()}\n")
            logger.info("strix glm54 gptq: calibration DONE (%d passes)", len(self.passes))
        else:
            nxt_slots, nxt_loop = self.passes[self.pass_idx]
            self._active_set = set(nxt_slots)
            self._counter_slot = max(nxt_slots)
            self._is_loop = nxt_loop
            with open(os.path.join(self.dir, f"r{r}", "PROGRESS"), "w") as f:
                f.write(f"{self.pass_idx}/{len(self.passes)}:slot{nxt_slots[0]}\n")


def _get_glm54_calib() -> _Glm54GptqCalib | None:
    global _GLM54_CALIB, _GLM54_CALIB_CHECKED
    if not _GLM54_CALIB_CHECKED:
        _GLM54_CALIB_CHECKED = True
        d = os.environ.get("VLLM_STRIX_GLM54_GPTQ_CALIB", "").strip()
        if d:
            _GLM54_CALIB = _Glm54GptqCalib(d)
    return _GLM54_CALIB


class StrixGlm54Mxfp8LinearMethod(LinearMethodBase):
    """Exact 1x32 MXFP8 (E4M3FN + UE8M0) or calibrated GPTQ INT4 g128 linear on gfx1151."""

    def __init__(self, quant_config: "StrixGlm54Config") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        N = sum(output_partition_sizes)
        K = input_size_per_partition
        assert K % 32 == 0, f"MXFP8 linear requires K % 32 == 0, got K={K}"

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        prefix = getattr(layer, "_strix_prefix", getattr(layer, "prefix", ""))

        # Skip allocating ~8.4 GiB of discarded MXFP8 tensors when calibrated GPTQ INT4 files exist
        # (eliminates ~2-3 GiB of HIP expandable-segment fragmentation and speeds up loading).
        mode = _glm54_dense4_mode()
        if (
            not getattr(layer, "_strix_is_kv_b_proj", False)
            and mode.startswith("gptq:")
            and prefix
            and _glm54_dense4_wanted(prefix, K)
        ):
            pt_path = os.path.join(mode[5:].strip(), f"r{tp_rank}", f"{prefix}.pt")
            if os.path.isfile(pt_path):
                def _noop_mxfp8(
                    param: torch.nn.Parameter,
                    loaded_weight: torch.Tensor,
                    loaded_shard_id: int | str | None = None,
                ) -> None:
                    return

                extra = dict(extra_weight_attrs)
                extra.pop("weight_loader", None)
                w_empty = torch.nn.Parameter(
                    torch.empty((0,), dtype=torch.float8_e4m3fn), requires_grad=False
                )
                s_empty = torch.nn.Parameter(
                    torch.empty((0,), dtype=torch.uint8), requires_grad=False
                )
                set_weight_attrs(w_empty, {**extra, "weight_loader": _noop_mxfp8})
                set_weight_attrs(s_empty, {**extra, "weight_loader": _noop_mxfp8})
                layer.register_parameter("weight", w_empty)
                layer.register_parameter("weight_scale_inv", s_empty)
                layer._strix_params_dtype = params_dtype
                layer._strix_gptq_direct = (pt_path, N, K)
                return

        is_row_parallel = (input_size > K)
        is_col_parallel = (output_size > N)
        is_merged = len(output_partition_sizes) > 1

        def _load_mxfp8(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: int | str | None = None,
        ) -> None:
            w = loaded_weight
            if param.dtype == torch.uint8 and w.dtype != torch.uint8:
                w = w.view(torch.uint8)
            elif param.dtype == torch.float8_e4m3fn and w.dtype == torch.uint8:
                w = w.view(torch.float8_e4m3fn)

            # Merged projections: gate_up_proj (shard 0, 1) or fused_qkv_a_proj (shard 0, 1)
            if loaded_shard_id is not None and is_merged:
                sid = int(loaded_shard_id)
                off = sum(output_partition_sizes[:sid])
                sz = output_partition_sizes[sid]
                if w.shape[0] == sz:
                    w_loc = w
                elif w.shape[0] == sz * tp_size:
                    w_loc = w[tp_rank * sz : (tp_rank + 1) * sz]
                else:
                    raise ValueError(
                        f"Unexpected merged shard shape {tuple(w.shape)} for shard {sid} (expected rows {sz} or {sz * tp_size})"
                    )
                if w_loc.shape[1] != param.data.shape[1]:
                    if w_loc.shape[1] == param.data.shape[1] * tp_size:
                        c = param.data.shape[1]
                        w_loc = w_loc[:, tp_rank * c : (tp_rank + 1) * c]
                    else:
                        raise ValueError(
                            f"Unexpected merged cols {tuple(w_loc.shape)} vs {tuple(param.data.shape)}"
                        )
                param.data[off : off + sz].copy_(w_loc)
                return

            # Pre-sliced or replicated exact match
            if w.shape == param.data.shape:
                param.data.copy_(w)
                return

            # Unsharded fallback slicing
            if is_col_parallel and w.shape[0] == param.data.shape[0] * tp_size:
                r = param.data.shape[0]
                param.data.copy_(w[tp_rank * r : (tp_rank + 1) * r])
                return
            if is_row_parallel and w.shape[1] == param.data.shape[1] * tp_size:
                c = param.data.shape[1]
                param.data.copy_(w[:, tp_rank * c : (tp_rank + 1) * c])
                return
            raise ValueError(
                f"StrixGlm54Mxfp8 shape mismatch: loaded {tuple(w.shape)} vs param {tuple(param.data.shape)}"
            )

        extra = dict(extra_weight_attrs)
        extra.pop("weight_loader", None)

        weight = torch.nn.Parameter(
            torch.empty((N, K), dtype=torch.float8_e4m3fn), requires_grad=False
        )
        scale = torch.nn.Parameter(
            torch.empty((N, K // 32), dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(weight, {**extra, "weight_loader": _load_mxfp8})
        set_weight_attrs(scale, {**extra, "weight_loader": _load_mxfp8})
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale_inv", scale)
        layer._strix_params_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_strix_glm54_processed", False):
            return
        layer._strix_glm54_processed = True

        direct = getattr(layer, "_strix_gptq_direct", None)
        if direct is not None:
            pt_path, N, K = direct
            dev = layer.weight.device
            d = torch.load(pt_path, map_location=dev, weights_only=True)
            assert d["w4"].shape == (N, K // 2) and d["s4"].shape == (N, K // 128), (
                f"GPTQ shape mismatch for {pt_path}: {tuple(d['w4'].shape)} vs {(N, K // 2)}"
            )
            w4 = d["w4"].contiguous()
            z4 = d["z4"].to(torch.uint8).contiguous()
            s4 = d["s4"].bfloat16().contiguous()
            if os.environ.get("VLLM_STRIX_W4_PAD", "1") == "1" and w4.shape[1] % 2048 == 0:
                Kb = w4.shape[1]
                padded = torch.empty((N, Kb + 128), dtype=w4.dtype, device=w4.device)
                padded[:, :Kb].copy_(w4)
                w4 = padded[:, :Kb]
            layer.strix_w4 = w4
            layer.strix_z4 = z4
            layer.strix_s4 = s4
            layer.strix_s = None
            layer.weight_scale_inv = None
            _GLM54_DENSE4_STATS["gptq"] += 1
            logger.info_once(
                "strix glm54 dense4: direct zero-spike GPTQ INT4 g128 strix::w4_linear active (mode=%s, skip=%s, pad=%s)",
                _glm54_dense4_mode(),
                ",".join(_glm54_dense4_skip_list()),
                os.environ.get("VLLM_STRIX_W4_PAD", "1"),
            )
            return

        w = layer.weight.data
        s = layer.weight_scale_inv.data
        if s.dtype != torch.uint8:
            s = s.view(torch.uint8)
        assert w.dtype == torch.float8_e4m3fn and s.dtype == torch.uint8, (w.dtype, s.dtype)
        N, K = w.shape
        assert s.shape == (N, K // 32), (tuple(s.shape), N, K)

        # kv_b_proj is split into BF16 W_UK_T / W_UV by DeepseekV32MLAAttention.process_weights_after_loading.
        # Dequantize it cleanly in place and mark as UnquantizedLinearMethod so split_kv_b_proj works natively.
        if getattr(layer, "is_mla_kv_b_proj", False) or getattr(layer, "_strix_is_kv_b_proj", False):
            pdt = getattr(layer, "_strix_params_dtype", torch.bfloat16)
            bf = _dequant_mxfp8_to_f32(w, s).to(pdt).contiguous()
            del w, s
            layer.weight_scale_inv = None
            layer.weight = torch.nn.Parameter(bf, requires_grad=False)
            layer.quant_method = UnquantizedLinearMethod()
            torch.cuda.empty_cache()
            return

        prefix = getattr(layer, "_strix_prefix", getattr(layer, "prefix", ""))

        # Opt-in calibrated GPTQ INT4 (or online clipped-RTN INT4) dense/MLA/shared projections
        # (VLLM_STRIX_GLM54_DENSE4=gptq:<dir> or rtn; default skips kv_b_proj & indexer).
        if _glm54_dense4_wanted(prefix, K):
            mode = _glm54_dense4_mode()
            loaded = None
            if mode.startswith("gptq:") and prefix:
                tp_rank = get_tensor_model_parallel_rank()
                pt_path = os.path.join(mode[5:].strip(), f"r{tp_rank}", f"{prefix}.pt")
                if os.path.isfile(pt_path):
                    d = torch.load(pt_path, map_location=w.device, weights_only=True)
                    if d["w4"].shape == (N, K // 2) and d["s4"].shape == (N, K // 128):
                        loaded = (
                            d["w4"].contiguous(),
                            d["z4"].to(torch.uint8).contiguous(),
                            d["s4"].bfloat16().contiguous(),
                        )
            if loaded is not None:
                w4, z4, s4 = loaded
                _GLM54_DENSE4_STATS["gptq"] += 1
            else:
                w4, z4, s4 = _quantize_mxfp8_to_w4_rtn(w, s)
                _GLM54_DENSE4_STATS["rtn"] += 1
                if mode.startswith("gptq:"):
                    logger.warning("strix glm54 dense4: missing GPTQ file for %s, fell back to RTN", prefix)
            if os.environ.get("VLLM_STRIX_W4_PAD", "1") == "1" and w4.shape[1] % 2048 == 0:
                Kb = w4.shape[1]
                padded = torch.empty((N, Kb + 128), dtype=w4.dtype, device=w4.device)
                padded[:, :Kb].copy_(w4)
                w4 = padded[:, :Kb]
            layer.strix_w4 = w4
            layer.strix_z4 = z4
            layer.strix_s4 = s4
            layer.strix_s = None
            layer.weight_scale_inv = None
            w_dtype, w_dev = w.dtype, w.device
            del w, s
            layer.weight = torch.nn.Parameter(
                torch.empty((0,), dtype=w_dtype, device=w_dev), requires_grad=False
            )
            if N * K >= 8_000_000:
                torch.cuda.empty_cache()
            logger.info_once(
                "strix glm54 dense4: INT4 g128 strix::w4_linear active (mode=%s, skip=%s, pad=%s)",
                mode,
                ",".join(_glm54_dense4_skip_list()),
                os.environ.get("VLLM_STRIX_W4_PAD", "1"),
            )
            return

        # Native uint8 E8M0 1x32 scales (smode=3): zero FP32 expansion (saves ~1.1 GiB/rank)
        # and enables +128B row padding (W8_PAD=1, +25% bandwidth on K%2048==0).
        _GLM54_DENSE4_STATS["mxfp8"] += 1
        layer.strix_s = s.contiguous()
        layer._strix_calib = _get_glm54_calib()
        layer.weight_scale_inv = None
        if os.environ.get("VLLM_STRIX_W8_PAD", "1") == "1" and K % 2048 == 0:
            padded = torch.empty((N, K + 128), dtype=w.dtype, device=w.device)
            padded[:, :K].copy_(w)
            layer.weight = torch.nn.Parameter(padded[:, :K], requires_grad=False)
            del w
            if N * K >= 16_000_000:
                torch.cuda.empty_cache()
        logger.info_once(
            "strix glm54 MXFP8: native uint8 E8M0 strix::w8_linear (smode=3, bk=32, pad=%s)",
            os.environ.get("VLLM_STRIX_W8_PAD", "1"),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = getattr(layer, "_strix_calib", None)
        if c is not None and getattr(layer, "strix_s", None) is not None:
            c.observe(layer, getattr(layer, "_strix_prefix", getattr(layer, "prefix", "")), x)
        if getattr(layer, "strix_w4", None) is not None:
            if bias is not None and bias.dtype != x.dtype:
                bias = bias.to(x.dtype)
            return torch.ops.strix.w4_linear(
                x, layer.strix_w4, layer.strix_s4, layer.strix_z4, 2, 128, bias
            )
        return torch.ops.strix.w8_linear(
            x, layer.weight, 0, layer.strix_s, 3, 1, 32, bias
        )


class StrixGlm54Mxfp4MoEMethod(FusedMoEMethodBase):
    """Gated SiLU MXFP4 (E2M1 + UE8M0/32) routed experts for GLM-5.4 looped layers (L26..53)."""

    def __init__(self, quant_config: "StrixGlm54Config", moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        self.quant_config = quant_config

    def maybe_roundup_sizes(
        self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
    ):
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        E, H, I = num_experts, hidden_size, intermediate_size_per_partition
        assert H % 64 == 0 and I % 32 == 0, (H, I)
        for name, shape in (
            ("w13_weight", (E, 2 * I, H // 2)),
            ("w13_weight_scale", (E, 2 * I, H // 32)),
            ("w2_weight", (E, H, I // 2)),
            ("w2_weight_scale", (E, H, I // 32)),
        ):
            p = torch.nn.Parameter(torch.empty(shape, dtype=torch.uint8), requires_grad=False)
            layer.register_parameter(name, p)
        layer.params_dtype = params_dtype
        logger.info_once(
            "strix glm54 MoE (MXFP4 looped): E=%d H=%d I=%d/rank (dedup HIP + WMMA/W4A4 prefill)",
            E, H, I,
        )

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig | None:
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: torch.nn.Module | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        return torch.ops.strix.moe_mxfp4(
            x,
            topk_weights,
            topk_ids,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            layer.expert_map,
            0.0,
            0.0,
            0.0,
            False,
        )


class StrixGlm54Nk3MoEMethod(FusedMoEMethodBase):
    """Gated SiLU 3-bit affine NK3 (w = q * s + b) routed experts for GLM-5.4 prelude/coda layers."""

    def __init__(self, quant_config: "StrixGlm54Config", moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.group_size = int(quant_config.nk3_group_size)
        assert self.group_size % 64 == 0, f"NK3 requires group_size % 64 == 0, got {self.group_size}"

    def maybe_roundup_sizes(
        self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
    ):
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        E, H, I, G = num_experts, hidden_size, intermediate_size_per_partition, self.group_size
        assert H % G == 0 and I % G == 0, (H, I, G)
        for name, shape, dt in (
            ("w13_lo", (E, 2 * I, H // 4), torch.uint8),
            ("w13_hi", (E, 2 * I, H // 8), torch.uint8),
            ("w13_scale", (E, 2 * I, H // G), params_dtype),
            ("w13_bias", (E, 2 * I, H // G), params_dtype),
            ("w2_lo", (E, H, I // 4), torch.uint8),
            ("w2_hi", (E, H, I // 8), torch.uint8),
            ("w2_scale", (E, H, I // G), params_dtype),
            ("w2_bias", (E, H, I // G), params_dtype),
        ):
            p = torch.nn.Parameter(torch.empty(shape, dtype=dt), requires_grad=False)
            layer.register_parameter(name, p)
        layer.params_dtype = params_dtype
        logger.info_once(
            "strix glm54 MoE (NK3 affine g%d outer): E=%d H=%d I=%d/rank (W3_DEDUP HIP + WMMA bfmt=4)",
            G, E, H, I,
        )

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig | None:
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: torch.nn.Module | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        return torch.ops.strix.moe_w3(
            x,
            topk_weights,
            topk_ids,
            layer.w13_lo,
            layer.w13_hi,
            layer.w13_scale,
            None,
            layer.w2_lo,
            layer.w2_hi,
            layer.w2_scale,
            None,
            layer.expert_map,
            self.group_size,
            layer.w13_bias,
            layer.w2_bias,
        )


class StrixGlm54FitqMoEMethod(FusedMoEMethodBase):
    """Native gfx1151 FITQ (t2..t6 trellis, sudot4 decode + iu8 WMMA prefill) routed experts for GLM-5.4."""

    def __init__(self, quant_config: "StrixGlm54Config", moe: FusedMoEConfig, spec: dict[str, Any]) -> None:
        super().__init__(moe)
        from vllm_strix.fitq import CODE_ID, CODE_META

        self.quant_config = quant_config
        self.spec = dict(spec)
        gu_code = str(spec.get("gu_code", "t2p5"))
        dn_code = str(spec.get("dn_code", "t3"))
        self.gu_homog = CODE_ID[gu_code] if gu_code in CODE_ID else -1
        self.dn_homog = CODE_ID[dn_code] if dn_code in CODE_ID else -1
        self.gu_w = CODE_META[gu_code][0] if gu_code in CODE_META else 0
        self.dn_w = CODE_META[dn_code][0] if dn_code in CODE_META else 0
        self.gu_stream_words = int(spec.get("gu_stream_words", 0))
        self.dn_stream_words = int(spec.get("dn_stream_words", 0))
        self.gu_rot_in = int(spec.get("gu_rot_in", 1024))
        self.gu_rot_out = int(spec.get("gu_rot_out", 128))
        self.dn_rot_in = int(spec.get("dn_rot_in", 128))
        self.dn_rot_out = int(spec.get("dn_rot_out", 128))

    def maybe_roundup_sizes(
        self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
    ):
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        E, H, I = num_experts, hidden_size, intermediate_size_per_partition
        assert H % 16 == 0 and I % 16 == 0, (H, I)
        gu_words = self.gu_stream_words or (E * ((2 * I) // 16) * (H // 16) * self.gu_w)
        dn_words = self.dn_stream_words or (E * (H // 16) * (I // 16) * self.dn_w)
        assert gu_words > 0 and dn_words > 0, (gu_words, dn_words, self.spec)

        specs: list[tuple[str, tuple[int, ...], torch.dtype]] = [
            ("fitq_gu_streams", (gu_words,), torch.int32),
            ("fitq_gu_offs", (E,), torch.int64),
            ("fitq_gu_codes", (E,), torch.int32),
            ("fitq_gu_srow", (E, 2 * I), torch.float16),
            ("fitq_gu_units", (E,), torch.float32),
            ("fitq_dn_streams", (dn_words,), torch.int32),
            ("fitq_dn_offs", (E,), torch.int64),
            ("fitq_dn_codes", (E,), torch.int32),
            ("fitq_dn_srow", (E, H), torch.float16),
            ("fitq_dn_units", (E,), torch.float32),
        ]
        if self.gu_rot_out > 1:
            specs.append(("fitq_gu_out_signs", (E, (2 * I) // 32), torch.int32))
        if self.gu_rot_in > 1:
            specs.append(("fitq_gu_sign_in", (H // 32,), torch.int32))
        if self.dn_rot_out > 1:
            specs.append(("fitq_dn_out_signs", (E, H // 32), torch.int32))
        if self.dn_rot_in > 1:
            specs.append(("fitq_dn_sign_in", (E, I // 32), torch.int32))

        for name, shape, dt in specs:
            p = torch.nn.Parameter(torch.empty(shape, dtype=dt), requires_grad=False)
            layer.register_parameter(name, p)
        layer.params_dtype = params_dtype
        logger.info_once(
            "strix glm54 MoE (FITQ gu=%s dn=%s rot=(%d,%d)/(%d,%d)): E=%d H=%d I=%d/rank (sudot4 + iu8 WMMA)",
            self.spec.get("gu_code", "mixed"),
            self.spec.get("dn_code", "mixed"),
            self.gu_rot_in,
            self.gu_rot_out,
            self.dn_rot_in,
            self.dn_rot_out,
            E,
            H,
            I,
        )

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig | None:
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: torch.nn.Module | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        return torch.ops.strix.fitq_moe(
            x,
            topk_weights,
            topk_ids,
            layer.fitq_gu_streams,
            layer.fitq_gu_offs,
            layer.fitq_gu_codes,
            layer.fitq_gu_srow,
            getattr(layer, "fitq_gu_out_signs", None),
            layer.fitq_gu_units,
            getattr(layer, "fitq_gu_sign_in", None),
            self.gu_rot_in,
            self.gu_rot_out,
            self.gu_homog,
            layer.fitq_dn_streams,
            layer.fitq_dn_offs,
            layer.fitq_dn_codes,
            layer.fitq_dn_srow,
            getattr(layer, "fitq_dn_out_signs", None),
            layer.fitq_dn_units,
            getattr(layer, "fitq_dn_sign_in", None),
            self.dn_rot_in,
            self.dn_rot_out,
            self.dn_homog,
            int(layer.fitq_gu_offs.shape[0]),
            0,
            0.0,
            0.0,
            True,
        )


@register_quantization_config("strix_glm54")
class StrixGlm54Config(QuantizationConfig):
    """ROCm gfx1151 Loop-Aware Mixed / FITQ Quantization config for GLM-5.4."""

    def __init__(
        self,
        mxfp4_layers: list[int] | None = None,
        fitq_layers: dict[int, dict[str, Any]] | None = None,
        nk3_group_size: int = 128,
        loop_prelude_layers: int = 26,
        loop_layers: int = 28,
        loop_cycles: int = 2,
        pre_sliced_tp: int = 2,
        ignored_layers: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.fitq_layers: dict[int, dict[str, Any]] = {
            int(k): dict(v) for k, v in (fitq_layers or {}).items()
        }
        self.mxfp4_layers = set(
            ([] if self.fitq_layers else range(loop_prelude_layers, loop_prelude_layers + loop_layers))
            if mxfp4_layers is None
            else [int(x) for x in mxfp4_layers]
        )
        self.nk3_group_size = int(nk3_group_size)
        self.loop_prelude_layers = int(loop_prelude_layers)
        self.loop_layers = int(loop_layers)
        self.loop_cycles = int(loop_cycles)
        self.pre_sliced_tp = int(pre_sliced_tp)
        self.ignored_layers = list(ignored_layers or [])

    @classmethod
    def get_name(cls):
        return "strix_glm54"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "StrixGlm54Config":
        raw_fitq = config.get("fitq_layers")
        fitq_map: dict[int, dict[str, Any]] | None = None
        if isinstance(raw_fitq, dict):
            fitq_map = {int(k): dict(v) for k, v in raw_fitq.items()}
        elif isinstance(raw_fitq, list):
            default_spec = dict(
                config.get("fitq_default")
                or {"gu_code": "t2p5", "dn_code": "t3", "gu_rot_in": 1024, "gu_rot_out": 128, "dn_rot_in": 128, "dn_rot_out": 128}
            )
            fitq_map = {int(k): dict(default_spec) for k in raw_fitq}
        return cls(
            mxfp4_layers=config.get("mxfp4_layers"),
            fitq_layers=fitq_map,
            nk3_group_size=int(config.get("nk3_group_size", 128)),
            loop_prelude_layers=int(config.get("loop_prelude_layers", 26)),
            loop_layers=int(config.get("loop_layers", 28)),
            loop_cycles=int(config.get("loop_cycles", 2)),
            pre_sliced_tp=int(config.get("pre_sliced_tp", 2)),
            ignored_layers=list(
                config.get("ignored_layers")
                or config.get("modules_to_not_convert")
                or []
            ),
        )

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        if not _enabled():
            return None
        from vllm_strix.platform import _has_gfx1151

        if not _has_gfx1151():
            return None
        qm = str(hf_quant_cfg.get("quant_method", "")).lower()
        if qm == "strix_glm54":
            return "strix_glm54"
        return None

    def _physical_layer(self, prefix: str) -> int | None:
        m = _RE_LAYER_SLOT.search(prefix)
        if m is None:
            return None
        slot = int(m.group(1))
        return _effective_to_physical(
            slot, self.loop_prelude_layers, self.loop_layers, self.loop_cycles
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, ParallelLMHead):
            if os.environ.get("VLLM_STRIX_LMHEAD_W8", "1") == "1":
                from vllm_strix.quant.w8 import StrixInt8LMHeadMethod

                return StrixInt8LMHeadMethod()
            return UnquantizedEmbeddingMethod()

        if (
            prefix.endswith(".mlp.gate")
            or prefix.endswith(".indexer.weights_proj")
            or "loop_damp_gates" in prefix
            or "loop_region_gate" in prefix
            or "embed_tokens" in prefix
            or any(prefix == ig or prefix.endswith(ig) for ig in self.ignored_layers)
        ):
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None

        if isinstance(layer, RoutedExperts) or (
            layer.__class__.__name__ == "FusedMoE" and hasattr(layer, "moe_config")
        ):
            phys = self._physical_layer(prefix)
            if phys is not None and phys in self.fitq_layers:
                return StrixGlm54FitqMoEMethod(self, layer.moe_config, self.fitq_layers[phys])
            if phys is not None and phys in self.mxfp4_layers:
                return StrixGlm54Mxfp4MoEMethod(self, layer.moe_config)
            return StrixGlm54Nk3MoEMethod(self, layer.moe_config)

        if isinstance(layer, LinearBase):
            layer._strix_prefix = prefix  # type: ignore[attr-defined]
            if "kv_b_proj" in prefix:
                layer._strix_is_kv_b_proj = True  # type: ignore[attr-defined]
            k_in = getattr(layer, "input_size_per_partition", getattr(layer, "input_size", 0))
            if k_in % 32 != 0:
                return UnquantizedLinearMethod()
            return StrixGlm54Mxfp8LinearMethod(self)

        return None


def _patch_glm54_sparse_banks() -> None:
    """Route ROCMAiterMLASparseImpl.forward_sparse_bank to native gfx1151 strix::sparse_mla_bf16."""
    try:
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
            ROCMAiterMLASparseImpl,
        )
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
    except ImportError:
        return

    if not hasattr(ROCMAiterMLASparseImpl, "forward_sparse_bank"):
        return
    if getattr(ROCMAiterMLASparseImpl.forward_sparse_bank, "_strix_glm54", False):
        return

    orig_forward_sparse_bank = ROCMAiterMLASparseImpl.forward_sparse_bank

    @wraps(orig_forward_sparse_bank)
    def _forward_sparse_bank_gfx1151(
        self,
        bank,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        logical_topk: torch.Tensor,
        attn_metadata,
        layer,
        *,
        kv_layer=None,
        precomputed_csr=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if rocm_aiter_ops.is_enabled():
            return orig_forward_sparse_bank(
                self,
                bank,
                q,
                kv_cache,
                logical_topk,
                attn_metadata,
                layer,
                kv_layer=kv_layer,
                precomputed_csr=precomputed_csr,
            )
        num_tokens = q.shape[0]
        out_dtype = attn_metadata.attn_out_dtype or q.dtype
        if num_tokens == 0:
            return (
                torch.empty(
                    (0, self.num_heads, self.kv_lora_rank),
                    dtype=out_dtype,
                    device=q.device,
                ),
                torch.empty((0, self.num_heads), dtype=torch.float32, device=q.device),
            )
        kv_rows, _ = flat_kv_row_view(kv_cache, attn_metadata.block_size)
        if precomputed_csr is not None:
            indptr, packed = precomputed_csr
        else:
            indptr, packed = self.build_sparse_bank_csr(
                bank, kv_cache, logical_topk, attn_metadata, unstrided=False
            )
        has_keys = (indptr[1:] > indptr[:-1]).unsqueeze(-1)
        q_in = q[:, : self.num_heads].contiguous()
        output, lse = torch.ops.strix.sparse_mla_bf16(
            q_in,
            kv_rows,
            packed,
            indptr,
            float(self.scale),
            None,
            0,
        )
        output = torch.where(has_keys.unsqueeze(-1), output, 0.0)
        lse = torch.where(has_keys, lse.float(), float("-inf"))
        return output, lse

    _forward_sparse_bank_gfx1151._strix_glm54 = True  # type: ignore[attr-defined]
    ROCMAiterMLASparseImpl.forward_sparse_bank = _forward_sparse_bank_gfx1151
    logger.info("vllm_strix: patched ROCMAiterMLASparseImpl.forward_sparse_bank for gfx1151")


def _patch_glm54_loader() -> None:
    """Support stacked packed experts & pre-sliced per-rank TP=2 weights on GlmLoopForCausalLM."""
    try:
        from vllm.models.glm_loop.amd import model as glm_loop_amd
    except ImportError:
        return

    lm_cls = glm_loop_amd.GlmLoopForCausalLM
    mdl_cls = glm_loop_amd.GlmLoopROCmModel

    # Free ~3 GiB of orphaned later-cycle MLA projection allocations immediately after model init,
    # and flush allocator cache after process_weights_after_loading (kv_b_proj + lm_head).
    if not getattr(mdl_cls.__init__, "_strix_glm54", False):
        orig_mdl_init = mdl_cls.__init__

        @wraps(orig_mdl_init)
        def _mdl_init_gc(self, *args, **kwargs):
            orig_mdl_init(self, *args, **kwargs)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        _mdl_init_gc._strix_glm54 = True  # type: ignore[attr-defined]
        mdl_cls.__init__ = _mdl_init_gc

    if not getattr(lm_cls.process_weights_after_loading, "_strix_glm54", False):
        orig_lm_proc = lm_cls.process_weights_after_loading

        @wraps(orig_lm_proc)
        def _lm_proc_gc(self, *args, **kwargs):
            res = orig_lm_proc(self, *args, **kwargs)
            # Pad BF16 MoE router gate weights by +64 bf16 (+128 B) when K % 2048 == 0
            # to eliminate 4 KiB DRAM/MALL channel aliasing across N=256 rows (zero accuracy change).
            if os.environ.get("VLLM_STRIX_GATE_PAD", "1") == "1":
                seen_gates: set[int] = set()
                n_padded = 0
                for mod in self.modules():
                    w = getattr(mod, "weight", None)
                    if (
                        mod.__class__.__name__ == "GateLinear"
                        and isinstance(w, torch.nn.Parameter)
                        and id(w) not in seen_gates
                        and w.dim() == 2
                        and w.dtype == torch.bfloat16
                        and w.shape[1] % 2048 == 0
                        and w.stride(0) == w.shape[1]
                    ):
                        seen_gates.add(id(w))
                        N_g, K_g = w.shape
                        padded = torch.empty((N_g, K_g + 64), dtype=w.dtype, device=w.device)
                        padded[:, :K_g].copy_(w.data)
                        mod.weight = torch.nn.Parameter(padded[:, :K_g], requires_grad=False)
                        n_padded += 1
                if n_padded:
                    logger.info(
                        "vllm_strix: +128B stride-padded %d BF16 GateLinear weights for gfx1151",
                        n_padded,
                    )
            if sum(_GLM54_DENSE4_STATS.values()) > 0:
                logger.info(
                    "strix glm54 linear summary: gptq_w4=%d rtn_w4=%d mxfp8=%d",
                    _GLM54_DENSE4_STATS["gptq"],
                    _GLM54_DENSE4_STATS["rtn"],
                    _GLM54_DENSE4_STATS["mxfp8"],
                )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return res

        _lm_proc_gc._strix_glm54 = True  # type: ignore[attr-defined]
        lm_cls.process_weights_after_loading = _lm_proc_gc

    if not getattr(lm_cls.load_weights, "_strix_glm54", False):
        orig_lm_load = lm_cls.load_weights

        @wraps(orig_lm_load)
        def _lm_load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            # Verify per-rank pre-sliced checkpoint marker matches this rank.
            from vllm.config import get_current_vllm_config

            model_dir = None
            try:
                model_dir = get_current_vllm_config().model_config.model
            except Exception:
                pass
            if isinstance(model_dir, str) and os.path.isdir(model_dir):
                marker = os.path.join(model_dir, "strix_tp_rank.json")
                if os.path.isfile(marker):
                    with open(marker) as f:
                        meta = json.load(f)
                    tp_rank = get_tensor_model_parallel_rank()
                    tp_size = get_tensor_model_parallel_world_size()
                    if int(meta.get("tp_rank", tp_rank)) != tp_rank or int(meta.get("tp_size", tp_size)) != tp_size:
                        raise RuntimeError(
                            f"GLM-5.4 pre-sliced checkpoint rank mismatch in {model_dir}: "
                            f"marker={meta}, runtime tp_rank={tp_rank}/{tp_size}"
                        )

            extra_loaded: set[str] = set()
            lm_head = getattr(self, "lm_head", None)

            def _intercept_head():
                for name, tensor in weights:
                    if name == "lm_head.weight" and lm_head is not None:
                        param = lm_head.weight
                        v0 = lm_head.shard_indices.org_vocab_start_index
                        v1 = lm_head.shard_indices.org_vocab_end_index
                        if tensor.shape[0] == (v1 - v0):
                            param.data[: v1 - v0].copy_(tensor.to(device=param.device, dtype=param.dtype))
                            if v1 - v0 < param.data.shape[0]:
                                param.data[v1 - v0 :].zero_()
                            extra_loaded.add("lm_head.weight")
                            continue
                    yield name, tensor

            loaded = orig_lm_load(self, _intercept_head())
            loaded.update(extra_loaded)
            # Pad BF16 MoE router gate weights by +64 bf16 (+128 B) when K % 2048 == 0
            # to eliminate 4 KiB DRAM/MALL channel aliasing across N=256 rows (zero accuracy change).
            if os.environ.get("VLLM_STRIX_GATE_PAD", "1") == "1":
                seen_gates: set[int] = set()
                n_padded = 0
                for mod in self.modules():
                    w = getattr(mod, "weight", None)
                    if (
                        mod.__class__.__name__ == "GateLinear"
                        and isinstance(w, torch.nn.Parameter)
                        and id(w) not in seen_gates
                        and w.dim() == 2
                        and w.dtype == torch.bfloat16
                        and w.shape[1] % 2048 == 0
                        and w.stride(0) == w.shape[1]
                    ):
                        seen_gates.add(id(w))
                        N_g, K_g = w.shape
                        padded = torch.empty((N_g, K_g + 64), dtype=w.dtype, device=w.device)
                        padded[:, :K_g].copy_(w.data)
                        mod.weight = torch.nn.Parameter(padded[:, :K_g], requires_grad=False)
                        n_padded += 1
                if n_padded:
                    logger.info(
                        "vllm_strix: +128B stride-padded %d BF16 GateLinear weights for gfx1151",
                        n_padded,
                    )
            return loaded

        _lm_load_weights._strix_glm54 = True  # type: ignore[attr-defined]
        lm_cls.load_weights = _lm_load_weights

    if getattr(mdl_cls.load_weights, "_strix_glm54", False):
        return
    orig_mdl_load = mdl_cls.load_weights

    @wraps(orig_mdl_load)
    def _mdl_load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        extra_loaded: set[str] = set()
        emb = getattr(self, "embed_tokens", None)

        def _intercept_body():
            for name, tensor in weights:
                # 1. Pre-sliced embed_tokens.weight
                if name == "embed_tokens.weight" and emb is not None:
                    param = params_dict["embed_tokens.weight"]
                    v0 = emb.shard_indices.org_vocab_start_index
                    v1 = emb.shard_indices.org_vocab_end_index
                    if tensor.shape[0] == (v1 - v0):
                        param.data[: v1 - v0].copy_(tensor.to(device=param.device, dtype=param.dtype))
                        if v1 - v0 < param.data.shape[0]:
                            param.data[v1 - v0 :].zero_()
                        extra_loaded.add("embed_tokens.weight")
                        continue

                # 2. Stacked packed routed experts (MXFP4 or NK3)
                m = _RE_STACKED_EXPERT.match(name)
                if m is not None:
                    base, leaf = m.group(1), m.group(2)
                    pname = f"{base}.routed_experts.{leaf}"
                    if pname not in params_dict:
                        pname = f"{base}.{leaf}"
                    if pname not in params_dict:
                        raise KeyError(f"GLM-5.4 stacked expert param not found for {name}")
                    param = params_dict[pname]
                    src = tensor
                    if param.dtype == torch.uint8 and src.dtype != torch.uint8:
                        src = src.view(torch.uint8)
                    assert src.shape == param.data.shape, (
                        f"GLM-5.4 expert shape mismatch for {name}: {tuple(src.shape)} vs {tuple(param.data.shape)}"
                    )
                    param.data.copy_(src.to(device=param.device, dtype=param.dtype))
                    extra_loaded.add(pname)
                    continue

                yield name, tensor

        loaded = orig_mdl_load(self, _intercept_body())
        loaded.update(extra_loaded)
        return loaded

    _mdl_load_weights._strix_glm54 = True  # type: ignore[attr-defined]
    mdl_cls.load_weights = _mdl_load_weights
    logger.info("vllm_strix: registered GLM-5.4 stacked/pre-sliced TP loader on GlmLoopForCausalLM")


def _patch_glm54_router_topk() -> None:
    """Fuse sigmoid+bias MoE router top-k on gfx1151 into 1 wave/token HIP kernel
    (covers both FusedTopKBiasRouter for n_group=1/GLM-5.4 and degenerate GroupedTopKRouter)."""
    if os.environ.get("VLLM_STRIX_FAST_TOPK", "1") != "1":
        return
    try:
        from vllm.model_executor.layers.fused_moe.router import (
            fused_topk_bias_router as ftbr,
        )
        from vllm.model_executor.layers.fused_moe.router import (
            grouped_topk_router as gtr,
        )
    except ImportError:
        return

    # 1. FusedTopKBiasRouter (primary path for GLM-5.4 since n_group=1, topk_group=1).
    ftb_cls = getattr(ftbr, "FusedTopKBiasRouter", None)
    if ftb_cls is not None and not getattr(ftb_cls._compute_routing, "_strix_fast_topk", False):
        orig_ftb = ftb_cls._compute_routing

        @wraps(orig_ftb)
        def _compute_routing_ftb_strix(self, hidden_states, router_logits, indices_type, *, input_ids=None):
            if (
                self.scoring_func == "sigmoid"
                and getattr(self, "_hash_indices_table", None) is None
                and getattr(self, "bias_vl", None) is None
                and self.num_fused_shared_experts == 0
                and router_logits.dim() == 2
                and router_logits.shape[-1] <= 512
                and self.top_k <= 16
                and router_logits.dtype in (torch.float32, torch.bfloat16)
                and (
                    self.e_score_correction_bias is None
                    or self.e_score_correction_bias.dtype in (torch.float32, torch.bfloat16)
                )
            ):
                logger.info_once(
                    "vllm_strix: active fused 1-wave strix::sigmoid_bias_topk on FusedTopKBiasRouter (E=%d, top_k=%d)",
                    router_logits.shape[-1],
                    self.top_k,
                )
                is_padding = (
                    ftbr.get_moe_padding_mask(router_logits.shape[0]) if self.masks_padding else None
                )
                bias = self.e_score_correction_bias.data if self.e_score_correction_bias is not None else None
                w, ids = torch.ops.strix.sigmoid_bias_topk(
                    router_logits,
                    bias,
                    is_padding,
                    int(self.top_k),
                    bool(self.renormalize),
                    float(self.routed_scaling_factor),
                )
                if indices_type is not None and ids.dtype != indices_type:
                    ids = ids.to(indices_type)
                return w, ids
            return orig_ftb(self, hidden_states, router_logits, indices_type, input_ids=input_ids)

        _compute_routing_ftb_strix._strix_fast_topk = True  # type: ignore[attr-defined]
        ftb_cls._compute_routing = _compute_routing_ftb_strix

    # 2. GroupedTopKRouter (when n_group=1, topk_group=1 does not degenerate).
    cls = getattr(gtr, "GroupedTopKRouter", None)
    if cls is not None and not getattr(cls._compute_routing, "_strix_fast_topk", False):
        orig_compute = cls._compute_routing

        @wraps(orig_compute)
        def _compute_routing_strix(self, hidden_states, router_logits, indices_type, *, input_ids=None):
            if (
                self.num_expert_group == 1
                and self.topk_group == 1
                and self.scoring_func == "sigmoid"
                and self.num_fused_shared_experts == 0
                and router_logits.dim() == 2
                and router_logits.shape[-1] <= 512
                and self.top_k <= 16
                and router_logits.dtype in (torch.float32, torch.bfloat16)
                and (
                    self.e_score_correction_bias is None
                    or self.e_score_correction_bias.dtype in (torch.float32, torch.bfloat16)
                )
            ):
                is_padding = gtr.get_moe_padding_mask(router_logits.shape[0]) if self.masks_padding else None
                w, ids = torch.ops.strix.sigmoid_bias_topk(
                    router_logits,
                    self.e_score_correction_bias,
                    is_padding,
                    int(self.top_k),
                    bool(self.renormalize),
                    float(self.routed_scaling_factor),
                )
                if indices_type is not None and ids.dtype != indices_type:
                    ids = ids.to(indices_type)
                return w, ids
            return orig_compute(self, hidden_states, router_logits, indices_type, input_ids=input_ids)

        _compute_routing_strix._strix_fast_topk = True  # type: ignore[attr-defined]
        cls._compute_routing = _compute_routing_strix
    logger.info("vllm_strix: enabled fused 1-wave/token strix::sigmoid_bias_topk for FusedTopKBiasRouter & GroupedTopKRouter")


def _patch_glm54_adaptive_verification() -> None:
    """Fix two upstream MoE bugs in adaptive verification on gfx1151:
    1. Dense c=1 varlen capture grid [1..8, 12, 16] (10 graphs) instead of sparse {1,2,4,8,10,12,14,16}
       so adaptive verification can select exact draft budgets 0..7 with zero padding.
    2. Fix GPUModelRunner.profile_adaptive_verification(): stock _dummy_run passes is_profile=False
       (marking every token is_padding=True -> 0 MoE experts executed!) and randomize_inputs=False
       (all tokens route to the identical 8 experts!), producing a flat bogus verify_cost_ms curve.
       During profile_adaptive_verification, force is_padding=False on dummy batches AND pass
       deterministic randomize_inputs=True while keeping FULL CUDA graph replay active!
    """
    if os.environ.get("VLLM_STRIX_ADAPT_FIX", "1") != "1":
        return
    try:
        from vllm.platforms import current_platform
        from vllm.v1.worker.gpu.input_batch import InputBatch
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
            AdaptiveVerificationManager,
        )
    except ImportError:
        return

    # 1. Dense c=1 varlen decode capture grid: [1..8, 12, 16] for max_tokens <= 32.
    plat_cls = type(current_platform)
    if not getattr(plat_cls.get_varlen_decode_cudagraph_capture_grid, "_strix_varlen_dense", False):
        orig_grid = plat_cls.get_varlen_decode_cudagraph_capture_grid

        @wraps(orig_grid)
        def _varlen_grid_dense(self, max_tokens: int, dense_head: bool = False) -> list[int]:
            if os.environ.get("VLLM_STRIX_VARLEN_DENSE", "1") == "1" and 0 < max_tokens <= 32:
                base = list(range(1, min(max_tokens, 8) + 1))
                for extra in (10, 12, 16, 24, 32):
                    if extra <= max_tokens and extra not in base:
                        base.append(extra)
                if max_tokens not in base:
                    base.append(max_tokens)
                return sorted(base)
            return orig_grid(self, max_tokens, dense_head)

        _varlen_grid_dense._strix_varlen_dense = True  # type: ignore[attr-defined]
        plat_cls.get_varlen_decode_cudagraph_capture_grid = _varlen_grid_dense

    # 2. Realistic MoE cost-curve profiling inside FULL CUDA graphs.
    if not getattr(GPUModelRunner.profile_adaptive_verification, "_strix_adapt_prof", False):

        @torch.inference_mode()
        def _profile_adaptive_verification_moe(self) -> None:
            assert self.adaptive_verification is not None
            assert self.cudagraph_manager is not None
            orig_make_dummy = InputBatch.make_dummy

            @classmethod  # type: ignore[misc]
            def _make_dummy_unpadded(cls, *args, **kwargs):
                kwargs["is_padding"] = False
                return orig_make_dummy(*args, **kwargs)

            InputBatch.make_dummy = _make_dummy_unpadded  # type: ignore[method-assign]
            try:
                cap_sizes = self.cudagraph_manager.captured_token_counts()
                self.adaptive_verification._cudagraph_limit = cap_sizes[-1] if cap_sizes else 0
                ctx_len = int(os.environ.get("VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN", "2048"))
                replays = int(os.environ.get("VLLM_STRIX_ADAPT_PROF_REPLAYS", "3"))
                # Profile captured decode sizes [1..16] with realistic unpadded random tokens;
                # skip 24..2048 prefill tail sizes that add ~90s boot overhead for c<=2 decode.
                with self.step_timing.collect() as timings:
                    step_idx = 0
                    for num_tokens in cap_sizes:
                        for _ in range(replays):
                            torch.manual_seed(1337 + step_idx)
                            step_idx += 1
                            self._dummy_run(
                                num_tokens=num_tokens,
                                context_len=ctx_len,
                                skip_eplb=True,
                                randomize_inputs=True,
                            )
            finally:
                InputBatch.make_dummy = orig_make_dummy  # type: ignore[method-assign]
            self.adaptive_verification.set_initial_cost_curves(timings)

        _profile_adaptive_verification_moe._strix_adapt_prof = True  # type: ignore[attr-defined]
        GPUModelRunner.profile_adaptive_verification = _profile_adaptive_verification_moe

    # 3. Log profiled cost curves at INFO level so startup shows true MoE scaling.
    if not getattr(AdaptiveVerificationManager.set_cost_curves, "_strix_log_curves", False):
        orig_set_curves = AdaptiveVerificationManager.set_cost_curves

        @wraps(orig_set_curves)
        def _set_cost_curves_log(self, draft_curve, verify_curve):
            orig_set_curves(self, draft_curve, verify_curve)
            vc_str = ", ".join(f"T={k}:{v:.1f}ms" for k, v in verify_curve if k <= 32)
            dc_str = ", ".join(f"R={k}:{v:.1f}ms" for k, v in draft_curve if k <= 8)
            logger.info("strix adaptive verification cost curves: draft=[%s] verify=[%s]", dc_str, vc_str)

        _set_cost_curves_log._strix_log_curves = True  # type: ignore[attr-defined]
        AdaptiveVerificationManager.set_cost_curves = _set_cost_curves_log
    logger.info("vllm_strix: installed dense varlen grid + realistic MoE adaptive-verification profiler")


def register() -> None:
    global _REGISTERED
    if _REGISTERED or not _enabled():
        return
    try:
        from vllm_strix.glm53_reap import (
            _patch_deepseek_v32_indexer,
            _patch_sparse_mla_adaptive_verification,
        )
        from vllm_strix.hy4flash import _patch_sparse_mla_backend

        _patch_sparse_mla_backend()
        _patch_deepseek_v32_indexer()
        _patch_sparse_mla_adaptive_verification()
    except Exception:
        logger.exception("vllm_strix: failed to install shared DSA/MLA patches for GLM-5.4")
    _patch_glm54_sparse_banks()
    _patch_glm54_loader()
    _patch_glm54_router_topk()
    _patch_glm54_adaptive_verification()
    # Ensure fused_allreduce_rms_norm hook catches glm_loop / deepseek_v32 after their imports.
    try:
        from vllm_strix.arfuse import _patch_fused_allreduce_rms_norm

        if os.environ.get("VLLM_STRIX_AR_RMS", "1") == "1":
            _patch_fused_allreduce_rms_norm()
    except Exception:
        logger.exception("vllm_strix: failed to hook fused_allreduce_rms_norm")
    _REGISTERED = True
