# SPDX-License-Identifier: Apache-2.0
"""W4A16 (AWQ / GPTQ) on gfx1151 with the vllm-strix decode kernels.

Dense layers: AWQ weights are repacked once at load into the N-major "NK4" layout
(uint8 [N][K/2], scales [N][K/G], one zero byte per group) and served by
torch.ops.strix.w4_linear: a fused-dequant GEMV for decode, dequant + hipBLASLt for prefill.
vLLM's stock AWQ path on ROCm dequantises the whole matrix on every call instead.

MoE layers keep vLLM's MoeWNA16 layout (already N-major), so the Triton kernel still serves
prefill and only small batches switch to torch.ops.strix.moe_w4 (gate_up + SiLU fused, down
projection fused with the top-k weighted sum).
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig, BaseAWQLinearMethod
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Method

import vllm_strix.ops  # noqa: F401  (registers torch.ops.strix.*)

logger = init_logger("vllm.strix." + __name__.rsplit(".", 1)[-1])

_AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _enabled() -> bool:
    return os.environ.get("VLLM_STRIX_QUANT", "1") != "0"


def _unpack_awq(packed: torch.Tensor) -> torch.Tensor:
    """AWQ int32 [R, C/8] (AWQ nibble order) -> uint8 [R, C] values 0..15."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    order = torch.tensor(_AWQ_REVERSE_ORDER, dtype=torch.long, device=packed.device)
    v = (packed.unsqueeze(-1) >> shifts) & 0xF
    return v[:, :, order].reshape(packed.shape[0], -1).to(torch.uint8)


def awq_to_nk4(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor):
    """qweight [K, N/8], qzeros [K/G, N/8] (int32, AWQ order), scales [K/G, N]
    -> w uint8 [N, K/2], zeros uint8 [N, K/G], scales [N, K/G]."""
    K = qweight.shape[0]
    rows = []
    step = 4096  # bound the int32 temporaries
    for k0 in range(0, K, step):
        rows.append(_unpack_awq(qweight[k0 : k0 + step]))
    q = torch.cat(rows, dim=0).t().contiguous()  # [N, K]
    w = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    z = _unpack_awq(qzeros).t().contiguous()
    s = scales.t().contiguous()
    return w, z, s


class StrixAWQLinearMethod(BaseAWQLinearMethod):
    """AWQ checkpoint parameters (inherited create_weights), NK4 at run time."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w, z, s = awq_to_nk4(layer.qweight.data, layer.qzeros.data, layer.scales.data)
        K = layer.qweight.shape[0]
        layer.strix_group = K // s.shape[1]
        del layer.qweight, layer.qzeros, layer.scales
        layer.register_parameter("strix_w", torch.nn.Parameter(w, requires_grad=False))
        layer.register_parameter("strix_z", torch.nn.Parameter(z, requires_grad=False))
        layer.register_parameter("strix_s", torch.nn.Parameter(s, requires_grad=False))

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        s = layer.strix_s
        if s.dtype != x.dtype:  # checkpoint scales are f16; keep them in the activation dtype
            s = s.to(x.dtype)
            layer.strix_s.data = s
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)
        return torch.ops.strix.w4_linear(x, layer.strix_w, s, layer.strix_z, 2, layer.strix_group, bias)


def _layer_fits(input_size_per_partition: int, group_size: int) -> bool:
    g = input_size_per_partition if group_size == -1 else group_size
    return input_size_per_partition % 32 == 0 and g % 32 == 0 and input_size_per_partition % g == 0


class StrixMoeWNA16Method(MoeWNA16Method):
    """MoeWNA16 (Triton) for prefill, strix decode kernel for small batches."""

    def _fast_ok(self, layer, x: torch.Tensor, shared_experts) -> bool:
        if shared_experts is not None:
            return False
        qc = self.quant_config
        if qc.weight_bits != 4 or getattr(layer, "apply_router_weight_on_input", False):
            return False
        if getattr(layer, "w13_bias", None) is not None or getattr(layer, "w2_bias", None) is not None:
            return False
        act = str(getattr(layer.activation, "value", layer.activation)).lower()
        if act != "silu":
            return False
        if layer.w13_qweight.dtype != torch.uint8 or x.dtype not in (torch.float16, torch.bfloat16):
            return False
        if layer.w13_scales.dtype != x.dtype:
            return False
        H = x.shape[1]
        I = layer.w2_qweight.shape[2] * 2
        g = qc.group_size
        return _layer_fits(H, g) and _layer_fits(I, g)

    # Fused routing (VLLM_STRIX_MOE_ROUTE=1, default OFF: measured 199 vs 188 us per MoE call, the
    # top-k redone in all 768 gate_up blocks costs more than the separate topk launch). Layers become
    # "monolithic", so the runner hands over router logits and the decode kernel does the top-k
    # itself (one kernel launch + gap less per layer). Larger batches route with vLLM's fused_topk.
    @property
    def is_monolithic(self) -> bool:
        return bool(getattr(self, "_strix_route", False)) or super().is_monolithic

    def _route_ok(self, layer) -> bool:
        if os.environ.get("VLLM_STRIX_MOE_ROUTE", "0") != "1" or super().is_monolithic:
            return False
        return (getattr(layer, "scoring_func", None) == "softmax" and not getattr(layer, "use_grouped_topk", True)
                and getattr(layer, "custom_routing_function", 1) is None
                and getattr(layer, "e_score_correction_bias", 1) is None
                and float(getattr(layer, "routed_scaling_factor", 1.0) or 1.0) == 1.0
                and not getattr(layer, "apply_router_weight_on_input", True)
                and getattr(layer, "routing_sink", 1) is None
                and getattr(layer, "eplb_state", None) is None and not getattr(layer, "enable_eplb", False)
                and 0 < int(getattr(layer, "top_k", 0)) <= 8 and int(getattr(layer, "global_num_experts", 0)) <= 256)

    def process_weights_after_loading(self, layer) -> None:
        super().process_weights_after_loading(layer)
        self._strix_route = self._route_ok(layer)
        if os.environ.get("VLLM_STRIX_W3_MLX"):
            self._from_mlx(layer, os.environ["VLLM_STRIX_W3_MLX"])
            self._strix_route = False
        elif os.environ.get("VLLM_STRIX_MOE_W3", "0") == "1":
            self._to_w3(layer)
            self._strix_route = False  # the fused-routing kernel is int4

    # 3-bit experts (VLLM_STRIX_MOE_W3=1, LOSSY): the int4 experts are dequantised and requantised to
    # 3 bits (RTN with a clipping search, group VLLM_STRIX_W3_GROUP=64), packed as NK3 and the int4
    # copies freed. Double rounding costs quality: on a Qwen3-4B MLP proxy int4->int3 (clipped, g64)
    # is ppl 6.38 vs 5.35 from bf16 and 3.62 for int4 (bf16 2.81); prefer a 3-bit checkpoint
    # quantised from the original weights (GPTQ/AWQ-style) for real use. Decode: strix::moe_w3; prefill: moe_wmma bfmt 3. Validate quality on a real
    # checkpoint before use.
    def _to_w3(self, layer) -> None:
        from vllm_strix import _C
        from vllm_strix.w3pack import pack_nk3, requant3

        qc = self.quant_config
        if qc.weight_bits != 4:
            return
        G = qc.group_size  # the int4 checkpoint's group
        G3 = int(os.environ.get("VLLM_STRIX_W3_GROUP", "64"))  # 3-bit group (multiple of 64, divides G*)
        has_zp = qc.has_zp
        dt = layer.w13_scales.dtype
        bf16 = dt == torch.bfloat16
        stream = torch.cuda.current_stream().cuda_stream

        def convert(qw, sc, zp):
            E, N, Kh = qw.shape
            K = Kh * 2
            lo = torch.empty(E, N, K // 4, dtype=torch.uint8, device=qw.device)
            hi = torch.empty(E, N, K // 8, dtype=torch.uint8, device=qw.device)
            s3 = torch.empty(E, N, K // G3, dtype=dt, device=qw.device)
            z3 = torch.empty(E, N, K // G3, dtype=torch.uint8, device=qw.device)
            chunk = 8
            for e0 in range(0, E, chunk):
                e1 = min(E, e0 + chunk)
                deq = torch.empty(e1 - e0, N, K, dtype=dt, device=qw.device)
                for e in range(e0, e1):
                    _C.w4_dequant(qw[e].data_ptr(), sc[e].data_ptr(), zp[e].data_ptr() if has_zp else 0,
                                  1 if has_zp else 0, deq[e - e0].data_ptr(), N, K, G, bf16, stream)
                q, ss, zz = requant3(deq, G3, dt)
                l, h = pack_nk3(q)
                lo[e0:e1], hi[e0:e1], s3[e0:e1], z3[e0:e1] = l, h, ss, zz
                del deq, q, l, h
            return lo, hi, s3, z3

        w13 = convert(layer.w13_qweight.data, layer.w13_scales.data, layer.w13_qzeros.data if has_zp else None)
        w2 = convert(layer.w2_qweight.data, layer.w2_scales.data, layer.w2_qzeros.data if has_zp else None)
        layer.strix3 = (w13, w2, G3)
        empty = lambda t: torch.empty(0, dtype=t.dtype, device=t.device)  # noqa: E731
        for name in ("w13_qweight", "w2_qweight", "w13_scales", "w2_scales", "w13_qzeros", "w2_qzeros"):
            if hasattr(layer, name) and getattr(layer, name) is not None:
                getattr(layer, name).data = empty(getattr(layer, name).data)
        torch.cuda.empty_cache()

    # Distilled 3-bit experts from an MLX checkpoint (VLLM_STRIX_W3_MLX=<dir>, e.g.
    # mlx-community/Qwen3-235B-A22B-Instruct-2507-3bit-DWQ): this rank's slices of switch_mlp
    # gate/up (rows) and down (input columns) are converted to NK3 + float bias; the int4 experts
    # loaded from the main checkpoint are freed. Attention etc. stay on the main checkpoint.
    def _from_mlx(self, layer, mlx_dir: str) -> None:
        import json
        import re

        from safetensors import safe_open
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm_strix.mlx3 import mlx_to_nk3

        m = re.search(r"layers\.(\d+)\.", getattr(layer, "layer_name", "") or "")
        if m is None:
            raise RuntimeError(f"strix W3 MLX: cannot find the layer index in {getattr(layer, 'layer_name', None)}")
        li = int(m.group(1))
        idx = getattr(StrixMoeWNA16Method, "_mlx_index", None)
        if idx is None:
            idx = json.load(open(os.path.join(mlx_dir, "model.safetensors.index.json")))["weight_map"]
            StrixMoeWNA16Method._mlx_index = idx
        tp, r = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
        dt = layer.w13_scales.dtype
        dev = layer.w13_scales.device
        H = layer.hidden_size if hasattr(layer, "hidden_size") else None

        def get(name, sl=None):
            fn = os.path.join(mlx_dir, idx[name])
            with safe_open(fn, "pt") as f:
                if sl is None:
                    return f.get_tensor(name)
                return f.get_slice(name)[sl]

        pre = f"model.layers.{li}.mlp.switch_mlp."
        planes = {}
        for proj in ("gate_proj", "up_proj"):
            shp = None
            with safe_open(os.path.join(mlx_dir, idx[pre + proj + ".weight"]), "pt") as f:
                shp = f.get_slice(pre + proj + ".weight").get_shape()
            n_full = shp[1]
            n = n_full // tp
            rows = slice(r * n, (r + 1) * n)
            w = get(pre + proj + ".weight", (slice(None), rows)).to(dev)
            sc = get(pre + proj + ".scales", (slice(None), rows)).to(dev)
            bi = get(pre + proj + ".biases", (slice(None), rows)).to(dev)
            K = shp[2] * 32 // 3
            planes[proj] = mlx_to_nk3(w, sc, bi, K, dt)
            del w, sc, bi
        # down: [E, H, I_full*3/32] -> this rank's input columns (word aligned: I_tp*3/32 words)
        w = get(pre + "down_proj.weight")
        sc = get(pre + "down_proj.scales")
        bi = get(pre + "down_proj.biases")
        i_full = w.shape[2] * 32 // 3
        i_tp = i_full // tp
        G = i_full // sc.shape[2]
        wcols = slice(r * i_tp * 3 // 32, (r + 1) * i_tp * 3 // 32)
        gcols = slice(r * i_tp // G, (r + 1) * i_tp // G)
        planes["down_proj"] = mlx_to_nk3(w[..., wcols].contiguous().to(dev), sc[..., gcols].contiguous().to(dev),
                                         bi[..., gcols].contiguous().to(dev), i_tp, dt)
        del w, sc, bi
        g, u, d = planes["gate_proj"], planes["up_proj"], planes["down_proj"]
        w13 = tuple(torch.cat([a, b], 1).contiguous() for a, b in zip(g, u))  # lo, hi, s, b: gate rows then up
        layer.strix3 = ((w13[0], w13[1], w13[2], None), (d[0], d[1], d[2], None), G)
        layer.strix3_bias = (w13[3], d[3])
        empty = lambda t: torch.empty(0, dtype=t.dtype, device=t.device)  # noqa: E731
        for name in ("w13_qweight", "w2_qweight", "w13_scales", "w2_scales", "w13_qzeros", "w2_qzeros"):
            if hasattr(layer, name) and getattr(layer, name) is not None:
                getattr(layer, name).data = empty(getattr(layer, name).data)
        torch.cuda.empty_cache()

    def _apply_w3(self, layer, x, topk_weights, topk_ids):
        (lo13, hi13, s13, z13), (lo2, hi2, s2, z2), G = layer.strix3
        b13, b2 = getattr(layer, "strix3_bias", (None, None))
        if x.shape[0] <= vllm_strix.ops.MOE_MAX_T:
            return torch.ops.strix.moe_w3(x, topk_weights, topk_ids, lo13, hi13, s13, z13, lo2, hi2, s2, z2,
                                          layer.expert_map, G, b13, b2)
        return torch.ops.strix.moe_wmma(x, topk_weights, topk_ids, lo13, s13, z13, lo2, s2, z2, layer.expert_map,
                                        layer.global_num_experts, 4 if b13 is not None else 3, 2, G, 128, 128, -1,
                                        hi13, hi2, b13, b2)

    def apply_monolithic(self, layer, x, router_logits, input_ids=None, **kw):
        if x.shape[0] <= vllm_strix.ops.MOE_MAX_T and self._fast_ok(layer, x, None):
            return torch.ops.strix.moe_w4_route(
                x, router_logits, layer.top_k, bool(layer.renormalize), layer.w13_qweight, layer.w13_scales,
                layer.w13_qzeros if self.quant_config.has_zp else None, layer.w2_qweight, layer.w2_scales,
                layer.w2_qzeros if self.quant_config.has_zp else None, layer.expert_map,
                1 if self.quant_config.has_zp else 0, self.quant_config.group_size, 0)
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

        topk_weights, topk_ids, _ = fused_topk(x, router_logits, layer.top_k, bool(layer.renormalize),
                                               scoring_func="softmax")
        return self.apply(layer, x, topk_weights, topk_ids, None, None)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if getattr(layer, "strix3", None) is not None:
            if shared_experts is not None:
                raise NotImplementedError("strix W3 experts with shared experts")
            return self._apply_w3(layer, x, topk_weights, topk_ids)
        if not self._fast_ok(layer, x, shared_experts):
            return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        has_zp = self.quant_config.has_zp
        if x.shape[0] > vllm_strix.ops.MOE_MAX_T:
            if not vllm_strix.ops.MOE_WMMA:
                return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
            # prefill: grouped WMMA GEMM with in-register dequant (csrc/kernels/moe_wmma.hip)
            return torch.ops.strix.moe_wmma(
                x, topk_weights, topk_ids, layer.w13_qweight, layer.w13_scales,
                layer.w13_qzeros if has_zp else None, layer.w2_qweight, layer.w2_scales,
                layer.w2_qzeros if has_zp else None, layer.expert_map, layer.global_num_experts, 0,
                1 if has_zp else 0, self.quant_config.group_size, 128, 128, -1)
        return torch.ops.strix.moe_w4(
            x,
            topk_weights,
            topk_ids,
            layer.w13_qweight,
            layer.w13_scales,
            layer.w13_qzeros if has_zp else None,
            layer.w2_qweight,
            layer.w2_scales,
            layer.w2_qzeros if has_zp else None,
            layer.expert_map,
            1 if has_zp else 0,
            self.quant_config.group_size,
            0,
        )


def _upgrade_moe(method):
    if type(method) is MoeWNA16Method:
        method.__class__ = StrixMoeWNA16Method
    return method


@register_quantization_config("strix_awq")
class StrixAWQConfig(AutoAWQConfig):
    @classmethod
    def get_name(cls):
        return "strix_awq"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if not _enabled():
            return None
        method = str(hf_quant_cfg.get("quant_method", "")).lower()
        bits = hf_quant_cfg.get("bits", hf_quant_cfg.get("w_bit", 4))
        if method == "awq" and bits == 4 and user_quant in (None, "awq", "auto_awq", "strix_awq"):
            return "strix_awq"
        return None

    def get_quant_method(self, layer, prefix):
        from vllm_strix.quant.w8 import maybe_lm_head

        method = maybe_lm_head(layer, super().get_quant_method(layer, prefix))
        if isinstance(layer, LinearBase) and type(method).__name__ == "AutoAWQLinearMethod":
            k = getattr(layer, "input_size_per_partition", None)
            if k is None or _layer_fits(k, self.group_size):
                return StrixAWQLinearMethod(self)
            logger.warning_once("strix_awq: %s has an unsupported shape; stock AWQ kernel", prefix)
            return method
        return _upgrade_moe(method)


@register_quantization_config("strix_gptq")
class StrixGPTQConfig(AutoGPTQConfig):
    """GPTQ: dense layers keep vLLM's RDNA hybrid kernel; MoE gets the strix decode path."""

    @classmethod
    def get_name(cls):
        return "strix_gptq"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if not _enabled():
            return None
        method = str(hf_quant_cfg.get("quant_method", "")).lower()
        if method == "gptq" and hf_quant_cfg.get("bits", 4) == 4 and user_quant in (None, "gptq", "auto_gptq", "strix_gptq"):
            return "strix_gptq"
        return None

    def get_quant_method(self, layer, prefix):
        from vllm_strix.quant.w8 import maybe_lm_head

        return _upgrade_moe(maybe_lm_head(layer, super().get_quant_method(layer, prefix)))
