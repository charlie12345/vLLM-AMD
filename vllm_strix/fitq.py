# SPDX-License-Identifier: Apache-2.0
"""Native RDNA 3.5 (gfx1151) FITQ (Fewest-Instruction Trellis Quantization) reader, modules & vLLM loader.

Spec-conformant to FITQ FORMAT.md v1.0:
  - All 7 code types: t2, t2p5, t3 (SyAv) and t3p5, t4, t5, t6 (split-trellis).
  - All 6 storage kinds: packed, plain8, int8row, packedrow, exact, signs.
  - Native GPU execution via torch.ops.strix.fitq_* (csrc/kernels/fitq.hip).
  - Automatic .fitq checkpoint detection & zero-dequant direct GPU loading in vLLM DefaultModelLoader.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import struct
from typing import Any

import numpy as np
import torch
from torch import nn

import vllm_strix.ops  # noqa: F401
from vllm_strix import _C

logger = logging.getLogger("vllm.strix.fitq")

FORMAT_MAGIC = b"FITQ"
FILE_EXTENSION = ".fitq"

CODE_ID: dict[str, int] = {
    "t2": 0,
    "t2p5": 1,
    "t3": 2,
    "t3p5": 3,
    "t4": 4,
    "t5": 5,
    "t6": 6,
}

# (W_tile, kS, L, V, centre256, f_bits, kS_c)
CODE_META: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "t2":   (16,  8, 32, 4, 32347, 0, 0),
    "t2p5": (20, 10, 32, 4, 32347, 0, 0),
    "t3":   (24, 12, 32, 4, 32347, 0, 0),
    "t3p5": (28, 14, 24, 4,  5376, 2, 6),
    "t4":   (32, 16, 32, 4,  7296, 2, 8),
    "t5":   (40, 20, 32, 4, 29312, 3, 8),
    "t6":   (48, 24, 32, 4, 28800, 4, 8),
}

EXACT_DTYPES: dict[str, tuple[int, np.dtype | None, torch.dtype]] = {
    "BF16": (2, None, torch.bfloat16),
    "F16":  (2, np.dtype("<f2"), torch.float16),
    "F32":  (4, np.dtype("<f4"), torch.float32),
    "F64":  (8, np.dtype("<f8"), torch.float64),
    "I8":   (1, np.dtype("i1"), torch.int8),
    "U8":   (1, np.dtype("u1"), torch.uint8),
    "I16":  (2, np.dtype("<i2"), torch.int16),
    "U16":  (2, np.dtype("<u2"), torch.uint16),
    "I32":  (4, np.dtype("<i4"), torch.int32),
    "U32":  (4, np.dtype("<u4"), torch.uint32),
    "I64":  (8, np.dtype("<i8"), torch.int64),
    "U64":  (8, np.dtype("<u8"), torch.uint64),
    "BOOL": (1, np.dtype("u1"), torch.bool),
}


def _align64(x: int) -> int:
    return (x + 63) // 64 * 64


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_pow2(x: Any) -> bool:
    return _is_int(x) and x >= 1 and (x & (x - 1)) == 0


def _pairs_no_dup(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate JSON key {k!r}")
        d[k] = v
    return d


def _bad_constant(name: str) -> Any:
    raise ValueError(f"non-JSON constant {name}")


def row_words(d: int, code: str) -> int:
    """Number of u32 words per row for a packedrow table of width d (FORMAT.md §5.6)."""
    W, kS, _, _, _, _, _ = CODE_META[code]
    n_full, rem = divmod(d, 256)
    wt = 0 if rem == 0 else ((rem // 4) * kS + 31) // 32
    return n_full * W + wt


def find_single_fitq(path: str) -> str | None:
    """Return the unique *.fitq file inside a folder (or path itself), else None."""
    if os.path.isfile(path) and path.endswith(FILE_EXTENSION):
        return path
    if not os.path.isdir(path):
        return None
    fitqs = sorted(
        fn for fn in os.listdir(path)
        if fn.endswith(FILE_EXTENSION) and os.path.isfile(os.path.join(path, fn))
    )
    if len(fitqs) == 1:
        return os.path.join(path, fitqs[0])
    return None


class FitqFile:
    """Spec-conformant zero-copy mmap reader for FITQ v1.0 weight containers."""

    def __init__(self, path: str, verify_hashes: bool = False) -> None:
        if os.path.isdir(path):
            self.folder = path
            fitqs = sorted(
                fn for fn in os.listdir(path)
                if fn.endswith(FILE_EXTENSION) and os.path.isfile(os.path.join(path, fn))
            )
            if len(fitqs) != 1:
                raise ValueError(f"FITQ folder must contain exactly one .fitq file, found {fitqs} in {path}")
            self.path = os.path.join(path, fitqs[0])
        else:
            self.folder = os.path.dirname(os.path.abspath(path))
            self.path = path

        self.size = os.path.getsize(self.path)
        with open(self.path, "rb") as f:
            pre = f.read(16)
            if len(pre) < 16 or pre[:4] != FORMAT_MAGIC:
                raise ValueError(f"{self.path}: invalid FITQ magic {pre[:4]!r}")
            (cver,) = struct.unpack("<I", pre[4:8])
            if cver != 1:
                raise ValueError(f"{self.path}: unsupported FITQ container version {cver}")
            (H,) = struct.unpack("<Q", pre[8:16])
            if (16 + H) % 64 != 0 or 16 + H > self.size:
                raise ValueError(f"{self.path}: invalid FITQ header length H={H} for size={self.size}")
            raw = f.read(H)

        text = raw.rstrip(b" ")
        if _align64(16 + len(text)) - 16 != H:
            raise ValueError(f"{self.path}: non-minimal FITQ header padding (H={H}, len={len(text)})")
        hdr = json.loads(text.decode("utf-8"), object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
        if not isinstance(hdr, dict) or set(hdr) != {"format", "meta", "tensors", "version"}:
            raise ValueError(f"{self.path}: invalid FITQ top-level header keys")
        if hdr["format"] != "FITQ" or hdr["version"] != 1:
            raise ValueError(f"{self.path}: invalid format/version {hdr['format']!r}/{hdr['version']!r}")
        if not isinstance(hdr["tensors"], dict) or not hdr["tensors"]:
            raise ValueError(f"{self.path}: empty FITQ tensors table")

        self.header_text = text
        self.meta: dict[str, Any] = hdr["meta"]
        self.tensors: dict[str, dict[str, Any]] = hdr["tensors"]
        self.payload0 = 16 + H
        self.payload = np.memmap(self.path, dtype=np.uint8, mode="r")[self.payload0:]

        self._validate_layout()
        if verify_hashes:
            self.verify_integrity()

    def _validate_layout(self) -> None:
        plen = self.size - self.payload0
        end = 0
        first = True
        for name in sorted(self.tensors):
            rec = self.tensors[name]
            parts = rec["parts"]
            for pn in sorted(parts):
                off, nb = parts[pn]
                want = 0 if first else _align64(end)
                first = False
                if off != want or off + nb > plen:
                    raise ValueError(f"{self.path}: invalid part layout for {name}.{pn}: [{off}, {nb}] vs {want}")
                end = off + nb
        if end != plen:
            raise ValueError(f"{self.path}: trailing bytes after last part ({plen - end})")

    def verify_integrity(self) -> None:
        ts = self.meta.get("tensor_sha256", {})
        for name in sorted(self.tensors):
            h = hashlib.sha256()
            for pn in sorted(self.tensors[name]["parts"]):
                h.update(memoryview(self.part(name, pn)))
            if h.hexdigest() != ts.get(name):
                raise ValueError(f"{self.path}: tensor_sha256 mismatch for {name}")

    def part(self, name: str, pn: str) -> np.ndarray:
        off, nb = self.tensors[name]["parts"][pn]
        return self.payload[off : off + nb]

    def get_signs_gpu(self, sign_name: str | None, device: torch.device, col_slice: tuple[int, int] | None = None) -> torch.Tensor | None:
        if sign_name is None:
            return None
        raw_u32 = np.frombuffer(self.part(sign_name, "bits"), dtype=np.dtype("<u4"))
        if col_slice is not None:
            c0, c1 = col_slice
            assert c0 % 32 == 0 and (c1 - c0) % 32 == 0, f"sign slice {col_slice} must be 32-bit aligned"
            raw_u32 = raw_u32[c0 // 32 : c1 // 32]
        return torch.from_numpy(np.array(raw_u32, dtype=np.uint32, copy=True).view(np.int32)).to(device).contiguous()

    def load_exact(self, name: str, device: torch.device | str = "cpu") -> torch.Tensor:
        rec = self.tensors[name]
        assert rec["kind"] == "exact", f"{name} is {rec['kind']}, expected exact"
        dt_name = rec["dtype"]
        shape = tuple(rec["shape"])
        raw = self.part(name, "data")
        _, np_dt, torch_dt = EXACT_DTYPES[dt_name]
        if dt_name == "BF16":
            arr = np.array(np.frombuffer(raw, dtype=np.dtype("<u2")), copy=True).reshape(shape)
            t = torch.from_numpy(arr).view(torch.bfloat16)
        elif dt_name == "BOOL":
            arr = np.array(raw, dtype=np.uint8, copy=True).reshape(shape)
            t = torch.from_numpy(arr).to(torch.bool)
        elif dt_name in ("U16", "U32", "U64"):
            arr = np.array(np.frombuffer(raw, dtype=np_dt), copy=True).reshape(shape)
            t = torch.from_numpy(arr.view(np.dtype(np_dt.str.replace("u", "i")))).view(torch_dt)
        else:
            arr = np.array(np.frombuffer(raw, dtype=np_dt), copy=True).reshape(shape)
            t = torch.from_numpy(arr)
        return t.to(device).contiguous()

    def decode_matrix_rotated_gpu(self, name: str, device: torch.device) -> torch.Tensor:
        """Decode packed or plain8 record to exact rotated-basis fp32 [N, K] on GPU (FORMAT.md §6.7)."""
        rec = self.tensors[name]
        kind = rec["kind"]
        N, K = rec["shape"]
        s_row_f16 = torch.from_numpy(
            np.array(np.frombuffer(self.part(name, "s_row"), dtype=np.dtype("<f2")), copy=True)
        ).to(device=device, dtype=torch.float32)
        if kind == "plain8":
            u8 = torch.from_numpy(np.array(self.part(name, "u8"), copy=True)).reshape(N, K).to(device=device, dtype=torch.float32)
            return (u8 - 128.0) * s_row_f16.unsqueeze(1)
        assert kind == "packed", f"Expected packed/plain8 for {name}, got {kind}"
        code = rec["code"]
        cid = CODE_ID[code]
        W, _, _, _, c256, _, _ = CODE_META[code]
        n_tiles = (N // 16) * (K // 16)
        st = torch.from_numpy(
            np.array(np.frombuffer(self.part(name, "streams"), dtype=np.dtype("<u4")), copy=True).view(np.int32)
        ).to(device).contiguous()
        q_tiles = torch.empty((n_tiles, 256), dtype=torch.uint8, device=device)
        _C.fitq_decode_tiles(st.data_ptr(), n_tiles, cid, q_tiles.data_ptr(), torch.cuda.current_stream().cuda_stream)
        q = q_tiles.view(N // 16, K // 16, 16, 16).permute(0, 2, 1, 3).reshape(N, K).to(torch.float32)
        # Normative left-to-right fp32 order (FORMAT.md §6.7): ((float)q - centre) * unit * s_row
        return ((q - float(c256 / 256.0)) * float(np.float32(rec["unit"]))) * s_row_f16.unsqueeze(1)

    def decode_matrix_unrotated_gpu(self, name: str, device: torch.device) -> torch.Tensor:
        """Decode packed or plain8 record to original unrotated fp32 [N, K] on GPU (FORMAT.md §7.2)."""
        rec = self.tensors[name]
        w = self.decode_matrix_rotated_gpu(name, device).to(torch.float64)
        rot_in = int(rec["rot_in"])
        rot_out = int(rec["rot_out"])

        def _fwht_last_f64(x: torch.Tensor, b: int) -> torch.Tensor:
            m, n = x.shape
            y = x.reshape(m, n // b, b)
            h = 1
            while h < b:
                y = y.reshape(m, n // b, b // (2 * h), 2, h)
                a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
                y = torch.stack((a + c, a - c), dim=3)
                h *= 2
            return y.reshape(m, n) * (b ** -0.5)

        if rot_in > 1:
            w = _fwht_last_f64(w, rot_in)
            si = self.get_signs_gpu(rec["sign_in"], device)
            bits = (si.to(torch.int64).unsqueeze(-1) >> torch.arange(32, device=device)) & 1
            sgn = torch.where(bits.reshape(-1)[: w.shape[1]] != 0, -1.0, 1.0).to(torch.float64)
            w = w * sgn.unsqueeze(0)
        if rot_out > 1:
            w = _fwht_last_f64(w.t().contiguous(), rot_out).t().contiguous()
            raw_os = np.frombuffer(self.part(name, "out_signs"), dtype=np.dtype("<u4"))
            os_g = torch.from_numpy(np.array(raw_os, dtype=np.uint32, copy=True).view(np.int32)).to(device)
            bits = (os_g.to(torch.int64).unsqueeze(-1) >> torch.arange(32, device=device)) & 1
            sgn = torch.where(bits.reshape(-1)[: w.shape[0]] != 0, -1.0, 1.0).to(torch.float64)
            w = w * sgn.unsqueeze(1)
        return w.to(torch.float32)

    def decode_table_gpu(self, name: str, device: torch.device) -> torch.Tensor:
        """Decode int8row or packedrow table to exact fp32 [R, d] on GPU (FORMAT.md §5.3, §5.6)."""
        rec = self.tensors[name]
        kind = rec["kind"]
        R, d = rec["shape"]
        sc = torch.from_numpy(
            np.array(np.frombuffer(self.part(name, "scale"), dtype=np.dtype("<f2")), copy=True)
        ).to(device=device, dtype=torch.float32)
        if kind == "int8row":
            u8 = torch.from_numpy(np.array(self.part(name, "u8"), copy=True)).reshape(R, d).to(device=device, dtype=torch.float32)
            return (u8 - 128.0) * sc.unsqueeze(1)
        assert kind == "packedrow", f"Expected int8row/packedrow for {name}, got {kind}"
        code = rec["code"]
        cid = CODE_ID[code]
        W, kS, _, _, c256, _, _ = CODE_META[code]
        n_full, rem = divmod(d, 256)
        wt = 0 if rem == 0 else ((rem // 4) * kS + 31) // 32
        S = n_full * W + wt
        raw_u32 = np.frombuffer(self.part(name, "streams"), dtype=np.dtype("<u4")).reshape(R, S)
        q_out = torch.empty((R, d), dtype=torch.uint8, device=device)
        stream = torch.cuda.current_stream().cuda_stream
        if n_full > 0:
            full_st = torch.from_numpy(np.ascontiguousarray(raw_u32[:, : n_full * W]).view(np.int32)).to(device)
            q_full = torch.empty((R * n_full, 256), dtype=torch.uint8, device=device)
            _C.fitq_decode_tiles(full_st.data_ptr(), R * n_full, cid, q_full.data_ptr(), stream)
            q_out[:, : n_full * 256].copy_(q_full.view(R, n_full * 256))
        if rem > 0:
            tail_st = torch.from_numpy(np.ascontiguousarray(raw_u32[:, n_full * W :]).view(np.int32)).to(device)
            q_tail = torch.empty((R, rem), dtype=torch.uint8, device=device)
            _C.fitq_decode_rings(tail_st.data_ptr(), R, rem, wt, cid, q_tail.data_ptr(), stream)
            q_out[:, n_full * 256 :].copy_(q_tail)
        return ((q_out.to(torch.float32) - float(c256 / 256.0)) * float(np.float32(rec["unit"]))) * sc.unsqueeze(1)


# ---------------------------------------------------------------------------
# Native GPU FITQ PyTorch Modules (TP=1 and TP=2 aware)
# ---------------------------------------------------------------------------

class FitqPackedLinear(nn.Module):
    """Native gfx1151 FITQ packed linear layer (t2..t6, sudot4 decode + iu8 WMMA prefill)."""

    def __init__(
        self,
        streams: torch.Tensor,
        s_row: torch.Tensor,
        sign_in: torch.Tensor | None,
        out_signs: torch.Tensor | None,
        bias: torch.Tensor | None,
        unit: float,
        code_id: int,
        rot_in: int,
        rot_out: int,
        out_features: int,
        in_features: int,
        reduce_results: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("streams", streams, persistent=False)
        self.register_buffer("s_row", s_row, persistent=False)
        if sign_in is not None:
            self.register_buffer("sign_in", sign_in, persistent=False)
        else:
            self.sign_in = None
        if out_signs is not None:
            self.register_buffer("out_signs", out_signs, persistent=False)
        else:
            self.out_signs = None
        if bias is not None:
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None
        self.unit = float(unit)
        self.code_id = int(code_id)
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.reduce_results = bool(reduce_results)

    @classmethod
    def from_fitq(
        cls,
        fq: FitqFile,
        name: str,
        device: torch.device,
        row_slice: tuple[int, int] | None = None,
        col_slice: tuple[int, int] | None = None,
        bias: torch.Tensor | None = None,
        reduce_results: bool = False,
        sign_cache: dict[tuple[str, tuple[int, int] | None], torch.Tensor] | None = None,
    ) -> FitqPackedLinear:
        rec = fq.tensors[name]
        assert rec["kind"] == "packed", f"Expected packed for {name}, got {rec['kind']}"
        N, K = rec["shape"]
        code = rec["code"]
        cid = CODE_ID[code]
        W = CODE_META[code][0]
        rot_in, rot_out = int(rec["rot_in"]), int(rec["rot_out"])

        r0, r1 = (0, N) if row_slice is None else row_slice
        c0, c1 = (0, K) if col_slice is None else col_slice
        n_loc, k_loc = r1 - r0, c1 - c0
        assert r0 % 16 == 0 and n_loc % 16 == 0, f"{name}: row_slice {row_slice} must be 16-aligned"
        assert c0 % 16 == 0 and k_loc % 16 == 0, f"{name}: col_slice {col_slice} must be 16-aligned"
        if rot_out > 1:
            assert r0 % rot_out == 0 and n_loc % rot_out == 0, f"{name}: row_slice {row_slice} violates rot_out={rot_out}"
        if rot_in > 1:
            assert c0 % rot_in == 0 and k_loc % rot_in == 0, f"{name}: col_slice {col_slice} violates rot_in={rot_in}"

        raw_st = np.frombuffer(fq.part(name, "streams"), dtype=np.dtype("<u4")).reshape(N // 16, K // 16, W)
        st_slice = np.array(raw_st[r0 // 16 : r1 // 16, c0 // 16 : c1 // 16, :], dtype=np.uint32, copy=True)
        streams = torch.from_numpy(st_slice.view(np.int32)).to(device).contiguous()

        raw_sr = np.frombuffer(fq.part(name, "s_row"), dtype=np.dtype("<u2"))[r0:r1]
        s_row = torch.from_numpy(np.array(raw_sr, dtype=np.uint16, copy=True)).to(device).contiguous()

        out_signs = None
        if rot_out > 1:
            assert r0 % 32 == 0 and n_loc % 32 == 0, f"{name}: row_slice {row_slice} must be 32-aligned for out_signs"
            raw_os = np.frombuffer(fq.part(name, "out_signs"), dtype=np.dtype("<u4"))[r0 // 32 : r1 // 32]
            out_signs = torch.from_numpy(np.array(raw_os, dtype=np.uint32, copy=True).view(np.int32)).to(device).contiguous()

        sign_name = rec["sign_in"]
        sign_in = None
        if sign_name is not None:
            ckey = (sign_name, col_slice)
            if sign_cache is not None and ckey in sign_cache:
                sign_in = sign_cache[ckey]
            else:
                sign_in = fq.get_signs_gpu(sign_name, device, col_slice=col_slice)
                if sign_cache is not None and sign_in is not None:
                    sign_cache[ckey] = sign_in

        return cls(
            streams=streams,
            s_row=s_row,
            sign_in=sign_in,
            out_signs=out_signs,
            bias=bias,
            unit=float(np.float32(rec["unit"])),
            code_id=cid,
            rot_in=rot_in,
            rot_out=rot_out,
            out_features=n_loc,
            in_features=k_loc,
            reduce_results=reduce_results,
        )

    def forward_prequant(self, a: torch.Tensor, a_scale: torch.Tensor, a_sum: torch.Tensor) -> torch.Tensor:
        out = torch.ops.strix.fitq_linear_prequant(
            a, a_scale, a_sum, self.streams, self.s_row, self.out_signs,
            None if self.reduce_results else self.bias,
            self.unit, self.code_id, self.rot_out,
        )
        if self.reduce_results:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
            if self.bias is not None:
                out = out + self.bias
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.ops.strix.fitq_linear(
            x, self.streams, self.s_row, self.sign_in, self.out_signs,
            None if self.reduce_results else self.bias,
            self.unit, self.code_id, self.rot_in, self.rot_out,
        )
        if self.reduce_results:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
            if self.bias is not None:
                out = out + self.bias
        return out


class FitqPlain8Linear(nn.Module):
    """Native gfx1151 FITQ plain8 linear layer (e.g. lm_head, FORMAT.md §5.2)."""

    def __init__(
        self,
        w_i8: torch.Tensor,
        s_row_f32: torch.Tensor,
        sign_in: torch.Tensor | None,
        out_signs: torch.Tensor | None,
        bias: torch.Tensor | None,
        rot_in: int,
        rot_out: int,
        out_features: int,
        in_features: int,
        reduce_results: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("w_i8", w_i8, persistent=False)
        self.register_buffer("s_row_f32", s_row_f32, persistent=False)
        if sign_in is not None:
            self.register_buffer("sign_in", sign_in, persistent=False)
        else:
            self.sign_in = None
        if out_signs is not None:
            self.register_buffer("out_signs", out_signs, persistent=False)
        else:
            self.out_signs = None
        if bias is not None:
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.reduce_results = bool(reduce_results)

    @classmethod
    def from_fitq(
        cls,
        fq: FitqFile,
        name: str,
        device: torch.device,
        row_slice: tuple[int, int] | None = None,
        col_slice: tuple[int, int] | None = None,
        bias: torch.Tensor | None = None,
        reduce_results: bool = False,
        sign_cache: dict[tuple[str, tuple[int, int] | None], torch.Tensor] | None = None,
    ) -> FitqPlain8Linear:
        rec = fq.tensors[name]
        assert rec["kind"] == "plain8", f"Expected plain8 for {name}, got {rec['kind']}"
        N, K = rec["shape"]
        rot_in, rot_out = int(rec["rot_in"]), int(rec["rot_out"])
        r0, r1 = (0, N) if row_slice is None else row_slice
        c0, c1 = (0, K) if col_slice is None else col_slice
        n_loc, k_loc = r1 - r0, c1 - c0
        if rot_out > 1:
            assert r0 % rot_out == 0 and n_loc % rot_out == 0
        if rot_in > 1:
            assert c0 % rot_in == 0 and k_loc % rot_in == 0

        raw_u8 = fq.part(name, "u8").reshape(N, K)[r0:r1, c0:c1]
        # §9.3: int8(u8 ^ 0x80) == u8 - 128 exactly -> zero centre subtraction needed!
        w_i8 = torch.from_numpy(np.bitwise_xor(raw_u8, np.uint8(0x80)).view(np.int8)).to(device).contiguous()
        raw_sr = np.frombuffer(fq.part(name, "s_row"), dtype=np.dtype("<f2"))[r0:r1]
        s_row_f32 = torch.from_numpy(np.array(raw_sr, dtype=np.float32, copy=True)).to(device).contiguous()

        out_signs = None
        if rot_out > 1:
            raw_os = np.frombuffer(fq.part(name, "out_signs"), dtype=np.dtype("<u4"))[r0 // 32 : r1 // 32]
            out_signs = torch.from_numpy(np.array(raw_os, dtype=np.uint32, copy=True).view(np.int32)).to(device).contiguous()

        sign_name = rec["sign_in"]
        sign_in = None
        if sign_name is not None:
            ckey = (sign_name, col_slice)
            if sign_cache is not None and ckey in sign_cache:
                sign_in = sign_cache[ckey]
            else:
                sign_in = fq.get_signs_gpu(sign_name, device, col_slice=col_slice)
                if sign_cache is not None and sign_in is not None:
                    sign_cache[ckey] = sign_in

        return cls(
            w_i8=w_i8,
            s_row_f32=s_row_f32,
            sign_in=sign_in,
            out_signs=out_signs,
            bias=bias,
            rot_in=rot_in,
            rot_out=rot_out,
            out_features=n_loc,
            in_features=k_loc,
            reduce_results=reduce_results,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.ops.strix.fitq_plain8_linear(
            x, self.w_i8, self.s_row_f32, self.sign_in, self.out_signs,
            None if self.reduce_results else self.bias,
            self.rot_in, self.rot_out,
        )
        if self.reduce_results:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
            if self.bias is not None:
                out = out + self.bias
        return out


class FitqInt8RowEmbedding(nn.Module):
    """Native gfx1151 FITQ int8row embedding table (FORMAT.md §5.3, supports VocabParallel TP)."""

    def __init__(
        self,
        w_i8: torch.Tensor,
        scale_f16: torch.Tensor,
        vocab_start_index: int = 0,
        vocab_end_index: int | None = None,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.register_buffer("w_i8", w_i8, persistent=False)
        self.register_buffer("scale_f16", scale_f16, persistent=False)
        self.vocab_start_index = int(vocab_start_index)
        self.vocab_end_index = int(vocab_start_index + w_i8.shape[0] if vocab_end_index is None else vocab_end_index)
        self.tp_size = int(tp_size)

    @classmethod
    def from_fitq(
        cls,
        fq: FitqFile,
        name: str,
        device: torch.device,
        vocab_start_index: int = 0,
        vocab_end_index: int | None = None,
        tp_size: int = 1,
    ) -> FitqInt8RowEmbedding:
        rec = fq.tensors[name]
        assert rec["kind"] == "int8row", f"Expected int8row for {name}, got {rec['kind']}"
        R, d = rec["shape"]
        r0 = int(vocab_start_index)
        r1 = min(R, R if vocab_end_index is None else int(vocab_end_index))
        raw_u8 = fq.part(name, "u8").reshape(R, d)[r0:r1]
        w_i8 = torch.from_numpy(np.bitwise_xor(raw_u8, np.uint8(0x80)).view(np.int8)).to(device).contiguous()
        raw_sc = np.frombuffer(fq.part(name, "scale"), dtype=np.dtype("<f2"))[r0:r1]
        scale_f16 = torch.from_numpy(np.array(raw_sc, dtype=np.float16, copy=True)).to(device).contiguous()
        return cls(w_i8=w_i8, scale_f16=scale_f16, vocab_start_index=r0, vocab_end_index=r1, tp_size=tp_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return torch.ops.strix.fitq_int8row_embedding(input_ids, self.w_i8, self.scale_f16)
        from vllm.distributed import tensor_model_parallel_all_reduce

        mask = (input_ids < self.vocab_start_index) | (input_ids >= self.vocab_end_index)
        local_ids = torch.where(mask, torch.zeros_like(input_ids), input_ids - self.vocab_start_index)
        out = torch.ops.strix.fitq_int8row_embedding(local_ids, self.w_i8, self.scale_f16)
        out = out.masked_fill(mask.unsqueeze(-1), 0)
        return tensor_model_parallel_all_reduce(out)


class FitqRoutedMoE(nn.Module):
    """Native gfx1151 FITQ routed MoE expert bank (homogeneous or mixed-precision per expert)."""

    def __init__(
        self,
        gu_streams: torch.Tensor,
        gu_offs: torch.Tensor,
        gu_codes: torch.Tensor,
        gu_srow: torch.Tensor,
        gu_out_signs: torch.Tensor | None,
        gu_units: torch.Tensor,
        gu_sign_in: torch.Tensor | None,
        gu_rot_in: int,
        gu_rot_out: int,
        gu_homog: int,
        dn_streams: torch.Tensor,
        dn_offs: torch.Tensor,
        dn_codes: torch.Tensor,
        dn_srow: torch.Tensor,
        dn_out_signs: torch.Tensor | None,
        dn_units: torch.Tensor,
        dn_sign_in: torch.Tensor | None,
        dn_rot_in: int,
        dn_rot_out: int,
        dn_homog: int,
        num_experts: int,
        act_mode: int = 0,
        gate_cap: float = 0.0,
        up_cap: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("gu_streams", gu_streams, persistent=False)
        self.register_buffer("gu_offs", gu_offs, persistent=False)
        self.register_buffer("gu_codes", gu_codes, persistent=False)
        self.register_buffer("gu_srow", gu_srow, persistent=False)
        if gu_out_signs is not None:
            self.register_buffer("gu_out_signs", gu_out_signs, persistent=False)
        else:
            self.gu_out_signs = None
        self.register_buffer("gu_units", gu_units, persistent=False)
        if gu_sign_in is not None:
            self.register_buffer("gu_sign_in", gu_sign_in, persistent=False)
        else:
            self.gu_sign_in = None

        self.register_buffer("dn_streams", dn_streams, persistent=False)
        self.register_buffer("dn_offs", dn_offs, persistent=False)
        self.register_buffer("dn_codes", dn_codes, persistent=False)
        self.register_buffer("dn_srow", dn_srow, persistent=False)
        if dn_out_signs is not None:
            self.register_buffer("dn_out_signs", dn_out_signs, persistent=False)
        else:
            self.dn_out_signs = None
        self.register_buffer("dn_units", dn_units, persistent=False)
        if dn_sign_in is not None:
            self.register_buffer("dn_sign_in", dn_sign_in, persistent=False)
        else:
            self.dn_sign_in = None

        self.gu_rot_in = int(gu_rot_in)
        self.gu_rot_out = int(gu_rot_out)
        self.gu_homog = int(gu_homog)
        self.dn_rot_in = int(dn_rot_in)
        self.dn_rot_out = int(dn_rot_out)
        self.dn_homog = int(dn_homog)
        self.num_experts = int(num_experts)
        self.act_mode = int(act_mode)
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)

    @classmethod
    def from_fitq_layer(
        cls,
        fq: FitqFile,
        expert_prefix: str,
        expert_indices: list[int],
        device: torch.device,
        inter_slice: tuple[int, int] | None = None,
        act_mode: int = 0,
        gate_cap: float = 0.0,
        up_cap: float = 0.0,
    ) -> FitqRoutedMoE:
        """Pack a layer's routed experts (e.g. `model.llm.layers.0.mlp.experts`) directly onto GPU."""
        E = len(expert_indices)
        assert E > 0
        gu_chunks: list[np.ndarray] = []
        gu_offs: list[int] = []
        gu_codes: list[int] = []
        gu_srows: list[np.ndarray] = []
        gu_os_list: list[np.ndarray] = []
        gu_units: list[float] = []

        dn_chunks: list[np.ndarray] = []
        dn_offs: list[int] = []
        dn_codes: list[int] = []
        dn_srows: list[np.ndarray] = []
        dn_os_list: list[np.ndarray] = []
        dn_units: list[float] = []
        dn_si_list: list[np.ndarray] = []

        gu_off = 0
        dn_off = 0
        gu_rot_in = gu_rot_out = dn_rot_in = dn_rot_out = -1
        gu_sign_name: str | None = None

        for e in expert_indices:
            gu_name = f"{expert_prefix}.{e}.gate_up"
            dn_name = f"{expert_prefix}.{e}.down"
            if gu_name in fq.tensors:
                r_gu = fq.tensors[gu_name]
                r_dn = fq.tensors[dn_name]
                assert r_gu["kind"] == "packed" and r_dn["kind"] == "packed"
                N_gu, K_gu = r_gu["shape"]
                N_dn, K_dn = r_dn["shape"]
                I_full = N_gu // 2
                assert I_full == K_dn
                c_gu = CODE_ID[r_gu["code"]]
                c_dn = CODE_ID[r_dn["code"]]
                W_gu = CODE_META[r_gu["code"]][0]
                W_dn = CODE_META[r_dn["code"]][0]
                g_rot_in, g_rot_out, g_si_name, g_unit = int(r_gu["rot_in"]), int(r_gu["rot_out"]), r_gu["sign_in"], float(np.float32(r_gu["unit"]))
                st_gu = np.frombuffer(fq.part(gu_name, "streams"), dtype=np.dtype("<u4")).reshape(N_gu // 16, K_gu // 16, W_gu)
                sr_gu = np.frombuffer(fq.part(gu_name, "s_row"), dtype=np.dtype("<u2"))
                os_gu = np.frombuffer(fq.part(gu_name, "out_signs"), dtype=np.dtype("<u4")) if g_rot_out > 1 else None
                separate_gu = False
            else:
                g_name = f"{expert_prefix}.{e}.gate_proj.weight"
                u_name = f"{expert_prefix}.{e}.up_proj.weight"
                dn_name = f"{expert_prefix}.{e}.down_proj.weight"
                r_g, r_u, r_dn = fq.tensors[g_name], fq.tensors[u_name], fq.tensors[dn_name]
                assert r_g["kind"] == "packed" and r_u["kind"] == "packed" and r_dn["kind"] == "packed"
                assert r_g["code"] == r_u["code"] and r_g["rot_in"] == r_u["rot_in"] and r_g["rot_out"] == r_u["rot_out"]
                assert r_g["sign_in"] == r_u["sign_in"] and r_g["shape"] == r_u["shape"]
                I_full, K_gu = r_g["shape"]
                N_dn, K_dn = r_dn["shape"]
                assert I_full == K_dn
                c_gu = CODE_ID[r_g["code"]]
                c_dn = CODE_ID[r_dn["code"]]
                W_gu = CODE_META[r_g["code"]][0]
                W_dn = CODE_META[r_dn["code"]][0]
                g_rot_in, g_rot_out, g_si_name = int(r_g["rot_in"]), int(r_g["rot_out"]), r_g["sign_in"]
                g_unit = float(np.float32(r_g["unit"]))
                u_unit = float(np.float32(r_u["unit"]))
                st_g_full = np.frombuffer(fq.part(g_name, "streams"), dtype=np.dtype("<u4")).reshape(I_full // 16, K_gu // 16, W_gu)
                st_u_full = np.frombuffer(fq.part(u_name, "streams"), dtype=np.dtype("<u4")).reshape(I_full // 16, K_gu // 16, W_gu)
                sr_g_full = np.frombuffer(fq.part(g_name, "s_row"), dtype=np.dtype("<u2"))
                sr_u_full = np.frombuffer(fq.part(u_name, "s_row"), dtype=np.dtype("<u2"))
                if u_unit != g_unit:
                    sr_u_f16 = (sr_u_full.view(np.dtype("<f2")).astype(np.float32) * (u_unit / g_unit)).astype(np.dtype("<f2"))
                    sr_u_full = sr_u_f16.view(np.dtype("<u2"))
                os_g_full = np.frombuffer(fq.part(g_name, "out_signs"), dtype=np.dtype("<u4")) if g_rot_out > 1 else None
                os_u_full = np.frombuffer(fq.part(u_name, "out_signs"), dtype=np.dtype("<u4")) if g_rot_out > 1 else None
                separate_gu = True

            if gu_rot_in < 0:
                gu_rot_in, gu_rot_out = g_rot_in, g_rot_out
                dn_rot_in, dn_rot_out = int(r_dn["rot_in"]), int(r_dn["rot_out"])
                gu_sign_name = g_si_name
            else:
                assert g_rot_in == gu_rot_in and g_rot_out == gu_rot_out
                assert int(r_dn["rot_in"]) == dn_rot_in and int(r_dn["rot_out"]) == dn_rot_out
                assert g_si_name == gu_sign_name

            st_dn = np.frombuffer(fq.part(dn_name, "streams"), dtype=np.dtype("<u4")).reshape(N_dn // 16, K_dn // 16, W_dn)
            sr_dn = np.frombuffer(fq.part(dn_name, "s_row"), dtype=np.dtype("<u2"))

            i0, i1 = (0, I_full) if inter_slice is None else inter_slice
            i_loc = i1 - i0
            assert i0 % 16 == 0 and i_loc % 16 == 0
            if gu_rot_out > 1:
                assert i0 % gu_rot_out == 0 and i_loc % gu_rot_out == 0
            if dn_rot_in > 1:
                assert i0 % dn_rot_in == 0 and i_loc % dn_rot_in == 0

            if not separate_gu:
                if inter_slice is None:
                    st_gu_loc = np.array(st_gu, dtype=np.uint32, copy=True).reshape(-1)
                    sr_gu_loc = np.array(sr_gu, dtype=np.uint16, copy=True)
                    if gu_rot_out > 1:
                        gu_os_list.append(np.array(os_gu, copy=True))
                else:
                    st_g = st_gu[i0 // 16 : i1 // 16]
                    st_u = st_gu[(I_full + i0) // 16 : (I_full + i1) // 16]
                    st_gu_loc = np.ascontiguousarray(np.concatenate([st_g, st_u], axis=0)).reshape(-1)
                    sr_gu_loc = np.concatenate([sr_gu[i0:i1], sr_gu[I_full + i0 : I_full + i1]]).astype(np.uint16, copy=True)
                    if gu_rot_out > 1:
                        gu_os_list.append(np.concatenate([os_gu[i0 // 32 : i1 // 32], os_gu[(I_full + i0) // 32 : (I_full + i1) // 32]]).copy())
            else:
                st_g = st_g_full[i0 // 16 : i1 // 16]
                st_u = st_u_full[i0 // 16 : i1 // 16]
                st_gu_loc = np.ascontiguousarray(np.concatenate([st_g, st_u], axis=0)).reshape(-1)
                sr_gu_loc = np.concatenate([sr_g_full[i0:i1], sr_u_full[i0:i1]]).astype(np.uint16, copy=True)
                if gu_rot_out > 1:
                    gu_os_list.append(np.concatenate([os_g_full[i0 // 32 : i1 // 32], os_u_full[i0 // 32 : i1 // 32]]).copy())

            if inter_slice is None:
                st_dn_loc = np.array(st_dn, dtype=np.uint32, copy=True).reshape(-1)
                if dn_rot_in > 1:
                    dn_si_list.append(np.array(np.frombuffer(fq.part(r_dn["sign_in"], "bits"), dtype=np.dtype("<u4")), copy=True))
            else:
                st_dn_loc = np.ascontiguousarray(st_dn[:, i0 // 16 : i1 // 16, :]).reshape(-1)
                if dn_rot_in > 1:
                    si_dn = np.frombuffer(fq.part(r_dn["sign_in"], "bits"), dtype=np.dtype("<u4"))
                    dn_si_list.append(np.array(si_dn[i0 // 32 : i1 // 32], copy=True))

            gu_offs.append(gu_off)
            gu_chunks.append(st_gu_loc)
            gu_off += st_gu_loc.size
            gu_codes.append(c_gu)
            gu_srows.append(sr_gu_loc)
            gu_units.append(g_unit)

            dn_offs.append(dn_off)
            dn_chunks.append(st_dn_loc)
            dn_off += st_dn_loc.size
            dn_codes.append(c_dn)
            dn_srows.append(np.array(sr_dn, dtype=np.uint16, copy=True))
            if dn_rot_out > 1:
                dn_os_list.append(np.array(np.frombuffer(fq.part(dn_name, "out_signs"), dtype=np.dtype("<u4")), copy=True))
            dn_units.append(float(np.float32(r_dn["unit"])))

        gu_homog = gu_codes[0] if len(set(gu_codes)) == 1 else -1
        dn_homog = dn_codes[0] if len(set(dn_codes)) == 1 else -1

        gu_streams_t = torch.from_numpy(np.concatenate(gu_chunks).view(np.int32)).to(device).contiguous()
        dn_streams_t = torch.from_numpy(np.concatenate(dn_chunks).view(np.int32)).to(device).contiguous()
        gu_offs_t = torch.tensor(gu_offs, dtype=torch.int64, device=device)
        dn_offs_t = torch.tensor(dn_offs, dtype=torch.int64, device=device)
        gu_codes_t = torch.tensor(gu_codes, dtype=torch.int32, device=device)
        dn_codes_t = torch.tensor(dn_codes, dtype=torch.int32, device=device)
        gu_srow_t = torch.from_numpy(np.stack(gu_srows, axis=0)).to(device).contiguous()
        dn_srow_t = torch.from_numpy(np.stack(dn_srows, axis=0)).to(device).contiguous()
        gu_os_t = torch.from_numpy(np.stack(gu_os_list, axis=0).view(np.int32)).to(device).contiguous() if gu_os_list else None
        dn_os_t = torch.from_numpy(np.stack(dn_os_list, axis=0).view(np.int32)).to(device).contiguous() if dn_os_list else None
        gu_units_t = torch.tensor(gu_units, dtype=torch.float32, device=device)
        dn_units_t = torch.tensor(dn_units, dtype=torch.float32, device=device)
        gu_si_t = fq.get_signs_gpu(gu_sign_name, device)
        dn_si_t = torch.from_numpy(np.stack(dn_si_list, axis=0).view(np.int32)).to(device).contiguous() if dn_si_list else None

        return cls(
            gu_streams=gu_streams_t, gu_offs=gu_offs_t, gu_codes=gu_codes_t, gu_srow=gu_srow_t,
            gu_out_signs=gu_os_t, gu_units=gu_units_t, gu_sign_in=gu_si_t,
            gu_rot_in=gu_rot_in, gu_rot_out=gu_rot_out, gu_homog=gu_homog,
            dn_streams=dn_streams_t, dn_offs=dn_offs_t, dn_codes=dn_codes_t, dn_srow=dn_srow_t,
            dn_out_signs=dn_os_t, dn_units=dn_units_t, dn_sign_in=dn_si_t,
            dn_rot_in=dn_rot_in, dn_rot_out=dn_rot_out, dn_homog=dn_homog,
            num_experts=E, act_mode=act_mode, gate_cap=gate_cap, up_cap=up_cap,
        )

    def forward(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, reduce_out: bool = True) -> torch.Tensor:
        return torch.ops.strix.fitq_moe(
            x, topk_weights, topk_ids,
            self.gu_streams, self.gu_offs, self.gu_codes, self.gu_srow, self.gu_out_signs,
            self.gu_units, self.gu_sign_in, self.gu_rot_in, self.gu_rot_out, self.gu_homog,
            self.dn_streams, self.dn_offs, self.dn_codes, self.dn_srow, self.dn_out_signs,
            self.dn_units, self.dn_sign_in, self.dn_rot_in, self.dn_rot_out, self.dn_homog,
            self.num_experts, self.act_mode, self.gate_cap, self.up_cap, reduce_out,
        )


# ---------------------------------------------------------------------------
# Inkling2Loop FITQ Model Loader (TP=1 and TP=2)
# ---------------------------------------------------------------------------

class _FitqLMHeadMethod:
    """Non-Module quant_method shim so nn.Module.eval()/train() does not recurse."""

    @staticmethod
    def apply(layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return layer.proj(x)


class _FitqInkling2LMHead(nn.Module):
    """Wraps FitqPlain8Linear or FitqPackedLinear as a vLLM ParallelLMHead drop-in."""

    def __init__(
        self,
        proj: nn.Module,
        org_vocab_size: int,
        padded_vocab_size: int,
        tp_size: int,
        tp_rank: int,
        shard_indices: Any = None,
    ) -> None:
        super().__init__()
        self.proj = proj
        self.org_vocab_size = org_vocab_size
        self.num_embeddings = padded_vocab_size
        self.padding_size = padded_vocab_size - org_vocab_size
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.shard_indices = shard_indices
        self.bias = None
        self.quant_method = _FitqLMHeadMethod()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _load_inkling2_fitq(model: nn.Module, fq: FitqFile, device: torch.device) -> None:
    """Load an Inkling2LoopForConditionalGeneration model directly from a .fitq container."""
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )

    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    text_cfg = model.text_config
    num_layers = text_cfg.num_hidden_layers
    sign_cache: dict[tuple[str, tuple[int, int] | None], torch.Tensor] = {}

    def _fitq_linear_rec(name: str, row_slice=None, col_slice=None, reduce_results=False) -> nn.Module:
        kind = fq.tensors[name]["kind"]
        if kind == "packed":
            return FitqPackedLinear.from_fitq(
                fq, name, device, row_slice=row_slice, col_slice=col_slice,
                reduce_results=reduce_results, sign_cache=sign_cache,
            )
        if kind == "plain8":
            return FitqPlain8Linear.from_fitq(
                fq, name, device, row_slice=row_slice, col_slice=col_slice,
                reduce_results=reduce_results, sign_cache=sign_cache,
            )
        raise ValueError(f"Unsupported linear kind {kind!r} for {name}")

    # 1. Embedding (int8row / exact)
    emb_name = fq.meta["names"]["embedding"]
    emb_rec = fq.tensors[emb_name]
    v_total = emb_rec["shape"][0]
    v_shard = v_total // tp_size
    v0, v1 = tp_rank * v_shard, (tp_rank + 1) * v_shard
    if emb_rec["kind"] == "int8row":
        model.model.embed_tokens = FitqInt8RowEmbedding.from_fitq(
            fq, emb_name, device, vocab_start_index=v0, vocab_end_index=v1, tp_size=tp_size
        )
    elif emb_rec["kind"] == "exact":
        w = fq.load_exact(emb_name, device)
        model.model.embed_tokens.weight.data.copy_(w[v0:v1])
    else:
        w = fq.decode_table_gpu(emb_name, device).to(torch.bfloat16)
        model.model.embed_tokens.weight.data.copy_(w[v0:v1])

    # 2. LM Head (plain8 / packed / exact)
    head_name = fq.meta["names"]["head"]
    head_rec = fq.tensors[head_name]
    if head_rec["kind"] in ("plain8", "packed"):
        orig_shard_indices = getattr(model.lm_head, "shard_indices", None)
        proj = _fitq_linear_rec(head_name, row_slice=(v0, v1))
        model.lm_head = _FitqInkling2LMHead(
            proj, text_cfg.vocab_size, text_cfg.padded_vocab_size, tp_size, tp_rank,
            shard_indices=orig_shard_indices,
        )
    else:
        w = fq.load_exact(head_name, device)
        model.lm_head.weight.data.copy_(w[v0:v1])

    # 3. Decoder layers (attention FITQ projections + routed MoE FITQ experts)
    layer_prefix = fq.meta["names"]["layers"]
    exp_sub = fq.meta["names"]["experts"]
    n_experts_total = text_cfg.n_routed_experts
    e_per_rank = n_experts_total // tp_size
    local_experts = list(range(tp_rank * e_per_rank, (tp_rank + 1) * e_per_rank))

    # Inkling2 FITQ converter (fitq/convert/families/inkling2.py:449) de-interleaves
    # checkpoint gate_up rows via gate_up_order(..., "interleaved") into stacked [gate; up]!
    inkling_act_mode = int(os.environ.get("VLLM_STRIX_FITQ_INKLING_ACT", "1"))

    def _make_inkling2_attn_project(attn_mod: nn.Module):
        def _project_fitq(x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor) -> list[torch.Tensor]:
            wq, wr, wgate, wsink, wk, wv = attn_mod._fitq_tuple
            q_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

            def _run_qside(proj: nn.Module) -> torch.Tensor:
                if isinstance(proj, FitqPackedLinear):
                    key = (0 if proj.sign_in is None else id(proj.sign_in), proj.rot_in)
                    entry = q_cache.get(key)
                    if entry is None:
                        entry = torch.ops.strix.fitq_rot_quant_a8(x_q, proj.sign_in, proj.rot_in)
                        q_cache[key] = entry
                    return proj.forward_prequant(entry[0], entry[1], entry[2])
                return proj(x_q)

            q = _run_qside(wq)
            r = _run_qside(wr)
            g = _run_qside(wgate)
            k = _run_qside(wk) if x_k is x_q else wk(x_k)
            v = _run_qside(wv) if x_v is x_q else wv(x_v)
            sink = torch.nn.functional.linear(x_q, wsink)
            return [q, r, g, sink, k, v]
        return _project_fitq

    def _make_inkling2_experts_forward(exp_mod: nn.Module):
        def _forward_fitq(x: torch.Tensor, routing, quantized, plan, reduce: bool = True, push=None):
            from vllm.models.inkling2.nvidia.ops.moe import combine_push

            # select_experts already converts ids to local [0, num_experts) or -1 for foreign ranks!
            ids, gammas, src2dst = routing
            T, H = x.shape
            fitq_moe: FitqRoutedMoE = exp_mod._fitq_moe
            if reduce and push is None:
                out = fitq_moe(x, gammas.view(T, exp_mod.topk), ids, reduce_out=True)
                return out if exp_mod.ep_size == 1 else tensor_model_parallel_all_reduce(out)
            down = fitq_moe(x, gammas.view(T, exp_mod.topk), ids, reduce_out=False)
            if push is not None:
                combine_push(down, src2dst, exp_mod.topk, push)
                return None
            if not reduce:
                return down, src2dst
            out = torch.empty((T, H), dtype=x.dtype, device=x.device)
            _C.moe_combine_bf16(down.data_ptr(), out.data_ptr(), T, exp_mod.topk, H, torch.cuda.current_stream().cuda_stream)
            return out if exp_mod.ep_size == 1 else tensor_model_parallel_all_reduce(out)
        return _forward_fitq

    for i in range(num_layers):
        layer = model.model.layers[i]
        lp = f"{layer_prefix}{i}."
        attn = layer.attn

        # Replace qkvr (6 logical projections) with native FITQ modules
        def _row_slice_tp(tname: str) -> tuple[int, int]:
            n_full = fq.tensors[tname]["shape"][0]
            n_loc = n_full // tp_size
            return tp_rank * n_loc, (tp_rank + 1) * n_loc

        def _col_slice_tp(tname: str) -> tuple[int, int]:
            k_full = fq.tensors[tname]["shape"][1]
            k_loc = k_full // tp_size
            return tp_rank * k_loc, (tp_rank + 1) * k_loc

        def _find_rec(stem: str) -> str:
            if stem in fq.tensors:
                return stem
            if f"{stem}.weight" in fq.tensors:
                return f"{stem}.weight"
            raise KeyError(f"FITQ record not found for {stem}")

        wq_n = _find_rec(f"{lp}attn.wq_du")
        wr_n = _find_rec(f"{lp}attn.wr_du")
        wg_n = _find_rec(f"{lp}attn.gate_attn")
        ws_n = _find_rec(f"{lp}attn.attn_sink_proj")
        wk_n = _find_rec(f"{lp}attn.wk_dv")
        wv_n = _find_rec(f"{lp}attn.wv_dv")
        wo_n = _find_rec(f"{lp}attn.wo_ud")

        wq = _fitq_linear_rec(wq_n, row_slice=_row_slice_tp(wq_n))
        wr = _fitq_linear_rec(wr_n, row_slice=_row_slice_tp(wr_n))
        wg = _fitq_linear_rec(wg_n, row_slice=_row_slice_tp(wg_n))
        ws_full = fq.load_exact(ws_n, device)
        s0, s1 = _row_slice_tp(ws_n)
        ws = ws_full[s0:s1].contiguous()
        wk = _fitq_linear_rec(wk_n, row_slice=_row_slice_tp(wk_n))
        wv = _fitq_linear_rec(wv_n, row_slice=_row_slice_tp(wv_n))

        attn._fitq_mods = nn.ModuleList([wq, wr, wg, wk, wv])
        attn._fitq_sink = ws
        # Free unused BF16 qkvr weight parameter!
        attn.qkvr.weight.data = attn.qkvr.weight.data.new_empty((0,))
        # Patch _project on this attention instance
        def _bind_proj(a_mod, _wq, _wr, _wg, _ws, _wk, _wv):
            a_mod._fitq_tuple = (_wq, _wr, _wg, _ws, _wk, _wv)
            a_mod._project = _make_inkling2_attn_project(a_mod)
        _bind_proj(attn, wq, wr, wg, ws, wk, wv)

        # Replace wo_ud (RowParallelLinear, reduce_results=False in Inkling2Attention!)
        wo = _fitq_linear_rec(wo_n, col_slice=_col_slice_tp(wo_n), reduce_results=False)
        attn.wo_ud.weight.data = attn.wo_ud.weight.data.new_empty((0,))
        attn._fitq_wo = wo

        def _make_attn_forward(a_mod: nn.Module):
            def _fwd_fitq(positions, x_q, x_k=None, x_v=None, tau=None, out=None, pass_idx: int = 0):
                if a_mod.is_local and x_k is None:
                    x_k = x_v = x_q
                q, r, gate, sinks, k, v = a_mod._project(x_q, x_k, x_v)
                output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
                a_mod._attention(
                    positions, q, r, gate, sinks, k, v,
                    a_mod.k_sconv.dynamic_taps(x_k),
                    a_mod.v_sconv.dynamic_taps(x_v),
                    tau, output, pass_idx,
                )
                y = a_mod._fitq_wo(output)
                if out is not None:
                    out.copy_(y)
                    return out
                return y
            return _fwd_fitq

        attn.forward = _make_attn_forward(attn)

        # Replace Inkling2Experts with FitqRoutedMoE (free dummy NVFP4/MXFP8 buffers!)
        exp = layer.mlp.experts
        for p in list(exp.parameters()):
            p.data = p.data.new_empty((0,))
        exp._fitq_moe = FitqRoutedMoE.from_fitq_layer(
            fq, f"{lp}{exp_sub}", local_experts, device,
            act_mode=inkling_act_mode,
            gate_cap=float(exp.gate_cap),
            up_cap=float(exp.up_cap),
        )
        exp._strix_ready = True
        exp.process_weights_after_loading = lambda: None
        exp.forward = _make_inkling2_experts_forward(exp)

    # 4. Load all remaining exact tensors (norms, routers, convs, attn_res queries, loop gates, etc.)
    params = dict(model.named_parameters())
    handled_substrs = (
        ".attn.wq_du", ".attn.wr_du", ".attn.gate_attn", ".attn.attn_sink_proj",
        ".attn.wk_dv", ".attn.wv_dv", ".attn.wo_ud", f".{exp_sub}.",
    )
    loaded_exact = 0
    loaded_names: set[str] = set()
    for name, rec in fq.tensors.items():
        if rec["kind"] != "exact":
            continue
        if name in (emb_name, head_name) or name.startswith("model.visual."):
            continue
        if any(s in name for s in handled_substrs):
            continue
        vname = name
        for old, new in model._renames:
            vname = vname.replace(old, new)
        shard_id = None
        for old, (new, shard) in model._shards.items():
            if old in vname:
                vname = vname.replace(old, new)
                shard_id = shard
                break
        if vname not in params:
            m = re.search(r"\.(layers|attn_queries|mlp_queries)\.(\d+)(?:\.|$)", vname)
            if m is not None and int(m.group(2)) >= num_layers:
                continue
            logger.warning("FITQ exact tensor not matched to model param: %s -> %s", name, vname)
            continue
        param = params[vname]
        w = fq.load_exact(name, "cpu")
        if w.dtype != param.dtype:
            w = w.to(param.dtype)
        loader = getattr(param, "weight_loader", None)
        if loader is not None:
            if shard_id is None:
                loader(param, w)
            else:
                loader(param, w, shard_id)
        else:
            param.data.copy_(w)
        loaded_names.add(vname)
        loaded_exact += 1

    # Audit: warn if any non-replaced model parameter was not populated!
    missing = [
        n for n, p in params.items()
        if n not in loaded_names and p.numel() > 0 and not n.startswith("visual.")
    ]
    if missing:
        logger.warning("FITQ Inkling2 unloaded model params (%d): %s", len(missing), missing[:10])

    # Note: vLLM calls process_weights_after_loading() on all submodules right after load_weights()!
    logger.info(
        "vllm_strix.fitq: loaded Inkling2Loop FITQ (%d layers, %d local experts/layer, %d exact tensors, tp=%d/%d)",
        num_layers, len(local_experts), loaded_exact, tp_rank, tp_size,
    )


def _load_generic_fitq_dequant(model: nn.Module, fq: FitqFile, device: torch.device) -> None:
    """Generic FITQ -> exact unrotated model-dtype loader (ideal for small drafters like DFlash2 FITQ)."""
    model_dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.bfloat16)

    def _weight_iter():
        for name, rec in fq.tensors.items():
            kind = rec["kind"]
            if kind == "signs":
                continue
            if kind == "exact":
                w = fq.load_exact(name, device)
            elif kind in ("packed", "plain8"):
                w = fq.decode_matrix_unrotated_gpu(name, device).to(model_dtype)
            elif kind in ("int8row", "packedrow"):
                w = fq.decode_table_gpu(name, device).to(model_dtype)
            else:
                raise ValueError(f"Unsupported FITQ kind {kind!r} for {name}")
            yield name, w

    model.load_weights(_weight_iter())
    logger.info("vllm_strix.fitq: loaded %s via GPU FITQ->%s unrotated decode (%d records)",
                type(model).__name__, model_dtype, len(fq.tensors))


# ---------------------------------------------------------------------------
# Generic vLLM DefaultModelLoader integration (auto-detects *.fitq folders!)
# ---------------------------------------------------------------------------

_REGISTERED = False


def register() -> None:
    """Install automatic .fitq checkpoint support in vLLM DefaultModelLoader."""
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_STRIX_FITQ", "1") == "0":
        return

    import vllm.model_executor.model_loader.default_loader as dl

    if getattr(dl.DefaultModelLoader, "_strix_fitq_patched", False):
        _REGISTERED = True
        return

    orig_load_weights = dl.DefaultModelLoader.load_weights

    def _fitq_load_weights(self, model: nn.Module, model_config) -> None:
        fitq_path = find_single_fitq(model_config.model)
        if fitq_path is None:
            return orig_load_weights(self, model, model_config)

        # Ensure no safetensors exist (if a folder has both, prefer safetensors unless explicitly forced)
        if os.path.isdir(model_config.model):
            has_st = any(fn.endswith(".safetensors") for fn in os.listdir(model_config.model))
            if has_st and os.environ.get("VLLM_STRIX_FORCE_FITQ", "0") != "1":
                return orig_load_weights(self, model, model_config)

        logger.info("vllm_strix.fitq: detected FITQ container %s", fitq_path)
        verify = os.environ.get("VLLM_STRIX_FITQ_VERIFY", "0") == "1"
        fq = FitqFile(fitq_path, verify_hashes=verify)
        device = next(model.parameters()).device

        cls_name = type(model).__name__
        if "Inkling2" in cls_name:
            _load_inkling2_fitq(model, fq, device)
            return

        _load_generic_fitq_dequant(model, fq, device)

    dl.DefaultModelLoader.load_weights = _fitq_load_weights
    dl.DefaultModelLoader._strix_fitq_patched = True

    # Bypass source-model hf_quant_config.json / quantization_config when loading a .fitq folder.
    try:
        from vllm.config.vllm import VllmConfig

        if not getattr(VllmConfig._get_quantization_config, "_strix_fitq_patched", False):
            orig_get_qcfg = VllmConfig._get_quantization_config

            def _fitq_get_qcfg(model_config, load_config):
                fq_path = find_single_fitq(model_config.model)
                if fq_path is not None:
                    has_st = os.path.isdir(model_config.model) and any(
                        fn.endswith(".safetensors") for fn in os.listdir(model_config.model)
                    )
                    if not has_st or os.environ.get("VLLM_STRIX_FORCE_FITQ", "0") == "1":
                        model_config.quantization = None
                        return None
                return orig_get_qcfg(model_config, load_config)

            _fitq_get_qcfg._strix_fitq_patched = True
            VllmConfig._get_quantization_config = staticmethod(_fitq_get_qcfg)
    except Exception:
        pass

    # Allow base LogitsProcessor (and subclasses like Inkling2LogitsProcessor / DFlash2 candidate_logits_processor)
    # to accept _FitqInkling2LMHead cleanly even when head_dtype == float32.
    try:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        if not getattr(LogitsProcessor._apply_head, "_strix_fitq_patched", False):
            orig_apply = LogitsProcessor._apply_head

            def _fitq_apply_head(self, lm_head, hidden_states, embedding_bias):
                if isinstance(lm_head, _FitqInkling2LMHead):
                    # _get_logits / get_top_k_tokens handle TP all-gather and org_vocab_size slicing!
                    logits = lm_head(hidden_states)
                    return logits.to(self.head_dtype) if self.head_dtype is not None else logits
                return orig_apply(self, lm_head, hidden_states, embedding_bias)

            _fitq_apply_head._strix_fitq_patched = True
            LogitsProcessor._apply_head = _fitq_apply_head
    except Exception:
        pass

    _REGISTERED = True
    logger.info("vllm_strix: registered native gfx1151 FITQ loader & kernels")
