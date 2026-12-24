#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stream-fetch & TP=2-shard Mbelli1/GLM-5.4-FITQ-2.85bpw directly to per-rank Strix checkpoints.

Architecture (Mbelli1/GLM-5.4-FITQ-2.85bpw):
  - layers/ends.safetensors: exact BF16 embed_tokens, lm_head, norm, loop_region_gate_*
  - layers/layer_000..002.fitq: exact lossless 1x32 MXFP8 dense layers (MLA + indexer + FFN)
  - layers/layer_003..025.fitq & layer_054..077.fitq (47 outer MoE layers):
      exact lossless 1x32 MXFP8 MLA/indexer/shared_experts + FITQ t2p5 gate_up & t3 down routed experts
  - layers/layer_026..053.fitq (28 looped MoE layers, executed 2x/token):
      exact lossless 1x32 MXFP8 MLA/indexer/shared_experts + FITQ t3 gate_up & t3 down routed experts

Streaming TP=2 layout:
  - Downloads ONE layer (.fitq, ~3.4-3.8 GiB) at a time into --tmp-dir (prefetched 1 ahead),
    slices into exact TP=2 Rank-0 (inter [0:1024]) and Rank-1 (inter [1024:2048]) safetensors
    files, writes Rank 0 locally, streams Rank 1 directly over SSH to --r1-host (or writes locally
    if --out-r1-local is given), and immediately deletes the temporary .fitq file.
  - Per-rank footprint: ~134 GiB/Halo (~18 GiB LESS disk and ~18-23 GiB LESS RAM than Option 2B NK3!).
  - Fully resumable per physical layer (skips layers already present on both ranks).
  - Writes exact per-layer `fitq_layers` specs into `config.json` (`quant_method: "strix_glm54"`),
    `model.safetensors.index.json`, `strix_tp_rank.json`, and tokenizer files on BOTH nodes.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

from vllm_strix.fitq import CODE_ID, CODE_META, FitqFile

DEFAULT_REPO = "Mbelli1/GLM-5.4-FITQ-2.85bpw"
NUM_PHYSICAL_LAYERS = 78
NUM_EXPERTS = 256
HIDDEN_SIZE = 6144
MOE_INTER_FULL = 2048
MOE_INTER_LOCAL = 1024

RE_EXPERT = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)

# Non-routed TP=2 slicing rules (matches tools/glm54_fetch_quant.py & GlmLoopForCausalLM)
_TP_DIM0_PATTERNS = (
    "embed_tokens.weight",
    "lm_head.weight",
    ".mlp.gate_proj.",
    ".mlp.up_proj.",
    ".mlp.shared_experts.gate_proj.",
    ".mlp.shared_experts.up_proj.",
    ".self_attn.q_b_proj.",
    ".self_attn.kv_b_proj.",
)
_TP_DIM1_PATTERNS = (
    ".mlp.down_proj.",
    ".mlp.shared_experts.down_proj.",
    ".self_attn.o_proj.",
)

_ST_DTYPE_MAP = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}


def tp_slice_dim(name: str) -> int | None:
    if any(p in name for p in _TP_DIM0_PATTERNS):
        return 0
    if any(p in name for p in _TP_DIM1_PATTERNS):
        return 1
    return None


def tensor_to_memview(t: torch.Tensor) -> memoryview:
    tc = t.detach().cpu().contiguous()
    return memoryview(tc.reshape(-1).view(torch.uint8).numpy())


def build_safetensors_header(tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> tuple[bytes, list[str]]:
    names = sorted(tensors.keys())
    hdr: dict[str, Any] = {"__metadata__": meta}
    off = 0
    for name in names:
        t = tensors[name]
        dt = _ST_DTYPE_MAP[t.dtype]
        nbytes = t.numel() * t.element_size()
        hdr[name] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [off, off + nbytes]}
        off += nbytes
    hj = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hj += b" " * (-len(hj) % 8)
    return struct.pack("<Q", len(hj)) + hj, names


def save_safetensors_local(path: str, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header, names = build_safetensors_header(tensors, meta)
    tmp = path + ".part"
    total = len(header)
    with open(tmp, "wb", buffering=16 * 1024 * 1024) as f:
        f.write(header)
        for name in names:
            mv = tensor_to_memview(tensors[name])
            f.write(mv)
            total += len(mv)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return total


def stream_safetensors_ssh(host: str, remote_path: str, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> int:
    header, names = build_safetensors_header(tensors, meta)
    remote_dir = os.path.dirname(remote_path)
    tmp = remote_path + ".part"
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "Compression=no",
        host,
        f"mkdir -p '{remote_dir}' && cat > '{tmp}' && mv -f '{tmp}' '{remote_path}'",
    ]
    total = len(header)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        proc.stdin.write(header)
        for name in names:
            mv = tensor_to_memview(tensors[name])
            proc.stdin.write(mv)
            total += len(mv)
        proc.stdin.close()
    except Exception:
        proc.kill()
        proc.wait()
        raise
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"SSH stream to {host}:{remote_path} failed (rc={rc}): {err}")
    return total


def list_remote_files(host: str, directory: str) -> set[str]:
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"ls -1 '{directory}' 2>/dev/null || true"],
        capture_output=True, text=True, check=False,
    )
    return {line.strip() for line in r.stdout.splitlines() if line.strip()}


def write_remote_text(host: str, remote_path: str, content: str) -> None:
    remote_dir = os.path.dirname(remote_path)
    tmp = remote_path + ".part"
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p '{remote_dir}' && cat > '{tmp}' && mv -f '{tmp}' '{remote_path}'"],
        input=content.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"write_remote_text failed: {proc.stderr.decode()}")


def copy_remote_file(host: str, local_path: str, remote_path: str) -> None:
    remote_dir = os.path.dirname(remote_path)
    tmp = remote_path + ".part"
    with open(local_path, "rb") as f:
        data = f.read()
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p '{remote_dir}' && cat > '{tmp}' && mv -f '{tmp}' '{remote_path}'"],
        input=data,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"copy_remote_file failed: {proc.stderr.decode()}")


def _slice_tp2(name: str, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dim = tp_slice_dim(name)
    if dim is None:
        tc = t.contiguous()
        return tc, tc
    if dim == 0:
        half = t.shape[0] // 2
        return t[:half].contiguous(), t[half:].contiguous()
    half = t.shape[1] // 2
    return t[:, :half].contiguous(), t[:, half:].contiguous()


def process_ends(ends_path: str) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Slice layers/ends.safetensors into TP=2 rank-0 and rank-1 dicts."""
    r0: dict[str, torch.Tensor] = {}
    r1: dict[str, torch.Tensor] = {}
    with safe_open(ends_path, framework="pt", device="cpu") as f:
        for name in f.keys():
            if "model.visual." in name:
                continue
            t = f.get_tensor(name)
            t0, t1 = _slice_tp2(name, t)
            r0[name] = t0
            r1[name] = t1
    return r0, r1


def _pack_fitq_experts_shard(
    fq: FitqFile,
    layer_idx: int,
    inter_slice: tuple[int, int],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Slice all 256 routed FITQ experts of layer `layer_idx` to `inter_slice=(i0, i1)`."""
    prefix = f"model.language_model.layers.{layer_idx}.mlp.experts"
    i0, i1 = inter_slice
    i_loc = i1 - i0

    gu_chunks: list[np.ndarray] = []
    gu_offs: list[int] = []
    gu_codes: list[int] = []
    gu_code_names: set[str] = set()
    gu_srows: list[np.ndarray] = []
    gu_os_list: list[np.ndarray] = []
    gu_units: list[float] = []

    dn_chunks: list[np.ndarray] = []
    dn_offs: list[int] = []
    dn_codes: list[int] = []
    dn_code_names: set[str] = set()
    dn_srows: list[np.ndarray] = []
    dn_os_list: list[np.ndarray] = []
    dn_units: list[float] = []
    dn_si_list: list[np.ndarray] = []

    gu_off = 0
    dn_off = 0
    gu_rot_in = gu_rot_out = dn_rot_in = dn_rot_out = -1
    gu_sign_name: str | None = None

    for e in range(NUM_EXPERTS):
        g_name = f"{prefix}.{e}.gate_proj.weight"
        u_name = f"{prefix}.{e}.up_proj.weight"
        d_name = f"{prefix}.{e}.down_proj.weight"
        rg, ru, rd = fq.tensors[g_name], fq.tensors[u_name], fq.tensors[d_name]
        assert rg["kind"] == "packed" and ru["kind"] == "packed" and rd["kind"] == "packed"
        assert rg["code"] == ru["code"] and rg["rot_in"] == ru["rot_in"] and rg["rot_out"] == ru["rot_out"]
        assert rg["sign_in"] == ru["sign_in"] and rg["shape"] == ru["shape"]

        I_full, K_gu = rg["shape"]
        N_dn, K_dn = rd["shape"]
        assert I_full == MOE_INTER_FULL and K_gu == HIDDEN_SIZE and N_dn == HIDDEN_SIZE and K_dn == MOE_INTER_FULL

        g_code = rg["code"]
        d_code = rd["code"]
        c_gu, c_dn = CODE_ID[g_code], CODE_ID[d_code]
        W_gu, W_dn = CODE_META[g_code][0], CODE_META[d_code][0]
        gu_code_names.add(g_code)
        dn_code_names.add(d_code)

        if gu_rot_in < 0:
            gu_rot_in, gu_rot_out = int(rg["rot_in"]), int(rg["rot_out"])
            dn_rot_in, dn_rot_out = int(rd["rot_in"]), int(rd["rot_out"])
            gu_sign_name = rg["sign_in"]
        else:
            assert int(rg["rot_in"]) == gu_rot_in and int(rg["rot_out"]) == gu_rot_out
            assert int(rd["rot_in"]) == dn_rot_in and int(rd["rot_out"]) == dn_rot_out
            assert rg["sign_in"] == gu_sign_name

        assert i0 % 16 == 0 and i_loc % 16 == 0
        if gu_rot_out > 1:
            assert i0 % gu_rot_out == 0 and i_loc % gu_rot_out == 0
        if dn_rot_in > 1:
            assert i0 % dn_rot_in == 0 and i_loc % dn_rot_in == 0

        st_g = np.frombuffer(fq.part(g_name, "streams"), dtype=np.dtype("<u4")).reshape(I_full // 16, K_gu // 16, W_gu)
        st_u = np.frombuffer(fq.part(u_name, "streams"), dtype=np.dtype("<u4")).reshape(I_full // 16, K_gu // 16, W_gu)
        st_gu_loc = np.ascontiguousarray(
            np.concatenate([st_g[i0 // 16 : i1 // 16], st_u[i0 // 16 : i1 // 16]], axis=0)
        ).reshape(-1)

        sr_g = np.frombuffer(fq.part(g_name, "s_row"), dtype=np.dtype("<f2"))[i0:i1]
        sr_u = np.frombuffer(fq.part(u_name, "s_row"), dtype=np.dtype("<f2"))[i0:i1]
        g_unit = float(np.float32(rg["unit"]))
        u_unit = float(np.float32(ru["unit"]))
        if u_unit != g_unit:
            sr_u = (sr_u.astype(np.float32) * (u_unit / g_unit)).astype(np.dtype("<f2"))
        sr_gu_loc = np.concatenate([sr_g, sr_u]).astype(np.float16, copy=True)

        if gu_rot_out > 1:
            os_g = np.frombuffer(fq.part(g_name, "out_signs"), dtype=np.dtype("<u4"))[i0 // 32 : i1 // 32]
            os_u = np.frombuffer(fq.part(u_name, "out_signs"), dtype=np.dtype("<u4"))[i0 // 32 : i1 // 32]
            gu_os_list.append(np.concatenate([os_g, os_u]).copy())

        st_d = np.frombuffer(fq.part(d_name, "streams"), dtype=np.dtype("<u4")).reshape(N_dn // 16, K_dn // 16, W_dn)
        st_dn_loc = np.ascontiguousarray(st_d[:, i0 // 16 : i1 // 16, :]).reshape(-1)
        sr_dn_loc = np.array(np.frombuffer(fq.part(d_name, "s_row"), dtype=np.dtype("<f2")), dtype=np.float16, copy=True)
        if dn_rot_out > 1:
            dn_os_list.append(np.array(np.frombuffer(fq.part(d_name, "out_signs"), dtype=np.dtype("<u4")), copy=True))
        if dn_rot_in > 1:
            si_d = np.frombuffer(fq.part(rd["sign_in"], "bits"), dtype=np.dtype("<u4"))[i0 // 32 : i1 // 32]
            dn_si_list.append(np.array(si_d, copy=True))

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
        dn_srows.append(sr_dn_loc)
        dn_units.append(float(np.float32(rd["unit"])))

    out: dict[str, torch.Tensor] = {
        f"{prefix}.fitq_gu_streams": torch.from_numpy(np.concatenate(gu_chunks).view(np.int32)),
        f"{prefix}.fitq_gu_offs": torch.tensor(gu_offs, dtype=torch.int64),
        f"{prefix}.fitq_gu_codes": torch.tensor(gu_codes, dtype=torch.int32),
        f"{prefix}.fitq_gu_srow": torch.from_numpy(np.stack(gu_srows, axis=0)),
        f"{prefix}.fitq_gu_units": torch.tensor(gu_units, dtype=torch.float32),
        f"{prefix}.fitq_dn_streams": torch.from_numpy(np.concatenate(dn_chunks).view(np.int32)),
        f"{prefix}.fitq_dn_offs": torch.tensor(dn_offs, dtype=torch.int64),
        f"{prefix}.fitq_dn_codes": torch.tensor(dn_codes, dtype=torch.int32),
        f"{prefix}.fitq_dn_srow": torch.from_numpy(np.stack(dn_srows, axis=0)),
        f"{prefix}.fitq_dn_units": torch.tensor(dn_units, dtype=torch.float32),
    }
    if gu_os_list:
        out[f"{prefix}.fitq_gu_out_signs"] = torch.from_numpy(np.stack(gu_os_list, axis=0).view(np.int32))
    if gu_sign_name is not None:
        raw_si = np.frombuffer(fq.part(gu_sign_name, "bits"), dtype=np.dtype("<u4"))
        out[f"{prefix}.fitq_gu_sign_in"] = torch.from_numpy(np.array(raw_si, dtype=np.uint32, copy=True).view(np.int32))
    if dn_os_list:
        out[f"{prefix}.fitq_dn_out_signs"] = torch.from_numpy(np.stack(dn_os_list, axis=0).view(np.int32))
    if dn_si_list:
        out[f"{prefix}.fitq_dn_sign_in"] = torch.from_numpy(np.stack(dn_si_list, axis=0).view(np.int32))

    spec: dict[str, Any] = {
        "gu_code": next(iter(gu_code_names)) if len(gu_code_names) == 1 else "mixed",
        "dn_code": next(iter(dn_code_names)) if len(dn_code_names) == 1 else "mixed",
        "gu_stream_words": int(gu_off),
        "dn_stream_words": int(dn_off),
        "gu_rot_in": int(gu_rot_in),
        "gu_rot_out": int(gu_rot_out),
        "dn_rot_in": int(dn_rot_in),
        "dn_rot_out": int(dn_rot_out),
    }
    return out, spec


def process_layer_fitq(
    fitq_path: str,
    layer_idx: int,
    verify_hashes: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any] | None]:
    """Convert one GLM-5.4 layer_XXX.fitq into TP=2 rank-0 and rank-1 safetensors dicts + optional FITQ spec."""
    fq = FitqFile(fitq_path, verify_hashes=verify_hashes)
    r0: dict[str, torch.Tensor] = {}
    r1: dict[str, torch.Tensor] = {}

    has_experts = False
    for name, rec in fq.tensors.items():
        if "model.visual." in name:
            continue
        if rec["kind"] == "signs":
            continue
        if RE_EXPERT.match(name) is not None:
            has_experts = True
            continue
        assert rec["kind"] == "exact", f"Unexpected non-expert FITQ kind {rec['kind']!r} for {name}"
        t = fq.load_exact(name, "cpu")
        # Mbelli1 stores exact 1x32 MXFP8 E4M3FN weights with FITQ exact dtype "U8" alongside `*_scale_inv`!
        if t.dtype == torch.uint8 and name.endswith(".weight") and (name + "_scale_inv") in fq.tensors:
            t = t.view(torch.float8_e4m3fn)
        t0, t1 = _slice_tp2(name, t)
        r0[name] = t0
        r1[name] = t1

    fitq_spec: dict[str, Any] | None = None
    if has_experts:
        e0, spec0 = _pack_fitq_experts_shard(fq, layer_idx, (0, MOE_INTER_LOCAL))
        e1, spec1 = _pack_fitq_experts_shard(fq, layer_idx, (MOE_INTER_LOCAL, MOE_INTER_FULL))
        assert spec0 == spec1, f"TP=2 spec mismatch on layer {layer_idx}: {spec0} vs {spec1}"
        r0.update(e0)
        r1.update(e1)
        fitq_spec = spec0

    return r0, r1, fitq_spec


def _build_index_local(directory: str) -> tuple[dict[str, Any], int]:
    wm: dict[str, str] = {}
    total_size = 0
    for fn in sorted(os.listdir(directory)):
        if not fn.endswith(".safetensors"):
            continue
        fp = os.path.join(directory, fn)
        total_size += os.path.getsize(fp)
        with safe_open(fp, framework="pt", device="cpu") as f:
            for k in f.keys():
                wm[k] = fn
    return {"metadata": {"total_size": total_size}, "weight_map": wm}, total_size


def _build_index_remote(host: str, directory: str) -> tuple[dict[str, Any], int]:
    py = (
        "import json, os; from safetensors import safe_open; "
        f"d={directory!r}; wm={{}}; tot=0\n"
        "for fn in sorted(os.listdir(d)):\n"
        "  if not fn.endswith('.safetensors'): continue\n"
        "  fp=os.path.join(d, fn); tot+=os.path.getsize(fp)\n"
        "  with safe_open(fp, framework='pt', device='cpu') as f:\n"
        "    for k in f.keys(): wm[k]=fn\n"
        "print(json.dumps({'metadata':{'total_size':tot},'weight_map':wm}))"
    )
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, "/home/caf/vllm-main-venv/bin/python", "-c", py],
        capture_output=True, text=True, check=True,
    )
    idx = json.loads(r.stdout)
    return idx, int(idx["metadata"]["total_size"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--out-r0", default="/home/caf/models/GLM-5.4-FITQ")
    ap.add_argument("--out-r1", default="/home/caf/models/GLM-5.4-FITQ")
    ap.add_argument("--r1-host", default="amd-halo", help="SSH host for Rank 1 (empty = write Rank 1 locally to --out-r1 if different)")
    ap.add_argument("--tmp-dir", default="/tmp/glm54_fitq_tmp")
    ap.add_argument("--only-layers", default="", help="Comma-separated physical layer IDs (e.g. '0,3,26') for testing")
    ap.add_argument("--include-ends", action="store_true", help="Also fetch & slice layers/ends.safetensors when --only-layers is set")
    ap.add_argument("--overwrite-layers", default="", help="Comma-separated physical layer IDs to overwrite")
    ap.add_argument("--verify-hashes", action="store_true", help="Verify FITQ tensor_sha256 on every downloaded layer")
    ap.add_argument("--skip-finalize", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_r0, exist_ok=True)
    if not args.r1_host and args.out_r1 != args.out_r0:
        os.makedirs(args.out_r1, exist_ok=True)
    os.makedirs(args.tmp_dir, exist_ok=True)

    api = HfApi()
    repo_files = set(api.list_repo_files(args.repo))
    avail_layers = sorted(
        int(m.group(1))
        for fn in repo_files
        for m in [re.match(r"^layers/layer_(\d{3})\.fitq$", fn)]
        if m is not None
    )
    print(f"[glm54-fitq] Repo {args.repo}: {len(avail_layers)}/{NUM_PHYSICAL_LAYERS} layers available on HF")

    if args.only_layers:
        target_layers = sorted({int(x.strip()) for x in args.only_layers.split(",") if x.strip()})
        want_ends = bool(args.include_ends)
    else:
        if len(avail_layers) < NUM_PHYSICAL_LAYERS:
            raise SystemExit(
                f"ERROR: {args.repo} only has {len(avail_layers)}/{NUM_PHYSICAL_LAYERS} layers uploaded so far "
                f"(latest: layer_{avail_layers[-1]:03d}.fitq). Use --only-layers for partial testing."
            )
        target_layers = list(range(NUM_PHYSICAL_LAYERS))
        want_ends = True

    missing_hf = [l for l in target_layers if l not in set(avail_layers)]
    if missing_hf:
        raise SystemExit(f"ERROR: Requested layers not yet on HF: {missing_hf}")

    overwrite = {int(x.strip()) for x in args.overwrite_layers.split(",") if x.strip()}
    r0_existing = set(os.listdir(args.out_r0))
    if args.r1_host:
        r1_existing = list_remote_files(args.r1_host, args.out_r1)
    elif args.out_r1 != args.out_r0:
        r1_existing = set(os.listdir(args.out_r1))
    else:
        r1_existing = r0_existing

    # Track per-layer FITQ metadata across resumed runs
    specs_file = os.path.join(args.out_r0, ".fitq_layer_specs.json")
    fitq_specs: dict[str, dict[str, Any]] = json.load(open(specs_file)) if os.path.isfile(specs_file) else {}

    meta_base = {"format": "pt", "strix_glm54": "1", "strix_glm54_fitq": "1"}

    def write_pair(fname: str, d0: dict[str, torch.Tensor], d1: dict[str, torch.Tensor], label: str) -> None:
        t0 = time.time()
        n0 = save_safetensors_local(os.path.join(args.out_r0, fname), d0, {**meta_base, "tp_rank": "0"})
        dt0 = time.time() - t0
        if args.r1_host:
            tu = time.time()
            n1 = stream_safetensors_ssh(args.r1_host, os.path.join(args.out_r1, fname), d1, {**meta_base, "tp_rank": "1"})
            print(f"  [{label}] {fname}: r0={n0/1024**3:.3f} GiB ({dt0:.1f}s) | r1={n1/1024**3:.3f} GiB -> {args.r1_host} ({time.time()-tu:.1f}s)", flush=True)
        elif args.out_r1 != args.out_r0:
            tu = time.time()
            n1 = save_safetensors_local(os.path.join(args.out_r1, fname), d1, {**meta_base, "tp_rank": "1"})
            print(f"  [{label}] {fname}: r0={n0/1024**3:.3f} GiB ({dt0:.1f}s) | r1={n1/1024**3:.3f} GiB local ({time.time()-tu:.1f}s)", flush=True)
        else:
            print(f"  [{label}] {fname}: r0={n0/1024**3:.3f} GiB ({dt0:.1f}s)", flush=True)

    # 1. Process ends.safetensors -> globals.safetensors
    if want_ends and ("globals.safetensors" not in r0_existing or "globals.safetensors" not in r1_existing):
        edir = os.path.join(args.tmp_dir, "ends")
        os.makedirs(edir, exist_ok=True)
        epath = hf_hub_download(args.repo, "layers/ends.safetensors", local_dir=edir, cache_dir=os.path.join(edir, ".cache"))
        g0, g1 = process_ends(epath)
        write_pair("globals.safetensors", g0, g1, "globals")
        g0.clear()
        g1.clear()
        shutil.rmtree(edir, ignore_errors=True)
        gc.collect()

    # 2. Stream-process physical layers (prefetch 1 ahead, delete temp .fitq immediately)
    todo_layers = [
        l for l in target_layers
        if (f"layer-{l:03d}.safetensors" not in r0_existing
            or f"layer-{l:03d}.safetensors" not in r1_existing
            or l in overwrite
            or (l >= 3 and str(l) not in fitq_specs))
    ]
    print(f"[glm54-fitq] Layers requested={len(target_layers)}, todo={len(todo_layers)}")

    def download_layer(li: int) -> tuple[str, str]:
        ldir = os.path.join(args.tmp_dir, f"L{li:03d}")
        os.makedirs(ldir, exist_ok=True)
        path = hf_hub_download(
            args.repo, f"layers/layer_{li:03d}.fitq",
            local_dir=ldir, cache_dir=os.path.join(ldir, ".cache"),
        )
        return ldir, path

    t_all = time.time()
    with cf.ThreadPoolExecutor(max_workers=1) as dl_ex:
        next_fut = dl_ex.submit(download_layer, todo_layers[0]) if todo_layers else None
        for idx, li in enumerate(todo_layers):
            t_dl0 = time.time()
            assert next_fut is not None
            ldir, fpath = next_fut.result()
            t_dl = time.time() - t_dl0
            if idx + 1 < len(todo_layers):
                next_fut = dl_ex.submit(download_layer, todo_layers[idx + 1])
            else:
                next_fut = None

            t_p0 = time.time()
            d0, d1, fspec = process_layer_fitq(fpath, li, verify_hashes=args.verify_hashes)
            t_p = time.time() - t_p0
            shutil.rmtree(ldir, ignore_errors=True)

            if fspec is not None:
                fitq_specs[str(li)] = fspec
                with open(specs_file, "w") as f:
                    json.dump(fitq_specs, f, indent=2, sort_keys=True)
                label = f"L{li:02d} FITQ {fspec['gu_code']}/{fspec['dn_code']}"
            else:
                label = f"L{li:02d} MXFP8 dense"

            write_pair(f"layer-{li:03d}.safetensors", d0, d1, label)
            d0.clear()
            d1.clear()
            gc.collect()

            elapsed = time.time() - t_all
            rate = (idx + 1) / max(elapsed, 1e-3)
            eta = (len(todo_layers) - idx - 1) / max(rate, 1e-9) / 60.0
            print(f"[{idx+1:2d}/{len(todo_layers)}] L{li:02d} dl={t_dl:.1f}s slice={t_p:.1f}s ETA={eta:.1f}m", flush=True)

    if args.skip_finalize:
        print("[glm54-fitq] Done (skip_finalize).")
        return

    # 3. Finalize config.json, model.safetensors.index.json, strix_tp_rank.json, tokenizer files
    print("[glm54-fitq] Finalizing config.json, index.json, tokenizer, and strix_tp_rank.json...")
    cfg_path = hf_hub_download(args.repo, "config.json")
    cfg = json.load(open(cfg_path))
    tc = cfg.get("text_config", cfg)
    qcfg = {
        "quant_method": "strix_glm54",
        "mxfp4_layers": [],
        "fitq_layers": {k: fitq_specs[k] for k in sorted(fitq_specs, key=int)},
        "nk3_group_size": 128,
        "loop_prelude_layers": int(tc.get("loop_prelude_layers", 26)),
        "loop_layers": int(tc.get("loop_layers", 28)),
        "loop_cycles": int(tc.get("loop_cycles", 2)),
        "pre_sliced_tp": 2,
        "ignored_layers": ["lm_head", "embed_tokens", "visual"],
    }
    cfg["quantization_config"] = qcfg
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"]["quantization_config"] = qcfg
    cfg_text = json.dumps(cfg, indent=2) + "\n"

    idx0, tot0 = _build_index_local(args.out_r0)
    with open(os.path.join(args.out_r0, "config.json"), "w") as f:
        f.write(cfg_text)
    with open(os.path.join(args.out_r0, "model.safetensors.index.json"), "w") as f:
        json.dump(idx0, f, indent=2)
    with open(os.path.join(args.out_r0, "strix_tp_rank.json"), "w") as f:
        json.dump({"tp_rank": 0, "tp_size": 2, "source": args.repo, "fitq": True}, f, indent=2)

    aux_files = ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]
    downloaded_aux: list[tuple[str, str]] = []
    for af in aux_files:
        if af in repo_files:
            lp = hf_hub_download(args.repo, af)
            shutil.copy2(lp, os.path.join(args.out_r0, af))
            downloaded_aux.append((af, lp))

    if args.r1_host:
        idx1, tot1 = _build_index_remote(args.r1_host, args.out_r1)
        write_remote_text(args.r1_host, os.path.join(args.out_r1, "config.json"), cfg_text)
        write_remote_text(args.r1_host, os.path.join(args.out_r1, "model.safetensors.index.json"), json.dumps(idx1, indent=2))
        write_remote_text(
            args.r1_host, os.path.join(args.out_r1, "strix_tp_rank.json"),
            json.dumps({"tp_rank": 1, "tp_size": 2, "source": args.repo, "fitq": True}, indent=2),
        )
        for af, lp in downloaded_aux:
            copy_remote_file(args.r1_host, lp, os.path.join(args.out_r1, af))
        print(f"[glm54-fitq] Finalized! r0={tot0/1024**3:.2f} GiB | r1({args.r1_host})={tot1/1024**3:.2f} GiB")
    elif args.out_r1 != args.out_r0:
        idx1, tot1 = _build_index_local(args.out_r1)
        with open(os.path.join(args.out_r1, "config.json"), "w") as f:
            f.write(cfg_text)
        with open(os.path.join(args.out_r1, "model.safetensors.index.json"), "w") as f:
            json.dump(idx1, f, indent=2)
        with open(os.path.join(args.out_r1, "strix_tp_rank.json"), "w") as f:
            json.dump({"tp_rank": 1, "tp_size": 2, "source": args.repo, "fitq": True}, f, indent=2)
        for af, lp in downloaded_aux:
            shutil.copy2(lp, os.path.join(args.out_r1, af))
        print(f"[glm54-fitq] Finalized! r0={tot0/1024**3:.2f} GiB | r1(local)={tot1/1024**3:.2f} GiB")
    else:
        print(f"[glm54-fitq] Finalized! r0={tot0/1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
