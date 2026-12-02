# SPDX-License-Identifier: Apache-2.0
"""Opt-in zero-overhead EAGLE-3 hidden-state extractor for BailingMoeV3 (Rank 0 only).

Active ONLY when `VLLM_STRIX_EAGLE3_DUMP_DIR` is set in the environment AND the
trigger file `<dir>/ACTIVE` exists. When inactive (or during decode T < 32), the
check returns in <1 us with zero overhead and stays completely outside HIP graphs.

Each dumped `.pt` file stores:
  - input_ids: [T] int64 (CPU)
  - positions: [T] int64 (CPU)
  - aux_hidden_states: [T, 3 * H] bfloat16 (concat of layers 2, 36, 69)
  - target_hidden: [T, H] bfloat16 (post final RMSNorm)
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import torch

_LOCK = threading.Lock()
_SEQ_COUNTER = 0


def get_dump_dir() -> str | None:
    d = os.environ.get("VLLM_STRIX_EAGLE3_DUMP_DIR", "").strip()
    return d if d else None


def is_rank0() -> bool:
    try:
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        return get_tensor_model_parallel_rank() == 0
    except Exception:
        return True


def dump_aux_layer_ids(num_layers: int) -> tuple[int, ...]:
    """Match vLLM's SupportsEagle3.get_eagle3_default_aux_hidden_state_layers()."""
    return (2, num_layers // 2, num_layers - 3)


def maybe_dump_hidden_states(
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    target_hidden: torch.Tensor,
    aux_hidden_states: list[torch.Tensor],
) -> None:
    global _SEQ_COUNTER
    dump_dir = get_dump_dir()
    if not dump_dir or not aux_hidden_states or input_ids is None:
        return
    # Skip decode / CUDA-graphed small batches (max_cudagraph_capture_size=64 for max_num_seqs=8).
    T = int(target_hidden.shape[0])
    if T <= 64:
        return
    trigger = Path(dump_dir) / "ACTIVE"
    if not trigger.exists():
        return
    if not is_rank0():
        return

    # Only dump complete uncached prefills starting at position 0.
    pos_cpu = positions.detach().to("cpu", non_blocking=False).reshape(-1)
    if int(pos_cpu[0].item()) != 0:
        return

    ids_cpu = input_ids.detach().to("cpu", non_blocking=False).reshape(-1).to(torch.int32)
    aux_cpu = torch.cat([t.detach().to(torch.bfloat16) for t in aux_hidden_states], dim=-1).to("cpu")
    tgt_cpu = target_hidden.detach().to(torch.bfloat16).to("cpu")

    # Optional sample tag written into ACTIVE file by the extractor client.
    try:
        tag = trigger.read_text().strip()
    except OSError:
        tag = ""

    with _LOCK:
        idx = _SEQ_COUNTER
        _SEQ_COUNTER += 1

    out_dir = Path(dump_dir) / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{tag}.pt" if tag else f"sample_{idx:06d}_{int(time.time() * 1000)}.pt"
    tmp = out_dir / f".{fname}.tmp"
    dst = out_dir / fname
    torch.save(
        {
            "input_ids": ids_cpu,
            "positions": pos_cpu.to(torch.int32),
            "aux_hidden_states": aux_cpu,
            "target_hidden": tgt_cpu,
        },
        tmp,
    )
    os.replace(tmp, dst)
