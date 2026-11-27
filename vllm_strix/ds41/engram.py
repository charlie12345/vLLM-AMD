# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram hash tables read from disk instead of pinned host memory.

vLLM keeps each rank's share of the two Engram tables (~94 GiB per TP rank) in pinned host memory;
on a 192 GB unified-memory Strix Halo that is most of the machine. This drop-in for
ParallelEngramEmbedding reads only the rows a step needs from row264 files (256 FP8-E4M3 values +
8 E8M0 scales per row) described by tools/ds41_engram_extract.py's manifest: either rows copied out
per rank, or byte ranges inside the GE2 DeepSeek file (identical bytes, verified against the official
checkpoint). It has no parameters, so the checkpoint needs no Engram tables.

First version: synchronous gather on the host (indices to CPU, memmap rows, upload, dequant on the
GPU). The table reports cpu_offload=True so vLLM's Engram runs lookups through its prefetch path, which
sits behind eager-break boundaries (breakable CUDA graphs) on a side stream; set
VLLM_STRIX_DS41_ENGRAM_INLINE=1 for the inline (eager-only) path.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.logger import init_logger

logger = init_logger("vllm.strix.ds41")

ROW = 264
# Split each K7 lookup: publish both Engram layers' requests before layer 0 (host gathers run in parallel and
# overlap the GPU), wait only when each layer reads its rows. Graph-capturable (plain kernels in stream order).
_DEFER = os.environ.get("VLLM_STRIX_DS41_ENGRAM_DEFER", "0") == "1"


def _manifest() -> dict:
    path = os.environ.get("VLLM_STRIX_DS41_ENGRAM")
    if not path:
        from vllm.config import get_current_vllm_config

        path = os.path.join(get_current_vllm_config().model_config.model, "engram_manifest.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"strix ds41: Engram manifest not found ({path}); set VLLM_STRIX_DS41_ENGRAM")
    man = json.load(open(path))
    assert man["row_bytes"] == ROW and man["encoding"] == "e4m3_e8m0_32_row264", man.get("encoding")
    return man


class StrixEngramEmbedding(nn.Module):
    """Same sharding and lookup() contract as vLLM's ParallelEngramEmbedding (TP heads, no DP/peer)."""

    def __init__(self, num_embeddings, dim, head_sizes, block_size=32, cpu_offload=False, dp_shared_memory=False,
                 use_thp=False, packed_fp4=False, **_newer_vllm_kwargs):
        super().__init__()
        assert dim == 256 and block_size == 32, (dim, block_size)
        assert not packed_fp4, "strix Engram reader serves the FP8 tables (vLLM >= 0.34.1 packed_fp4 not supported)"
        self.packed_fp4 = False
        self.row_bytes = dim
        # True: Engram.prepare_embeddings goes through _start_prefetch (eager break, side stream), so the
        # host-side gather stays outside captured graphs
        self.stub = os.environ.get("VLLM_STRIX_DS41_ENGRAM_STUB", "0") == "1"  # speed experiments only: zeros
        self.use_k7 = not self.stub and os.environ.get("VLLM_STRIX_DS41_ENGRAM_K7", "1") == "1"
        self.cpu_offload = (not self.stub and not self.use_k7
                            and os.environ.get("VLLM_STRIX_DS41_ENGRAM_INLINE", "0") != "1")
        self.dp_shared_memory = False
        self.dp_size = 1
        self.peer_rows = 0
        self.num_embeddings, self.dim, self.block_size = num_embeddings, dim, block_size
        self.n_hash_cols = len(head_sizes)
        self.tp_size = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
        self.part_n_hash_cols = -(-self.n_hash_cols // self.tp_size)
        self.head_start = rank * self.part_n_hash_cols
        head_end = min(self.head_start + self.part_n_hash_cols, self.n_hash_cols)
        self.vocab_start_idx = sum(head_sizes[:self.head_start])
        self.vocab_end_idx = sum(head_sizes[:head_end])
        self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx
        man = _manifest()
        layer = next((v for v in man["layers"].values() if tuple(v["primes"]) == tuple(head_sizes)), None)
        if layer is None:
            raise RuntimeError(f"strix ds41: no Engram table with these {len(head_sizes)} head sizes in the manifest")
        by_head = {e["head"]: e for e in layer["heads"]}
        self._heads = []  # (first_row, rows, memmap) for this rank's heads, in order
        self._reader_id: int | None = None
        self._k7_max_tokens = 0
        if self.use_k7:
            from vllm_strix import _C
            from vllm_strix.ops import register_engram_reader

            tbl = _C.EngramTable()
            heads = []
            for h in range(self.head_start, head_end):
                e = by_head.get(h)
                if e is None:
                    raise RuntimeError(f"strix ds41: Engram head {h} is not in the manifest of this node")
                assert e["first_row"] == sum(head_sizes[:h]) and e["rows"] == head_sizes[h], (h, e)
                hd = _C.EngramHead()
                hd.path = e["path"]
                hd.offset = int(e["offset"])
                hd.rows = int(e["rows"])
                hd.first_row = int(e["first_row"])
                heads.append(hd)
            tbl.heads = heads
            self._n_local_heads = len(heads)
            max_tok = int(os.environ.get("VLLM_STRIX_ENGRAM_MAX_TOKENS", "8192"))
            threads = int(os.environ.get("VLLM_STRIX_ENGRAM_THREADS", "32"))  # prefill: cold NVMe row faults in parallel
            self._reader = _C.EngramReader([tbl], max_tok, threads)
            self._reader_id = register_engram_reader(self._reader)
            self._k7_max_tokens = max_tok
            logger.info_once("strix ds41: Engram K7 graph-capturable reader (heads %d-%d of %d, max_tok=%d, threads=%d)",
                             self.head_start, head_end - 1, self.n_hash_cols, max_tok, threads)
        else:
            for h in range(self.head_start, head_end):
                e = by_head.get(h)
                if e is None:
                    raise RuntimeError(f"strix ds41: Engram head {h} is not in the manifest of this node")
                assert e["first_row"] == sum(head_sizes[:h]) and e["rows"] == head_sizes[h], (h, e)
                mm = np.memmap(e["path"], np.uint8, "r", offset=e["offset"], shape=(e["rows"], ROW))
                self._heads.append((e["first_row"], e["rows"], mm))
            self._n_local_heads = len(self._heads)
            logger.info_once("strix ds41: Engram rows read from disk (heads %d-%d of %d per table, row264)",
                             self.head_start, head_end - 1, self.n_hash_cols)

    @property
    def _uses_small_host_pages(self) -> bool:
        return False

    def collapse_huge_pages(self) -> None:
        pass

    def lookup(self, indices: torch.Tensor, out: torch.Tensor, background: bool = False) -> None:
        if out.dtype != torch.bfloat16:
            raise NotImplementedError("strix ds41 Engram: packed (MXFP8) staging is not supported")
        T = indices.shape[0]
        if T == 0:
            return
        if self.stub:
            out[:T].zero_()
            return
        if self._reader_id is not None:
            P = self._n_local_heads
            if _DEFER and T <= self._k7_max_tokens and out.shape[1] == P:
                # prepare_embeddings (before layer 0): post now, wait when the layer reads its rows
                torch.ops.strix.engram_publish(self._reader_id, 0, indices, self.head_start, out[:T])
                self._pending = (out, T)
                return
            if T <= self._k7_max_tokens:
                torch.ops.strix.engram_lookup(self._reader_id, 0, indices, self.head_start, out[:T])
            else:
                for s in range(0, T, self._k7_max_tokens):
                    e = min(T, s + self._k7_max_tokens)
                    torch.ops.strix.engram_lookup(self._reader_id, 0, indices[s:e], self.head_start, out[s:e])
            if out.shape[1] > P:
                out[:T, P:].zero_()
            return
        P = len(self._heads)
        idx = indices[:, self.head_start:self.head_start + P].to("cpu", torch.int64).numpy()
        host = np.empty((T, P, ROW), dtype=np.uint8)
        for j, (first, rows, mm) in enumerate(self._heads):
            r = np.clip(idx[:, j] - first, 0, rows - 1)  # profiling/dummy runs pass arbitrary ids
            host[:, j] = mm[r]
        buf = torch.from_numpy(host).to(out.device)
        w = buf[..., :256].contiguous().view(torch.float8_e4m3fn).float()
        s = buf[..., 256:].contiguous().view(torch.float8_e8m0fnu).float()
        rows = (w.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        out[:T, :P].copy_(rows)
        if out.shape[1] > P:
            out[:T, P:].zero_()

    def finish_pending(self) -> None:
        """Second half of a deferred lookup (VLLM_STRIX_DS41_ENGRAM_DEFER): wait for the host gather, dequantise."""
        pending = getattr(self, "_pending", None)
        if pending is not None:
            out, T = pending
            self._pending = None
            torch.ops.strix.engram_wait(self._reader_id, 0, T, out[:T])

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_gather

        out = torch.empty((indices.shape[0], self.part_n_hash_cols, self.dim), dtype=torch.bfloat16,
                          device=indices.device)
        self.lookup(indices, out)
        if self.tp_size > 1:
            out = tensor_model_parallel_all_gather(out, dim=1)
        return out[:, :self.n_hash_cols]


def patch_engram() -> None:
    from vllm.models.deepseek_v41.common import engram as em

    if em.ParallelEngramEmbedding is not StrixEngramEmbedding:
        em.ParallelEngramEmbedding = StrixEngramEmbedding
    if _DEFER and not getattr(em.Engram._ready_rows, "_strix", False):
        orig_ready = em.Engram._ready_rows

        def _ready_rows(self, num_tokens):
            finish = getattr(self.embed_tokens, "finish_pending", None)
            if finish is not None:
                finish()
            return orig_ready(self, num_tokens)

        _ready_rows._strix = True
        em.Engram._ready_rows = _ready_rows
