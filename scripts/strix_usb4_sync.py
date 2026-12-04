#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-SSH automatic model metadata sync & USB4 shard staging for dual-node TP=2.

Run identically on both Node 0 (--node-rank 0) and Node 1 (--node-rank 1) right
before `vllm serve` (called automatically by the Docker entrypoint).

What it does:
  1. Connects Rank 0 and Rank 1 over a short-lived TCP rendezvous on
     MASTER_ADDR:(MASTER_PORT + 1) — no SSH keys, no scp, no sshfs, no NFS.
  2. Exchanges the list of local `.safetensors` shards and small metadata files
     (`config.json`, `tokenizer*`, `model.safetensors.index.json`, etc.) for
     each model directory (main model + optional draft/speculator model).
  3. Transfers ONLY the tiny missing metadata files (~15 MB, <0.2s) over TCP.
  4. Creates 0-byte `.safetensors` placeholders + `.strix_remote.json` for any
     shard present only on the peer node.
  5. Hands off to `vllm serve`, where `vllm-strix` streams all missing weights
     directly over the paired dual-USB4 `/dev/tbstream0..3` channels at
     2.2-2.6 GiB/s (host-direct, zero GPU kernels, POSIX_FADV_DONTNEED).

Supports all three storage layouts automatically:
  - Single copy on Node 0 (Node 1 directory can be completely empty)
  - Single copy on Node 1 (Node 0 directory can be completely empty)
  - Split-NVMe (part of the shards on Node 0, the rest on Node 1)
  - Full local copy on both nodes (no-op)
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import time
from typing import Any

MAX_META_BYTES = 128 << 20  # 128 MiB cap per metadata file


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r == 0:
            raise EOFError(f"Peer closed connection after {got}/{n} bytes")
        got += r
    return bytes(buf)


def _send_msg(sock: socket.socket, obj: Any) -> None:
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack("<Q", len(raw)))
    sock.sendall(raw)


def _recv_msg(sock: socket.socket) -> Any:
    (n,) = struct.unpack("<Q", _recv_exact(sock, 8))
    return json.loads(_recv_exact(sock, n).decode("utf-8"))


def _send_file(sock: socket.socket, path: str) -> None:
    size = os.path.getsize(path)
    sock.sendall(struct.pack("<Q", size))
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            sock.sendall(chunk)


def _recv_file(sock: socket.socket, dst_path: str) -> int:
    (size,) = struct.unpack("<Q", _recv_exact(sock, 8))
    tmp_path = dst_path + ".strix_tmp"
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    rem = size
    with open(tmp_path, "wb") as f:
        while rem > 0:
            chunk = sock.recv(min(1 << 20, rem))
            if not chunk:
                raise EOFError(f"Unexpected EOF receiving {dst_path} ({rem} bytes left)")
            f.write(chunk)
            rem -= len(chunk)
    os.replace(tmp_path, dst_path)
    return size


def _scan_dir(model_dir: str) -> tuple[list[str], list[str]]:
    """Return (non-empty safetensors shard names, non-shard metadata relative paths)."""
    os.makedirs(model_dir, exist_ok=True)
    shards: list[str] = []
    meta: list[str] = []
    for entry in sorted(os.listdir(model_dir)):
        if entry == ".strix_remote.json" or entry.endswith(".strix_tmp"):
            continue
        full = os.path.join(model_dir, entry)
        if os.path.isfile(full):
            sz = os.path.getsize(full)
            if entry.endswith(".safetensors"):
                if sz > 0:
                    shards.append(entry)
            elif sz <= MAX_META_BYTES:
                meta.append(entry)
        elif os.path.isdir(full) and not entry.startswith("."):
            # Sync small metadata subdirectories (e.g. Qwen4's tokenizer-compat/).
            for root, dirs, files in os.walk(full):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for fn in sorted(files):
                    if fn.endswith(".strix_tmp") or fn.endswith(".safetensors"):
                        continue
                    p = os.path.join(root, fn)
                    if os.path.isfile(p) and os.path.getsize(p) <= MAX_META_BYTES:
                        meta.append(os.path.relpath(p, model_dir))
    return shards, meta


def _connect_pair(
    rank: int, master_addr: str, port: int, timeout: float
) -> socket.socket:
    deadline = time.monotonic() + timeout
    if rank == 0:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", port))
        srv.listen(1)
        srv.settimeout(2.0)
        print(f"[strix-sync] rank 0 listening on 0.0.0.0:{port} for peer...", flush=True)
        try:
            while True:
                try:
                    conn, addr = srv.accept()
                    conn.settimeout(timeout)
                    print(f"[strix-sync] peer connected from {addr[0]}:{addr[1]}", flush=True)
                    return conn
                except TimeoutError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out after {timeout}s waiting for rank 1 on port {port}")
        finally:
            srv.close()
    else:
        print(f"[strix-sync] rank 1 connecting to {master_addr}:{port}...", flush=True)
        while True:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(5.0)
            try:
                s.connect((master_addr, port))
                s.settimeout(timeout)
                print(f"[strix-sync] connected to rank 0 at {master_addr}:{port}", flush=True)
                return s
            except OSError:
                s.close()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out after {timeout}s connecting to {master_addr}:{port}")
                time.sleep(0.5)


def _sync_one_dir(
    sock: socket.socket,
    rank: int,
    model_dir: str,
    peer_http_url: str,
) -> None:
    my_shards, my_meta = _scan_dir(model_dir)
    my_info = {"shards": my_shards, "meta": my_meta}
    if rank == 0:
        _send_msg(sock, my_info)
        peer_info = _recv_msg(sock)
    else:
        peer_info = _recv_msg(sock)
        _send_msg(sock, my_info)

    peer_shards: list[str] = peer_info["shards"]
    peer_meta: list[str] = peer_info["meta"]

    my_meta_set = set(my_meta)
    peer_meta_set = set(peer_meta)
    need_meta_from_peer = sorted(peer_meta_set - my_meta_set)
    send_meta_to_peer = sorted(my_meta_set - peer_meta_set)

    # Transfer missing small metadata files in deterministic order: rank 0 -> rank 1, then rank 1 -> rank 0.
    if rank == 0:
        for fn in send_meta_to_peer:
            _send_file(sock, os.path.join(model_dir, fn))
        for fn in need_meta_from_peer:
            sz = _recv_file(sock, os.path.join(model_dir, fn))
            print(f"[strix-sync] recv meta {fn} ({sz / 1024:.1f} KiB)", flush=True)
    else:
        for fn in need_meta_from_peer:
            sz = _recv_file(sock, os.path.join(model_dir, fn))
            print(f"[strix-sync] recv meta {fn} ({sz / 1024:.1f} KiB)", flush=True)
        for fn in send_meta_to_peer:
            _send_file(sock, os.path.join(model_dir, fn))

    # Stage 0-byte placeholders + .strix_remote.json for shards present only on peer.
    my_shard_set = set(my_shards)
    peer_shard_set = set(peer_shards)
    all_shards = my_shard_set | peer_shard_set
    if not all_shards:
        raise RuntimeError(
            f"No non-empty .safetensors shards found on either node for {model_dir!r}"
        )

    missing_for_me = sorted(peer_shard_set - my_shard_set)
    rmap_path = os.path.join(model_dir, ".strix_remote.json")

    if missing_for_me:
        remote_map: dict[str, str] = {}
        for fn in missing_for_me:
            p = os.path.join(model_dir, fn)
            if os.path.lexists(p):
                if os.path.getsize(p) > 0:
                    continue
                os.unlink(p)
            open(p, "wb").close()
            remote_map[fn] = f"{peer_http_url.rstrip('/')}/{fn}"
        with open(rmap_path, "w") as f:
            json.dump(remote_map, f, indent=2)
            f.write("\n")
    elif os.path.isfile(rmap_path):
        os.unlink(rmap_path)

    # Validate index.json if present so missing shards fail fast with a clear message.
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path) as f:
            wm = json.load(f).get("weight_map", {})
        indexed_shards = set(wm.values())
        absent = sorted(indexed_shards - all_shards)
        if absent:
            raise RuntimeError(
                f"{model_dir}: {len(absent)} shards listed in model.safetensors.index.json "
                f"are missing on BOTH nodes (first few: {absent[:5]})"
            )

    print(
        f"[strix-sync] {model_dir}: {len(my_shards)} local shards, "
        f"{len(missing_for_me)} USB4-remote shards (meta synced: +{len(need_meta_from_peer)} / ->{len(send_meta_to_peer)})",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Zero-SSH metadata sync & USB4 shard staging between rank 0 and rank 1."
    )
    ap.add_argument("--node-rank", type=int, required=True, choices=(0, 1))
    ap.add_argument("--master-addr", required=True, help="Rank 0 IP/hostname")
    ap.add_argument("--sync-port", type=int, default=29501, help="TCP rendezvous port (default: 29501)")
    ap.add_argument("--timeout", type=float, default=600.0, help="Peer rendezvous timeout in seconds")
    ap.add_argument(
        "--dir",
        action="append",
        dest="dirs",
        required=True,
        help="Model directory path to sync (may be passed multiple times, e.g. main + draft model)",
    )
    ap.add_argument(
        "--peer-http-url",
        default="http://127.0.0.1:18999",
        help="Fallback URL recorded in .strix_remote.json (unused when dual-USB4 is active)",
    )
    args = ap.parse_args()

    sock = _connect_pair(args.node_rank, args.master_addr, args.sync_port, args.timeout)
    try:
        for d in args.dirs:
            _sync_one_dir(sock, args.node_rank, d, args.peer_http_url)
        # Clean completion handshake so neither side exits before the peer finishes writing files.
        if args.node_rank == 0:
            _send_msg(sock, {"done": True})
            _recv_msg(sock)
        else:
            _recv_msg(sock)
            _send_msg(sock, {"done": True})
    finally:
        sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
