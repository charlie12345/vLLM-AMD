#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage a Hugging Face safetensors checkpoint for direct dual-USB4 loading.

Supports two layouts without sshfs, NFS, or duplicating multi-hundred-GB weights:

1. Single-copy mode (model lives on ONE node, e.g. node1):
   Run on the peer node (node0):

       python3 scripts/usb4_link_model.py \
         --peer node1 \
         --remote-dir /models/GLM-5.3-REAP25-MLX-4bit \
         --local-dir  /models/GLM-5.3-REAP25-MLX-4bit

   Copies only the tiny metadata/tokenizer files (~15 MB), creates 0-byte
   placeholder `.safetensors` files, and writes `.strix_remote.json`. When
   `vllm serve` starts, `vllm-strix` streams all shards directly over the
   paired `/dev/tbstream0..3` USB4 links (~2.2-2.6 GiB/s, host-direct).

2. Split-NVMe mode (model split across BOTH nodes' drives, e.g. shards 1..20
   on node1 and shards 21..30 on node0):
   Run on node0:

       python3 scripts/usb4_link_model.py \
         --peer node1 \
         --remote-dir /models/GLM-5.3-REAP25-part1 \
         --local-shards-dir /models/GLM-5.3-REAP25-part2 \
         --local-dir /models/GLM-5.3-REAP25 \
         --peer-unified-dir /models/GLM-5.3-REAP25

   Assembles unified directories on BOTH nodes (symlinks to local shards +
   0-byte placeholders + `.strix_remote.json` for peer shards). Each node reads
   its local shards from NVMe and streams the missing shards over dual USB4.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys


def _ssh(peer: str, cmd: str) -> str:
    res = subprocess.run(
        ["ssh", peer, cmd],
        check=True,
        text=True,
        capture_output=True,
    )
    return res.stdout


def _list_remote_files(peer: str, remote_dir: str) -> tuple[list[str], list[str]]:
    py = (
        "import json, os, sys; d = sys.argv[1]; "
        "files = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))); "
        "shards = [f for f in files if f.endswith('.safetensors') and os.path.getsize(os.path.join(d, f)) > 0]; "
        "meta = [f for f in files if not f.endswith('.safetensors') and f != '.strix_remote.json']; "
        "print(json.dumps({'shards': shards, 'meta': meta}))"
    )
    out = _ssh(peer, f"python3 -c {shlex.quote(py)} {shlex.quote(remote_dir)}")
    info = json.loads(out)
    return info["shards"], info["meta"]


def _scp_files(src_prefix: str, files: list[str], dst_dir: str) -> None:
    if not files:
        return
    srcs = [f"{src_prefix}/{f}" for f in files]
    subprocess.run(["scp", "-q", *srcs, f"{dst_dir}/"], check=True)


def _stage_dir(
    dst_dir: str,
    local_shards_dir: str | None,
    local_shards: list[str],
    remote_shards: list[str],
    fallback_url_prefix: str,
) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    # Symlink local shards (if staging into a separate unified dir)
    if local_shards_dir and os.path.abspath(local_shards_dir) != os.path.abspath(dst_dir):
        for fn in local_shards:
            dst = os.path.join(dst_dir, fn)
            src = os.path.abspath(os.path.join(local_shards_dir, fn))
            if os.path.lexists(dst):
                os.unlink(dst)
            os.symlink(src, dst)
    # Create 0-byte placeholders for remote shards so vLLM discovers every shard filename
    remote_map: dict[str, str] = {}
    for fn in remote_shards:
        dst = os.path.join(dst_dir, fn)
        if os.path.lexists(dst):
            os.unlink(dst)
        open(dst, "wb").close()
        remote_map[fn] = f"{fallback_url_prefix.rstrip('/')}/{fn}"
    rmap_path = os.path.join(dst_dir, ".strix_remote.json")
    with open(rmap_path, "w") as f:
        json.dump(remote_map, f, indent=2)
        f.write("\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Prepare a local (and optionally peer) directory for direct dual-USB4 shard loading."
    )
    ap.add_argument("--peer", required=True, help="SSH host of the peer node (e.g. amd-halo or 192.168.68.67)")
    ap.add_argument("--remote-dir", required=True, help="Directory on --peer holding the peer's .safetensors shards")
    ap.add_argument("--local-dir", required=True, help="Target unified model directory on THIS node")
    ap.add_argument(
        "--local-shards-dir",
        default=None,
        help="Optional directory on THIS node holding local shards (split-NVMe mode)",
    )
    ap.add_argument(
        "--peer-unified-dir",
        default=None,
        help="In split-NVMe mode, also assemble the mirror unified directory at this path on --peer",
    )
    ap.add_argument(
        "--peer-http-url",
        default="http://127.0.0.1:18999",
        help="Optional HTTP fallback base URL recorded in .strix_remote.json (unused when USB4 is active)",
    )
    ap.add_argument(
        "--local-http-url",
        default="http://127.0.0.1:18999",
        help="Optional HTTP fallback base URL for THIS node when staging --peer-unified-dir",
    )
    args = ap.parse_args()

    remote_shards, remote_meta = _list_remote_files(args.peer, args.remote_dir)
    local_shards: list[str] = []
    local_meta: list[str] = []
    if args.local_shards_dir:
        for fn in sorted(os.listdir(args.local_shards_dir)):
            full = os.path.join(args.local_shards_dir, fn)
            if not os.path.isfile(full):
                continue
            if fn.endswith(".safetensors") and os.path.getsize(full) > 0:
                local_shards.append(fn)
            elif not fn.endswith(".safetensors") and fn != ".strix_remote.json":
                local_meta.append(fn)

    if not remote_shards and not local_shards:
        print("Error: no non-empty .safetensors shards found on peer or locally.", file=sys.stderr)
        return 1

    os.makedirs(args.local_dir, exist_ok=True)
    # Copy metadata files (config.json, tokenizer*, index.json, etc.) from peer
    missing_meta = [f for f in remote_meta if not os.path.exists(os.path.join(args.local_dir, f))]
    if missing_meta:
        print(f"Copying {len(missing_meta)} metadata files from {args.peer}:{args.remote_dir} -> {args.local_dir}")
        _scp_files(f"{args.peer}:{args.remote_dir}", missing_meta, args.local_dir)
    if args.local_shards_dir and os.path.abspath(args.local_shards_dir) != os.path.abspath(args.local_dir):
        for fn in local_meta:
            dst = os.path.join(args.local_dir, fn)
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(os.path.join(args.local_shards_dir, fn)), dst)

    remote_only_for_me = [f for f in remote_shards if f not in set(local_shards)]
    _stage_dir(
        args.local_dir,
        args.local_shards_dir,
        local_shards,
        remote_only_for_me,
        args.peer_http_url,
    )
    print(
        f"Staged {args.local_dir}: {len(local_shards)} local shards, "
        f"{len(remote_only_for_me)} USB4-remote shards (from {args.peer})"
    )

    if args.peer_unified_dir:
        peer_missing = [f for f in local_shards if f not in set(remote_shards)]
        # Copy any metadata files that only exist locally to peer unified dir
        peer_script = f"""
import json, os, shutil
dst = {args.peer_unified_dir!r}
src_shards_dir = {args.remote_dir!r}
remote_shards = {remote_shards!r}
remote_meta = {remote_meta!r}
peer_missing = {peer_missing!r}
fallback = {args.local_http_url!r}.rstrip("/")
os.makedirs(dst, exist_ok=True)
if os.path.abspath(src_shards_dir) != os.path.abspath(dst):
    for fn in remote_shards + remote_meta:
        p = os.path.join(dst, fn)
        if os.path.lexists(p):
            os.unlink(p)
        os.symlink(os.path.abspath(os.path.join(src_shards_dir, fn)), p)
rmap = {{}}
for fn in peer_missing:
    p = os.path.join(dst, fn)
    if os.path.lexists(p):
        os.unlink(p)
    open(p, "wb").close()
    rmap[fn] = f"{{fallback}}/{{fn}}"
with open(os.path.join(dst, ".strix_remote.json"), "w") as f:
    json.dump(rmap, f, indent=2)
    f.write("\\n")
print(f"Staged peer {{dst}}: {{len(remote_shards)}} local shards, {{len(peer_missing)}} USB4-remote shards")
"""
        print(_ssh(args.peer, f"python3 -c {shlex.quote(peer_script)}").strip())

    print("Done. Launch `vllm serve` on both nodes — vllm-strix will stream missing shards over dual USB4 automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
