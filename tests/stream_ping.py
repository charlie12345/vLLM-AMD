#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-stream USB4 ping: both nodes run it at once with the same device; each writes N bytes and reads N bytes with a
select timeout, verifies the pattern, closes cleanly. Usage: stream_ping.py /dev/tbstreamK RANK [bytes] [timeout_s]"""
import os, select, sys, threading, time
dev, rank = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 22
tmo = float(sys.argv[4]) if len(sys.argv) > 4 else 15.0
pat = lambda r: bytes(((i * 131 + r) & 0xFF) for i in range(256)) * (n // 256)
fd = os.open(dev, os.O_RDWR)
res = {"w": 0, "r": b""}
def writer():
    buf, off, end = pat(rank), 0, time.time() + tmo
    while off < len(buf) and time.time() < end:
        _, w, _ = select.select([], [fd], [], 0.5)
        if w: off += os.write(fd, buf[off:off + (1 << 20)])
    res["w"] = off
t = threading.Thread(target=writer); t.start()
got, end = bytearray(), time.time() + tmo
while len(got) < n and time.time() < end:
    r, _, _ = select.select([fd], [], [], 0.5)
    if r: got += os.read(fd, min(1 << 20, n - len(got)))
t.join(); os.close(fd)
ok = len(got) == n and bytes(got) == pat(1 - rank)
print(f"{os.uname().nodename} {dev} wrote {res['w']}/{n} read {len(got)}/{n} {'OK' if ok else 'FAIL'}")
