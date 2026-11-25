# SPDX-License-Identifier: Apache-2.0
"""Hold an amdgpu context with a stable power state (no root: render-node ioctl) until killed or
for N seconds. Usage: pstate_hold.py [peak|standard|min_sclk|min_mclk] [seconds]. The kernel maps
PEAK to the SMU's profile-peak level (max fclk/sclk); it reverts when the context is freed/closed."""
import ctypes
import fcntl
import os
import signal
import struct
import sys
import time

OPS = {"standard": 1, "min_sclk": 2, "min_mclk": 3, "peak": 4}
IOCTL = (3 << 30) | (16 << 16) | (ord("d") << 8) | (0x40 + 0x02)  # DRM_IOWR(CMD_BASE+AMDGPU_CTX, 16)


def ctx(fd, op, flags=0, ctx_id=0):
    buf = bytearray(struct.pack("IIIi", op, flags, ctx_id, 0))
    fcntl.ioctl(fd, IOCTL, buf)
    return struct.unpack("IIII", buf)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "peak"
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    fd = os.open("/dev/dri/renderD128", os.O_RDWR)
    cid = ctx(fd, 1)[0]
    ctx(fd, 6, OPS[mode], cid)
    got = ctx(fd, 5, 0, cid)[0]
    print(f"stable pstate set: {mode} (readback flags {got})", flush=True)
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *a: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *a: stop.__setitem__(0, True))
    t0 = time.time()
    while not stop[0] and time.time() - t0 < secs:
        time.sleep(0.2)
    ctx(fd, 6, 0, cid)
    ctx(fd, 2, 0, cid)
    os.close(fd)
    print("stable pstate released", flush=True)


if __name__ == "__main__":
    main()
