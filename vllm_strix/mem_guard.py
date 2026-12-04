# SPDX-License-Identifier: Apache-2.0
"""Self-aware anti-freeze memory & PSI watchdog for unified-memory APUs (gfx1151).

On AMD Strix / Gorgon Halo unified-memory systems, ROCm/TTM GPU allocations
(`gpu_active`) pin unswappable kernel pages outside typical user cgroup limits.
If a model allocation or runaway KV/workspace growth exhausts the last few GiB
of `MemAvailable` before hitting `ttm.pages_limit`, the Linux desktop compositor
and kernel syscalls can stall or hard-freeze.

This lightweight daemon thread samples `/proc/meminfo` (`MemAvailable`) and
`/proc/pressure/memory` (Linux PSI `full avg10`) every 200 ms. If free headroom
drops below the safety floor (default 8.0 GiB on desktop / rank 0, 5.0 GiB on
headless workers) or sustained memory pressure stalls occur, it logs a forensic
report to stderr + `/tmp/strix-mem-guard.log` and immediately terminates this
process so the kernel reclaims all GPU pages before the host can hang.

Controls (environment variables):
  VLLM_STRIX_MEM_GUARD         : "1" (default on gfx1151) or "0" to disable
  VLLM_STRIX_MEM_GUARD_MIN_GIB : Hard MemAvailable floor in GiB (default: 8.0 desktop / 5.0 headless)
  VLLM_STRIX_MEM_GUARD_PSI     : PSI full avg10 % abort threshold when near floor (default: 25.0)
  VLLM_STRIX_MEM_GUARD_INTERVAL: Poll interval seconds (default: 0.2)
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time

logger = logging.getLogger("vllm.strix.mem_guard")
_STARTED = False


def read_meminfo_gib() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(("MemTotal:", "MemAvailable:", "MemFree:", "SwapFree:", "CmaFree:")):
                    k, v = line.split(":", 1)
                    kb = int(v.strip().split()[0])
                    out[k] = kb / (1024.0 * 1024.0)
    except OSError:
        pass
    # Linux MemAvailable counts MIGRATE_CMA pages (e.g. Linux 7.3 KHO scratch = ~13 GiB),
    # which non-movable kernel allocations (GFP_NOIO/NOFS, page tables, slab, btrfs, GPU TTM)
    # CANNOT use. Subtract CmaFree to get true kernel-usable headroom.
    if "MemAvailable" in out:
        out["UsableAvailable"] = max(0.0, out["MemAvailable"] - out.get("CmaFree", 0.0))
    return out


def read_psi_memory() -> tuple[float, float]:
    """Return (some_avg10, full_avg10) from /proc/pressure/memory, or (0.0, 0.0)."""
    some10 = 0.0
    full10 = 0.0
    try:
        with open("/proc/pressure/memory", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if not parts:
                    continue
                val = 0.0
                for p in parts[1:]:
                    if p.startswith("avg10="):
                        val = float(p.split("=", 1)[1])
                        break
                if parts[0] == "some":
                    some10 = val
                elif parts[0] == "full":
                    full10 = val
    except OSError:
        pass
    return some10, full10


def _default_min_gib() -> float:
    env_val = os.environ.get("VLLM_STRIX_MEM_GUARD_MIN_GIB", "").strip()
    if env_val:
        return max(1.0, float(env_val))
    # Headless workers (e.g. --headless / no GUI session) need less OS reserve than an interactive desktop.
    is_headless = "--headless" in sys.argv
    has_gui = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if is_headless and not has_gui:
        return 5.0
    return 8.0


def _abort_now(
    reason: str,
    avail_gib: float,
    total_gib: float,
    some10: float,
    full10: float,
    cma_free_gib: float = 0.0,
    immediate: bool = False,
) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    pid = os.getpid()
    msg = (
        f"\n[strix-mem-guard] {ts} PID={pid} EMERGENCY ABORT ({reason}) — "
        f"UsableAvail={avail_gib:.2f}/{total_gib:.1f} GiB (CmaFree={cma_free_gib:.2f} GiB), "
        f"PSI some10={some10:.1f}% full10={full10:.1f}% — "
        f"releasing GPU memory to prevent host freeze!\n"
    )
    try:
        sys.stderr.write(msg)
        sys.stderr.flush()
    except Exception:
        pass
    try:
        with open("/tmp/strix-mem-guard.log", "a", encoding="utf-8") as lf:
            lf.write(msg)
    except OSError:
        pass

    if immediate:
        os._exit(137)

    # Try SIGTERM first for clean unwind, then hard os._exit(137) after 0.5s if blocked in hipMalloc/ioctl.
    def _hard_kill() -> None:
        time.sleep(0.5)
        os._exit(137)

    threading.Thread(target=_hard_kill, daemon=True).start()
    try:
        os.kill(pid, signal.SIGTERM)
    except Exception:
        os._exit(137)
    time.sleep(1.0)
    os._exit(137)


def _guard_loop(min_gib: float, psi_full_limit: float, interval: float) -> None:
    warn_gib = min_gib + 4.0
    panic_gib = max(3.5, min_gib * 0.70)
    below_streak = 0
    warned = False

    while True:
        time.sleep(interval)
        mi = read_meminfo_gib()
        avail = mi.get("UsableAvailable")
        total = mi.get("MemTotal", 0.0)
        cma_free = mi.get("CmaFree", 0.0)
        if avail is None:
            continue
        some10, full10 = read_psi_memory()

        if avail < panic_gib:
            _abort_now(
                f"UsableAvailable (non-CMA) < panic floor {panic_gib:.1f} GiB",
                avail, total, some10, full10, cma_free, immediate=True,
            )
            return

        if avail < min_gib:
            below_streak += 1
            if below_streak >= 2:
                _abort_now(
                    f"UsableAvailable (non-CMA) < safety floor {min_gib:.1f} GiB",
                    avail, total, some10, full10, cma_free, immediate=False,
                )
                return
        else:
            below_streak = 0

        if full10 >= psi_full_limit and avail < warn_gib:
            _abort_now(
                f"PSI memory full avg10={full10:.1f}% >= {psi_full_limit:.1f}% with UsableAvail={avail:.2f} GiB",
                avail, total, some10, full10, cma_free, immediate=False,
            )
            return

        if avail < warn_gib and not warned:
            warned = True
            logger.warning(
                "[strix-mem-guard] low non-CMA headroom: UsableAvail=%.2f GiB (CmaFree=%.2f GiB, abort floor=%.1f GiB, PSI full10=%.1f%%)",
                avail,
                cma_free,
                min_gib,
                full10,
            )
        elif avail >= warn_gib + 2.0:
            warned = False


def start() -> None:
    global _STARTED
    if _STARTED or os.environ.get("VLLM_STRIX_MEM_GUARD", "1") == "0":
        return
    min_gib = _default_min_gib()
    psi_limit = float(os.environ.get("VLLM_STRIX_MEM_GUARD_PSI", "25.0"))
    interval = max(0.05, float(os.environ.get("VLLM_STRIX_MEM_GUARD_INTERVAL", "0.1")))
    _STARTED = True
    t = threading.Thread(
        target=_guard_loop,
        args=(min_gib, psi_limit, interval),
        name="strix-mem-guard",
        daemon=True,
    )
    t.start()
    mi = read_meminfo_gib()
    logger.info(
        "[strix-mem-guard] active (min_free=%.1f GiB non-CMA, panic=%.1f GiB, usable_now=%.1f GiB, CmaFree=%.1f GiB, psi_full>=%.0f%%, poll=%.0fms)",
        min_gib,
        max(3.5, min_gib * 0.70),
        mi.get("UsableAvailable", 0.0),
        mi.get("CmaFree", 0.0),
        psi_limit,
        interval * 1000.0,
    )
