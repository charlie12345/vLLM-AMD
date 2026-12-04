#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone host-wide anti-freeze memory & PSI watchdog for unified-memory APUs (gfx1151).

Protects an interactive Linux desktop (Strix Halo / Gorgon Halo) against ANY runaway
GPU/ROCm/Python process that consumes unified RAM faster than Linux can reclaim it.

Monitors `/proc/meminfo` (`MemAvailable`) and `/proc/pressure/memory` (`full avg10`)
every 250 ms. When headroom drops below `--min-free-gib` (default 8.0 GiB) or PSI
memory stalls exceed `--psi-full` (default 25%) near the floor, it finds the largest
non-desktop compute/GPU process (vllm, python, llama-server, etc.) and terminates it
so the kernel immediately reclaims its pinned `gpu_active` pages before a hang occurs.

Usage:
  # Run interactively in a terminal:
  python3 scripts/strix_mem_guard.py --min-free-gib 8.0

  # Install & start as a persistent user systemd service (no root needed):
  python3 scripts/strix_mem_guard.py --install-service --min-free-gib 8.0
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

# Never kill core desktop / session / editor processes
PROTECTED_COMMS = {
    "systemd", "init", "gnome-shell", "kwin_wayland", "kwin_x11", "plasmashell",
    "Xorg", "Xwayland", "sway", "hyprland", "mutter", "dbus-daemon", "dbus-broker",
    "pipewire", "wireplumber", "pulseaudio", "sshd", "NetworkManager", "tailscaled",
    "bash", "zsh", "fish", "tmux", "screen", "kitty", "alacritty", "wezterm-gui",
    "konsole", "gnome-terminal-", "code", "antigravity",
}

# Prefer killing heavy ML/GPU workloads first when choosing a victim
ML_KEYWORDS = ("vllm", "llama-server", "llama-cli", "ollama", "comfy", "pytest", "python")


def read_meminfo_gib() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(("MemTotal:", "MemAvailable:", "MemFree:", "CmaFree:")):
                    k, v = line.split(":", 1)
                    out[k] = int(v.strip().split()[0]) / (1024.0 * 1024.0)
    except OSError:
        pass
    # Subtract CmaFree (e.g. Linux 7.3 KHO scratch ~13 GiB) because non-movable
    # kernel allocations cannot use MIGRATE_CMA pages.
    if "MemAvailable" in out:
        out["UsableAvailable"] = max(0.0, out["MemAvailable"] - out.get("CmaFree", 0.0))
    return out


def read_psi_memory() -> tuple[float, float]:
    some10 = full10 = 0.0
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


def _proc_gpu_and_rss_kb(pid: int) -> tuple[int, int, str, str]:
    """Return (score_kb, rss_kb, comm, cmdline) for a PID owned by current user."""
    my_uid = os.getuid()
    rss_kb = 0
    comm = ""
    uid = -1
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Name:"):
                    comm = line.split(":", 1)[1].strip()
                elif line.startswith("Uid:"):
                    uid = int(line.split()[1])
                elif line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
        if uid != my_uid or comm in PROTECTED_COMMS:
            return 0, 0, "", ""
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\x00", b" ").decode("utf-8", "ignore").strip()
    except OSError:
        return 0, 0, "", ""

    # Check if this process holds /dev/kfd open (ROCm GPU process -> highest priority victim!)
    has_kfd = False
    try:
        fd_dir = f"/proc/{pid}/fd"
        for fd in os.listdir(fd_dir):
            try:
                target = os.readlink(f"{fd_dir}/{fd}")
                if target == "/dev/kfd":
                    has_kfd = True
                    break
            except OSError:
                pass
    except OSError:
        pass

    score = rss_kb
    if has_kfd:
        score += 100 * 1024 * 1024  # strongly prioritize ROCm GPU processes (TTM gpu_active isn't in VmRSS!)
    if any(k in cmd.lower() for k in ML_KEYWORDS):
        score += 10 * 1024 * 1024
    return score, rss_kb, comm, cmd


def pick_victim() -> tuple[int, int, str, str] | None:
    my_pid = os.getpid()
    best: tuple[int, int, int, str, str] | None = None
    for ent in os.listdir("/proc"):
        if not ent.isdigit():
            continue
        pid = int(ent)
        if pid == my_pid:
            continue
        score, rss_kb, comm, cmd = _proc_gpu_and_rss_kb(pid)
        if score <= 0:
            continue
        if best is None or score > best[0]:
            best = (score, pid, rss_kb, comm, cmd)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def kill_victim(
    pid: int, rss_kb: int, comm: str, cmd: str, reason: str, avail: float, full10: float,
    cma_free: float = 0.0, immediate_kill: bool = False,
) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    msg = (
        f"[strix-host-guard] {ts} {reason} (UsableAvail={avail:.2f} GiB, CmaFree={cma_free:.2f} GiB, PSI full10={full10:.1f}%) "
        f"-> terminating PID={pid} ({comm}, RSS={rss_kb/1024:.0f} MiB): {cmd[:140]}\n"
    )
    sys.stderr.write(msg)
    sys.stderr.flush()
    try:
        with open("/tmp/strix-mem-guard.log", "a", encoding="utf-8") as lf:
            lf.write(msg)
    except OSError:
        pass
    try:
        os.kill(pid, signal.SIGKILL if immediate_kill else signal.SIGTERM)
    except OSError:
        return
    if immediate_kill:
        return
    # Wait up to 0.5s for clean exit, then SIGKILL so kernel reclaims gpu_active immediately
    for _ in range(5):
        time.sleep(0.1)
        if not os.path.exists(f"/proc/{pid}"):
            return
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def install_user_service(min_free_gib: float, psi_full: float, interval: float) -> None:
    unit_dir = os.path.expanduser("~/.config/systemd/user")
    os.makedirs(unit_dir, exist_ok=True)
    unit_path = os.path.join(unit_dir, "strix-mem-guard.service")
    script_path = os.path.abspath(__file__)
    unit = f"""[Unit]
Description=Strix/Gorgon Halo Anti-Freeze Memory & PSI Watchdog
After=default.target

[Service]
Type=simple
ExecStart={sys.executable} {script_path} --min-free-gib {min_free_gib} --psi-full {psi_full} --interval {interval}
Restart=always
RestartSec=2
OOMScoreAdjust=-500
CPUSchedulingPolicy=other
Nice=-5

[Install]
WantedBy=default.target
"""
    with open(unit_path, "w", encoding="utf-8") as f:
        f.write(unit)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", "strix-mem-guard.service"], check=True)
    print(f"Installed and started user service: {unit_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Strix/Gorgon Halo anti-freeze memory & PSI watchdog")
    ap.add_argument("--min-free-gib", type=float, default=8.0, help="MemAvailable abort floor in GiB (default: 8.0)")
    ap.add_argument("--psi-full", type=float, default=25.0, help="PSI full avg10 %% abort threshold near floor (default: 25.0)")
    ap.add_argument("--interval", type=float, default=0.1, help="Poll interval in seconds (default: 0.1)")
    ap.add_argument("--install-service", action="store_true", help="Install & start as a persistent user systemd service")
    args = ap.parse_args()

    if args.install_service:
        install_user_service(args.min_free_gib, args.psi_full, args.interval)
        return 0

    min_gib = args.min_free_gib
    warn_gib = min_gib + 4.0
    panic_gib = max(3.5, min_gib * 0.70)
    below_streak = 0
    mi0 = read_meminfo_gib()
    print(
        f"[strix-host-guard] watching host RAM (min_free={min_gib:.1f} GiB non-CMA, panic={panic_gib:.1f} GiB, "
        f"usable_now={mi0.get('UsableAvailable', 0.0):.1f} GiB, CmaFree={mi0.get('CmaFree', 0.0):.1f} GiB, "
        f"psi_full>={args.psi_full:.0f}%, interval={args.interval*1000:.0f}ms)",
        flush=True,
    )

    while True:
        time.sleep(args.interval)
        mi = read_meminfo_gib()
        avail = mi.get("UsableAvailable")
        cma_free = mi.get("CmaFree", 0.0)
        if avail is None:
            continue
        some10, full10 = read_psi_memory()

        trigger_reason = ""
        immediate = False
        if avail < panic_gib:
            trigger_reason = f"UsableAvailable (non-CMA) < panic floor {panic_gib:.1f} GiB"
            immediate = True
        elif avail < min_gib:
            below_streak += 1
            if below_streak >= 2:
                trigger_reason = f"UsableAvailable (non-CMA) < safety floor {min_gib:.1f} GiB"
        else:
            below_streak = 0

        if not trigger_reason and full10 >= args.psi_full and avail < warn_gib:
            trigger_reason = f"PSI memory full avg10={full10:.1f}% >= {args.psi_full:.1f}%"

        if trigger_reason:
            victim = pick_victim()
            if victim is not None:
                kill_victim(*victim, trigger_reason, avail, full10, cma_free=cma_free, immediate_kill=immediate)
                below_streak = 0
                time.sleep(1.0)  # let kernel finish reclaiming pages
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
