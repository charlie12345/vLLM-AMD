#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Preflight diagnostic for AMD Strix Halo / Gorgon Halo (gfx1151) + dual-USB4 TP=2.
#
# Usage:
#   ./scripts/strix_doctor.sh                 # check this machine
#   ./scripts/strix_doctor.sh --peer 192.168.68.67  # also test LAN reachability to peer
set -euo pipefail

PEER_IP=""
while [ $# -gt 0 ]; do
  case "$1" in
    --peer) PEER_IP="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,7p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

PASS=0; WARN=0; FAIL=0
ok()   { echo -e "\033[32m[OK]\033[0m   $*"; PASS=$((PASS + 1)); }
warn() { echo -e "\033[33m[WARN]\033[0m $*"; WARN=$((WARN + 1)); }
fail() { echo -e "\033[31m[FAIL]\033[0m $*"; FAIL=$((FAIL + 1)); }

echo "=== vllm-strix preflight check ($(hostname)) ==="

# 1. Kernel version & thunderbolt_stream
KREL=$(uname -r)
KMAJ=$(echo "$KREL" | cut -d. -f1)
KMIN=$(echo "$KREL" | cut -d. -f2 | sed 's/[^0-9].*//')
if [ "$KMAJ" -gt 7 ] || { [ "$KMAJ" -eq 7 ] && [ "$KMIN" -ge 2 ]; }; then
  ok "Kernel $KREL (>= 7.2 mainline thunderbolt_stream supported)"
else
  warn "Kernel $KREL (< 7.2): dual-USB4 TP=2 needs Linux 7.2+ (CONFIG_USB4_STREAM=m); single-node TP=1 still works"
fi

# 2. gfx1151 GPU & /dev/kfd + /dev/dri permissions
GFX=$(grep -h "^gfx_target_version " /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | awk '$2 != 0 {print $2; exit}' || true)
if [ "$GFX" = "110501" ]; then
  ok "ROCm KFD detected gfx1151 (Strix / Gorgon Halo)"
elif [ -n "$GFX" ]; then
  warn "ROCm KFD detected gfx_target_version=$GFX (expected 110501 for gfx1151)"
else
  fail "No ROCm KFD GPU detected (/sys/class/kfd missing or amdgpu not loaded)"
fi

if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then
  ok "/dev/kfd is readable & writable by $(id -un)"
else
  fail "/dev/kfd is not accessible by $(id -un) — add user to 'render' & 'video' groups: sudo usermod -aG render,video \$USER"
fi

# 3. Unified memory (GTT / TTM limit vs total RAM)
RAM_KIB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
RAM_GIB=$((RAM_KIB / 1048576))
GTT_BYTES=$(cat /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null | sort -nr | head -n1 || echo 0)
GTT_GIB=$((GTT_BYTES / 1073741824))
TTM_PAGES=$(cat /sys/module/ttm/parameters/pages_limit 2>/dev/null || echo 0)
TTM_GIB=$((TTM_PAGES * 4096 / 1073741824))

# Recommend ~90% of RAM in 4K pages (176 GiB for 192 GiB, 112 GiB for 128 GiB)
REC_GIB=$((RAM_GIB - 12))
[ "$REC_GIB" -lt 64 ] && REC_GIB=$((RAM_GIB * 85 / 100))
REC_PAGES=$((REC_GIB * 262144))

if [ "$GTT_GIB" -ge $((RAM_GIB * 75 / 100)) ]; then
  ok "Unified GPU memory: ${GTT_GIB} GiB GTT usable out of ${RAM_GIB} GiB RAM (ttm.pages_limit=${TTM_PAGES} ~${TTM_GIB} GiB)"
else
  fail "Unified GPU memory capped at ${GTT_GIB} GiB / ${RAM_GIB} GiB RAM (stock Linux 50% TTM limit)!"
  echo "       Fix: add to kernel boot params (GRUB_CMDLINE_LINUX) and reboot:"
  echo "       iommu=pt ttm.pages_limit=${REC_PAGES} ttm.page_pool_size=${REC_PAGES}"
fi

# 4. USB4 /dev/tbstream* devices & permissions
shopt -s nullglob
TBDEVS=(/dev/tbstream[0-9]*)
shopt -u nullglob
if [ "${#TBDEVS[@]}" -ge 4 ]; then
  RW_OK=1
  for d in "${TBDEVS[@]}"; do
    [ -r "$d" ] && [ -w "$d" ] || RW_OK=0
  done
  if [ "$RW_OK" -eq 1 ]; then
    ok "Dual-USB4 streams ready (${#TBDEVS[@]} devices: ${TBDEVS[*]}, rw OK)"
  else
    fail "${#TBDEVS[@]} /dev/tbstream* devices exist but $(id -un) lacks rw access — run: sudo ./scripts/usb4_setup.sh --install-service"
  fi
elif [ "${#TBDEVS[@]}" -ge 2 ]; then
  warn "Only ${#TBDEVS[@]} USB4 streams found (${TBDEVS[*]}): single-cable TP=2 works; plug 2nd USB4 cable for 4-stream speed"
else
  warn "No /dev/tbstream* devices found (fine for single-node TP=1; for dual-USB4 TP=2 run: sudo ./scripts/usb4_setup.sh --install-service)"
fi

# 5. Host firewall status for TCP 29500-29501
if command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active -q firewalld 2>/dev/null; then
  if firewall-cmd --query-port=29500-29501/tcp >/dev/null 2>&1; then
    ok "firewalld active and TCP 29500-29501 is open"
  else
    warn "firewalld active and TCP 29500-29501 may be blocked — run: sudo ./scripts/usb4_setup.sh --install-service"
  fi
elif command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
  if ufw status 2>/dev/null | grep -qE "29500:29501/tcp.*ALLOW"; then
    ok "ufw active and TCP 29500-29501 is open"
  else
    warn "ufw active and TCP 29500-29501 may be blocked — run: sudo ./scripts/usb4_setup.sh --install-service"
  fi
else
  ok "No active firewalld/ufw blocking TCP 29500-29501"
fi

# 6. Container runtime (Docker / Podman)
if command -v docker >/dev/null 2>&1; then
  ok "Docker found ($(docker --version 2>/dev/null | head -n1))"
elif command -v podman >/dev/null 2>&1; then
  ok "Podman found ($(podman --version 2>/dev/null | head -n1))"
else
  warn "Neither docker nor podman found (fine for native venv install; install docker or podman for Docker Compose Quick Start)"
fi

# 7. Optional peer LAN reachability check
if [ -n "$PEER_IP" ]; then
  if ping -c 1 -W 2 "$PEER_IP" >/dev/null 2>&1; then
    NIC=$(ip -o route get "$PEER_IP" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev") print $(i+1)}' || true)
    ok "Peer $PEER_IP reachable over LAN (interface: ${NIC:-unknown})"
  else
    fail "Peer $PEER_IP is not reachable via ping"
  fi
fi

echo "=== Summary: ${PASS} passed, ${WARN} warnings, ${FAIL} failed ==="
[ "$FAIL" -eq 0 ]
