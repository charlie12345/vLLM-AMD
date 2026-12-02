#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-command host setup for mainline Linux 7.2+ thunderbolt_stream (/dev/tbstream0..3).
# Run on BOTH Strix/Gorgon Halo machines connected by 1 or 2 USB4 / Thunderbolt 4 cables.
#
# Usage:
#   sudo ./scripts/usb4_setup.sh                      # bring up /dev/tbstream* & auto-configure firewall if active
#   sudo ./scripts/usb4_setup.sh --user "$USER"       # also chown devices to $USER
#   sudo ./scripts/usb4_setup.sh --install-service    # persist across reboots & kernel updates
#   sudo ./scripts/usb4_setup.sh --no-firewall        # skip automatic firewalld/ufw port opening (TCP 29500-29501)
set -euo pipefail

STREAMS_PER_CABLE=2
OWNER_USER="${SUDO_USER:-}"
OWNER_GROUP="render"
INSTALL_SERVICE=0
OPEN_FIREWALL=1

while [ $# -gt 0 ]; do
  case "$1" in
    --user) OWNER_USER="$2"; shift 2 ;;
    --group) OWNER_GROUP="$2"; shift 2 ;;
    --streams-per-cable) STREAMS_PER_CABLE="$2"; shift 2 ;;
    --install-service) INSTALL_SERVICE=1; shift ;;
    --open-firewall) OPEN_FIREWALL=1; shift ;;
    --no-firewall) OPEN_FIREWALL=0; shift ;;
    -h|--help)
      sed -n '3,10p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run as root (e.g. sudo $0 $*)" >&2
  exit 1
fi

# 1. Load mainline thunderbolt_stream module (Linux 7.2+ CONFIG_USB4_STREAM=m)
if ! modprobe thunderbolt_stream 2>/dev/null; then
  echo "ERROR: Could not load 'thunderbolt_stream'." >&2
  echo "Requires Linux 7.2+ with CONFIG_USB4_STREAM=m and CONFIG_USB4_CONFIGFS=y." >&2
  echo "Current kernel: $(uname -r)" >&2
  exit 1
fi

# Ensure configfs is mounted
if ! mountpoint -q /sys/kernel/config 2>/dev/null; then
  mount -t configfs none /sys/kernel/config
fi

STREAM_ROOT=/sys/kernel/config/thunderbolt/stream
if [ ! -d "$STREAM_ROOT" ]; then
  echo "ERROR: $STREAM_ROOT not found (check CONFIG_USB4_CONFIGFS=y and USB4 cable link)." >&2
  exit 1
fi

# 2. Create 2 stream endpoints (data0, data1) per connected USB4 peer cable
shopt -s nullglob
services=("$STREAM_ROOT"/*)
shopt -u nullglob

if [ "${#services[@]}" -eq 0 ]; then
  echo "WARNING: No connected USB4 peer stream services found under $STREAM_ROOT." >&2
  echo "Make sure the USB4 cable(s) are plugged into both machines and both hosts are powered on." >&2
else
  for svc in "${services[@]}"; do
    [ -d "$svc" ] || continue
    for ((i = 0; i < STREAMS_PER_CABLE; i++)); do
      mkdir -p "$svc/data$i"
    done
  done
fi

# 3. Set device permissions so both non-root users and Docker containers can open /dev/tbstream*
shopt -s nullglob
devs=(/dev/tbstream*)
shopt -u nullglob

if [ "${#devs[@]}" -gt 0 ]; then
  if getent group "$OWNER_GROUP" >/dev/null 2>&1; then
    chgrp "$OWNER_GROUP" "${devs[@]}"
    chmod 0660 "${devs[@]}"
  fi
  if [ -n "$OWNER_USER" ] && id "$OWNER_USER" >/dev/null 2>&1; then
    chown "$OWNER_USER" "${devs[@]}"
  fi
  echo "USB4 streams ready (${#devs[@]} devices):"
  ls -l "${devs[@]}"
else
  echo "No /dev/tbstream* devices appeared yet."
fi

# 4. Optional: install persistent boot service + udev rule (survives reboots & kernel updates)
if [ "$INSTALL_SERVICE" -eq 1 ]; then
  install -D -m 0755 "$0" /usr/local/sbin/strix-usb4-setup.sh

  cat >/etc/modules-load.d/tbstream.conf <<'EOF'
thunderbolt_stream
EOF

  cat >/etc/udev/rules.d/99-tbstream.rules <<EOF
SUBSYSTEM=="misc", KERNEL=="tbstream[0-9]*", GROUP="${OWNER_GROUP}", MODE="0660"
EOF
  udevadm control --reload-rules 2>/dev/null || true

  USER_FLAG=""
  [ -n "$OWNER_USER" ] && USER_FLAG="--user ${OWNER_USER}"
  cat >/etc/systemd/system/strix-usb4-streams.service <<EOF
[Unit]
Description=Create Strix/Gorgon Halo USB4 /dev/tbstream endpoints
After=local-fs.target sys-kernel-config.mount systemd-udev-settle.service
Wants=systemd-udev-settle.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/strix-usb4-setup.sh --no-firewall --group ${OWNER_GROUP} --streams-per-cable ${STREAMS_PER_CABLE} ${USER_FLAG}

[Install]
WantedBy=multi-user.target
EOF

  systemctl daemon-reload
  systemctl enable strix-usb4-streams.service
  echo "Installed persistent udev rule (/etc/udev/rules.d/99-tbstream.rules) and systemd service (strix-usb4-streams.service)."
fi

# 5. Auto-detect active host firewall and open LAN rendezvous/sync ports (TCP 29500-29501)
if [ "$OPEN_FIREWALL" -eq 1 ]; then
  if command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active -q firewalld 2>/dev/null; then
    if firewall-cmd --query-port=29500-29501/tcp >/dev/null 2>&1; then
      echo "firewalld detected: TCP 29500-29501 already open."
    else
      firewall-cmd --add-port=29500-29501/tcp --permanent
      firewall-cmd --reload
      echo "firewalld detected: opened TCP 29500-29501 (persistent)."
    fi
  elif command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
    if ufw status 2>/dev/null | grep -qE "29500:29501/tcp.*ALLOW"; then
      echo "ufw detected: TCP 29500-29501 already open."
    else
      ufw allow 29500:29501/tcp >/dev/null
      echo "ufw detected: opened TCP 29500-29501."
    fi
  elif command -v nft >/dev/null 2>&1 && nft list ruleset 2>/dev/null | grep -qE "hook input.*policy drop"; then
    echo "NOTE: Custom nftables drop policy detected — make sure LAN TCP ports 29500-29501 are allowed between nodes."
  elif command -v iptables >/dev/null 2>&1 && iptables -S INPUT 2>/dev/null | grep -qE "^-P INPUT (DROP|REJECT)"; then
    echo "NOTE: Custom iptables INPUT DROP/REJECT policy detected — make sure LAN TCP ports 29500-29501 are allowed between nodes."
  else
    echo "No active host firewall detected (TCP 29500-29501 unobstructed)."
  fi
fi
