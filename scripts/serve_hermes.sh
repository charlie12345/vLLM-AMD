#!/usr/bin/env bash
# Serve real Qwen3-235B-A22B-Instruct-2507 on the Strix pair for Hermes / agents:
# OpenAI API on 127.0.0.1:8080 (the port hermes-model-tunnel forwards to amd-halo:18090), 262K context,
# prefix caching, Qwen3 tool calls, EAGLE3 k=1. Production Inkling must be down (held by the
# inkling-pair-abl 99-hold drop-in while this runs).
#   serve_hermes.sh up [w4|dwq]    (default w4)
#   serve_hermes.sh down
set -uo pipefail
cd /home/caf/vllm-strix
AWQ=/home/caf/models/Qwen3-235B-A22B-Instruct-2507-AWQ
DWQ=/home/caf/models/Qwen3-235B-A22B-Instruct-2507-3bit-DWQ
EAGLE=/home/caf/models/Qwen3-235B-A22B-Instruct-2507-eagle3
NAME=qwen3-235b-a22b-strix
LOGDIR=/home/caf/vllm-strix/bench/serve
mkdir -p "$LOGDIR"
log() { echo "[$(date +%T)] $*" | tee -a "$LOGDIR/serve.log"; }

mount_ro() { mkdir -p "$1"; mountpoint -q "$1" || sshfs -o ro,reconnect,ServerAliveInterval=15 amd-halo:"$1" "$1"; }

case "${1:-}" in
  up)
    variant=${2:-w4}
    systemctl --user is-active -q inkling-pair-abl && { log "inkling-pair-abl is running; stop it first"; exit 1; }
    mount_ro "$AWQ" || { log "sshfs mount failed"; exit 1; }
    export PORT=8080 TAG=serve LOGDIR VLLM_STRIX_LOAD_CLONE=1 VLLM_STRIX_MOE_SPLIT=1
    if [ "$variant" = dwq ]; then
      mount_ro "$DWQ" || { log "sshfs mount (dwq) failed"; exit 1; }
      export VLLM_STRIX_W3_MLX=$DWQ
    fi
    ARGS="--served-model-name $NAME --max-model-len 262144 --max-num-seqs 4 --kv-cache-memory-bytes 34359738368 \
--safetensors-load-strategy eager --enable-auto-tool-choice --tool-call-parser hermes --distributed-timeout-seconds 7200 \
--speculative-config '{\"model\":\"$EAGLE\",\"num_speculative_tokens\":1}'"
    log "starting $variant ($NAME) on :8080"
    scripts/strix_pair.sh up $AWQ $ARGS
    # memory watchdog while loading (a load once grew GPU memory until the OOM killer hit Firefox)
    for i in $(seq 3600); do
      curl -sf localhost:8080/health >/dev/null && { log "up after ${i}s"; exit 0; }
      systemctl --user is-active -q vllm-strix-r0 || { log "rank 0 exited; see $LOGDIR/serve-r0.log"; exit 1; }
      ma=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
      if [ "$ma" -lt 30 ]; then log "WATCHDOG: MemAvailable ${ma}G, killing rank 0"; systemctl --user kill -s SIGKILL vllm-strix-r0; exit 1; fi
      sleep 1
    done
    log "not up after an hour"; exit 1
    ;;
  down)
    TAG=serve LOGDIR=$LOGDIR scripts/strix_pair.sh down
    log "stopped"
    ;;
  *) echo "usage: $0 up [w4|dwq] | down"; exit 2 ;;
esac
