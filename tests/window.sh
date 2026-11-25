#!/usr/bin/env bash
# Model-test window for vllm-strix: stop the Inkling pair, run the kernel, loopback, USB4 pair
# and vLLM tests, restore the Inkling pair whatever happens. Run with run_in_background.
#   window.sh [stages...]   stages: kernels loopback pair vllm  (default: all)
set -uo pipefail
cd /home/caf/vllm-strix
VPY=/home/caf/vllm-usb4/venv/bin/python
OUT=/home/caf/vllm-strix/bench/$(date +%Y%m%d-%H%M)
mkdir -p "$OUT"
STAGES=${*:-kernels loopback pair vllm}
log() { echo "[$(date +%T)] $*"; }
gtt() { cat /sys/class/drm/card*/device/mem_info_gtt_used | sort -n | tail -1; }
gtt_wait() { for i in $(seq 180); do [ "$(gtt)" -lt 8589934592 ] && return 0; sleep 1; done; log "GTT still busy: $(gtt)"; return 1; }
halo_gtt_wait() { ssh amd-halo 'for i in $(seq 180); do g=$(cat /sys/class/drm/card*/device/mem_info_gtt_used | sort -n | tail -1); [ $g -lt 8589934592 ] && exit 0; sleep 1; done; exit 1'; }

restore() {
  log "restore: stopping any vLLM pair"
  TAG=x scripts/strix_pair.sh down >/dev/null 2>&1
  gtt_wait; halo_gtt_wait
  log "restore: halo hop/config errors since window start: $(ssh amd-halo "journalctl -k --since '$START' --no-pager 2>/dev/null | grep -ciE 'hop deactivation|timeout reading config'")"
  systemctl --user reset-failed inkling-pair-abl 2>/dev/null
  systemctl --user start inkling-pair-abl
  for i in $(seq 600); do curl -sf localhost:8080/health | grep -q '"status":"ok"' && break; sleep 1; done
  log "restore: inkling $(curl -s localhost:8080/health | head -c 200)"
  log "window end"
}

START=$(date '+%Y-%m-%d %H:%M:%S')
log "window start; output in $OUT; stages: $STAGES"
trap restore EXIT
systemctl --user stop inkling-pair-abl
gtt_wait && halo_gtt_wait || { log "GPU memory did not drain"; exit 1; }
ssh amd-halo 'systemctl --user is-active gorgon-inkling-pair-abl' && { log "halo follower still active"; exit 1; }
log "inkling down; GTT desktop $(gtt)"

ping_streams() {
  local bad=0
  for k in 0 1 2 3; do
    ssh amd-halo "timeout 30 python3 ~/inference-lab/hy4/stream_ping.py /dev/tbstream$k 1 4194304 15" > "$OUT/ping$k-r1.txt" 2>&1 &
    timeout 30 python3 /home/caf/inference-lab/hy4/tools/stream_ping.py /dev/tbstream$k 0 4194304 15 > "$OUT/ping$k-r0.txt" 2>&1 || bad=1
    wait || bad=1
    log "stream $k: $(tail -1 "$OUT/ping$k-r0.txt")"
  done
  return $bad
}

for st in $STAGES; do
  case $st in
    kernels)
      log "kernels: correctness + bench"
      timeout 900 $VPY tests/test_w4.py --bench > "$OUT/kernels.txt" 2>&1; log "kernels rc=$? $(grep -cE '^OK ' "$OUT/kernels.txt") ok / $(grep -cE '^BAD' "$OUT/kernels.txt") bad"
      ;;
    w8)
      timeout 900 $VPY tests/test_w8.py --bench > "$OUT/w8.txt" 2>&1; log "w8 rc=$? $(grep -cE '^OK ' "$OUT/w8.txt") ok / $(grep -cE '^BAD' "$OUT/w8.txt") bad"
      ;;
    moewmma)
      timeout 1200 $VPY tests/test_moe_wmma.py --bench > "$OUT/moewmma.txt" 2>&1; log "moewmma rc=$? $(grep -cE '^OK ' "$OUT/moewmma.txt") ok / $(grep -cE '^BAD' "$OUT/moewmma.txt") bad"
      ;;
    ceiling)
      timeout 900 $VPY tests/ceiling_wmma.py > "$OUT/ceiling.txt" 2>&1; log "ceiling rc=$?"
      ;;
    tunemoe)
      timeout 3000 $VPY tests/tune_moe.py 128 4096 768 8 > "$OUT/tunemoe.txt" 2>&1; log "tunemoe rc=$? $(tail -1 "$OUT/tunemoe.txt")"
      ;;
    tune)
      timeout 900 $VPY tests/tune_w4.py > "$OUT/tune.txt" 2>&1; log "tune rc=$?"
      ;;
    loopback)
      timeout 300 $VPY tests/test_channel_loopback.py > "$OUT/loopback.txt" 2>&1; log "loopback rc=$? $(tail -1 "$OUT/loopback.txt")"
      ;;
    pair)
      ping_streams || { log "stream ping failed; skipping USB4 stages"; exit 1; }
      ssh amd-halo "cd ~/vllm-strix && GLOO_SOCKET_IFNAME=enp191s0 timeout 300 $VPY tests/test_usb4_pair.py 1 192.168.68.68" > "$OUT/pair-r1.txt" 2>&1 &
      GLOO_SOCKET_IFNAME=enp191s0 timeout 300 $VPY tests/test_usb4_pair.py 0 192.168.68.68 > "$OUT/pair-r0.txt" 2>&1; rc=$?
      wait; log "pair rc=$rc $(tail -1 "$OUT/pair-r0.txt") / $(tail -1 "$OUT/pair-r1.txt")"
      ping_streams || { log "stream ping failed after pair test"; exit 1; }
      ;;
    vllm)
      M=${MODEL:-/home/caf/vllm-strix/tests/models/qwen235b_awq_cfg}
      ARGS="--load-format dummy --max-model-len 8192 --max-num-seqs 4 --kv-cache-memory-bytes 8589934592 --trust-remote-code"
      for variant in ${VARIANTS:-stock strix}; do
        q=1; [ $variant = stock ] && q=0
        log "vllm $variant: starting pair"
        VLLM_STRIX_QUANT=$q TAG=$variant LOGDIR=$OUT scripts/strix_pair.sh up $M $ARGS
        up=0
        for i in $(seq 1500); do
          curl -sf localhost:8000/health >/dev/null && { up=1; break; }
          systemctl --user is-active -q vllm-strix-r0 || break
          sleep 1
        done
        if [ $up = 1 ]; then
          log "vllm $variant: up after ${i}s"
          timeout 1200 $VPY tests/bench_client.py > "$OUT/bench-$variant.jsonl" 2>&1; log "vllm $variant bench rc=$?: $(tr '\n' ' ' < "$OUT/bench-$variant.jsonl")"
        else
          log "vllm $variant: did not come up; see $OUT/$variant-r0.log"
        fi
        TAG=$variant LOGDIR=$OUT scripts/strix_pair.sh down
        ssh amd-halo "cat $OUT/$variant-r1.log" > "$OUT/$variant-r1.log" 2>/dev/null
        gtt_wait; halo_gtt_wait
        ping_streams || { log "stream ping failed after vllm $variant"; exit 1; }
      done
      ;;
    profile)
      M=/home/caf/vllm-strix/tests/models/qwen235b_awq_cfg
      PD=$OUT/trace; mkdir -p $PD
      ARGS="--load-format dummy --max-model-len 8192 --max-num-seqs 4 --kv-cache-memory-bytes 8589934592 --trust-remote-code"
      log "profile: starting strix pair with torch profiler"
      TAG=profile LOGDIR=$OUT scripts/strix_pair.sh up $M $ARGS --profiler-config "'{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PD\",\"torch_profiler_with_stack\":false}'"
      up=0
      for i in $(seq 1500); do curl -sf localhost:8000/health >/dev/null && { up=1; break; }; systemctl --user is-active -q vllm-strix-r0 || break; sleep 1; done
      if [ $up = 1 ]; then
        timeout 900 $VPY tests/bench_client.py > "$OUT/bench-profile-run.jsonl" 2>&1
        timeout 900 $VPY tests/profile_client.py $PD 64 > "$OUT/profile.txt" 2>&1; log "profile rc=$?: $(head -3 "$OUT/profile.txt" | tr '\n' ' ')"
        rm -rf $PD/*; timeout 900 $VPY tests/profile_client.py $PD 2048 prefill > "$OUT/profile-prefill.txt" 2>&1; log "prefill profile rc=$?"
      else
        log "profile: did not come up"
      fi
      TAG=profile LOGDIR=$OUT scripts/strix_pair.sh down
      ssh amd-halo "cat $OUT/profile-r1.log" > "$OUT/profile-r1.log" 2>/dev/null
      gtt_wait; halo_gtt_wait
      ping_streams || { log "stream ping failed after profile"; exit 1; }
      ;;
  esac
done
