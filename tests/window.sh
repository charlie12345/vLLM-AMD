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

pstate_stop() {
  [ -n "${PSTATE_PID:-}" ] && kill -TERM $PSTATE_PID 2>/dev/null
  ssh amd-halo 'f=/tmp/strix-pstate.pid; [ -f $f ] && kill -TERM $(cat $f) 2>/dev/null; rm -f $f' 2>/dev/null
  PSTATE_PID=
}
restore() {
  [ -n "${MEMWD:-}" ] && kill $MEMWD 2>/dev/null
  pstate_stop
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
    w3bias)
      timeout 900 $VPY tests/test_w3_bias.py > "$OUT/w3bias.txt" 2>&1; log "w3bias rc=$? $(grep -c '^OK ' "$OUT/w3bias.txt") ok / $(grep -c '^BAD' "$OUT/w3bias.txt") bad"
      ;;
    w3)
      timeout 900 $VPY tests/test_w3.py > "$OUT/w3.txt" 2>&1; log "w3 rc=$? $(grep -c '^OK ' "$OUT/w3.txt") ok / $(grep -c '^BAD' "$OUT/w3.txt") bad"
      ;;
    moeroute)
      timeout 600 $VPY tests/test_moe_route.py > "$OUT/moeroute.txt" 2>&1; log "moeroute rc=$? $(grep -c '^OK ' "$OUT/moeroute.txt") ok / $(grep -c '^BAD' "$OUT/moeroute.txt") bad"
      ;;
    w4nr)
      timeout 600 $VPY tests/tune_w4_nr.py > "$OUT/w4nr.txt" 2>&1; log "w4nr rc=$?"
      ;;
    launch)
      for v in "" "HIP_FORCE_DEV_KERNARG=1" "ROC_USE_FGS_KERNARG=0" "ROC_SKIP_KERNEL_ARG_COPY=1" "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0" "DEBUG_HIP_GRAPH_CLASSIC_PATH=1" "DEBUG_HIP_GRAPH_BATCH_SIZE=64" "HIP_FORCE_DEV_KERNARG=1 ROC_SKIP_KERNEL_ARG_COPY=1"; do
        r=$(env $v timeout 120 $VPY tests/graph_launch.py 2>&1 | tail -1); log "launch [${v:-default}]: $r"
      done
      ;;
    real)
      # REAL weights: checkpoint on amd-halo, desktop reads it over sshfs at the same path (plain options:
      # max_read=1048576 + kernel_cache returned corrupted data with this sshfs)
      RM=${REAL_MODEL:-/home/caf/models/Qwen3-235B-A22B-Instruct-2507-AWQ}
      mkdir -p "$RM"
      mountpoint -q "$RM" || sshfs -o ro,reconnect,ServerAliveInterval=15 amd-halo:"$RM" "$RM" || { log "real: sshfs mount failed"; exit 1; }
      if [ -n "${REAL_W3_MLX:-}" ]; then  # distilled 3-bit experts (MLX checkpoint on halo)
        mkdir -p "$REAL_W3_MLX"
        mountpoint -q "$REAL_W3_MLX" || sshfs -o ro,reconnect,ServerAliveInterval=15 amd-halo:"$REAL_W3_MLX" "$REAL_W3_MLX" || { log "real: sshfs mount (mlx) failed"; exit 1; }
        export VLLM_STRIX_W3_MLX=$REAL_W3_MLX
      fi
      # eager: read each shard into RAM, then copy (mmap'd sshfs pages got pinned by amdgpu -> OOM)
      ARGS="--max-model-len 8192 --max-num-seqs 4 --kv-cache-memory-bytes 8589934592 --safetensors-load-strategy eager ${EXTRA_ARGS:-}"
      tag=${REAL_TAG:-real}
      export R0_MEMMAX=${R0_MEMMAX:-40G}
      # per-expert copies from views into the eager shard buffer grew GTT ~35 GiB per shard: clone first
      export VLLM_STRIX_LOAD_CLONE=${VLLM_STRIX_LOAD_CLONE:-1}
      free -g | head -2 > "$OUT/free-before-$tag.txt"
      log "real $tag: starting pair on $RM"
      # memory watchdog: log meminfo + GTT every 5 s; SIGKILL rank 0 if MemAvailable < 30 GiB (a graceful
      # stop kept loading and grew GTT to 160 GiB)
      ( while true; do
          ma=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
          echo "$(date +%T) avail=${ma}G $(awk '/^(MemFree|Cached|AnonPages|Shmem|Unevictable|Mlocked|Writeback|Dirty|SUnreclaim|KReclaimable):/ {printf "%s=%dG ", $1, $2/1048576}' /proc/meminfo) gtt=$(( $(gtt) / 1073741824 ))G" >> "$OUT/mem-$tag.txt"
          if [ "$ma" -lt 30 ]; then echo "$(date +%T) WATCHDOG: MemAvailable ${ma}G, killing rank 0" >> "$OUT/mem-$tag.txt"; systemctl --user kill -s SIGKILL vllm-strix-r0; fi
          sleep 5
        done ) & MEMWD=$!
      TAG=$tag LOGDIR=$OUT scripts/strix_pair.sh up $RM $ARGS
      up=0
      for i in $(seq 3000); do
        curl -sf localhost:8000/health >/dev/null && { up=1; break; }
        systemctl --user is-active -q vllm-strix-r0 || break
        sleep 1
      done
      if [ $up = 1 ]; then
        log "real $tag: up after ${i}s"
        timeout 2400 $VPY tests/quality_client.py "$OUT/quality-$tag.json" > "$OUT/quality-$tag.txt" 2>&1; log "real $tag quality rc=$?: $(tr '\n' ' ' < "$OUT/quality-$tag.txt" | cut -c1-500)"
        timeout 1200 $VPY tests/bench_client.py > "$OUT/bench-$tag.jsonl" 2>&1; log "real $tag bench rc=$?: $(tr '\n' ' ' < "$OUT/bench-$tag.jsonl")"
      else
        log "real $tag: did not come up; see $OUT/$tag-r0.log"
      fi
      TAG=$tag LOGDIR=$OUT scripts/strix_pair.sh down
      kill $MEMWD 2>/dev/null
      log "real $tag memory: $(grep -c WATCHDOG "$OUT/mem-$tag.txt") watchdog stops; min avail $(grep -o 'avail=[0-9]*' "$OUT/mem-$tag.txt" | cut -d= -f2 | sort -n | head -1)G"
      ssh amd-halo "cat $OUT/$tag-r1.log" > "$OUT/$tag-r1.log" 2>/dev/null
      gtt_wait; halo_gtt_wait
      ping_streams || { log "stream ping failed after real $tag"; exit 1; }
      ;;
    tlb)
      timeout 900 $VPY tests/tlb_moe_dec.py > "$OUT/tlb.txt" 2>&1; log "tlb rc=$?"
      ;;
    moedec)
      [ "${CLOCKS:-0}" = 1 ] && { tests/clock_sampler.sh 8 > "$OUT/clocks-moedec.txt" 2>&1 & }
      timeout 900 $VPY tests/tune_moe_dec.py > "$OUT/moedec.txt" 2>&1; log "moedec rc=$? $(grep -c BAD "$OUT/moedec.txt") bad"
      ;;
    ceiling)
      timeout 900 $VPY tests/ceiling_wmma.py > "$OUT/ceiling.txt" 2>&1; log "ceiling rc=$?"
      ;;
    hy4prof)
      R101=/home/caf/rocm101/lib/python3.12/site-packages/_rocm_sdk_devel
      G=/home/caf/models/Hy4-flash-GGUF
      LD_LIBRARY_PATH=$R101/lib timeout 1500 $R101/bin/rocprofv3 --kernel-trace --output-format csv -d $OUT/hy4prof -- \
        /home/caf/inference-lab/hy4/bin/strix-hy4-rows $G/Hy4-flash-Q4_K_M-00001-of-00002.gguf $G/Hy4-flash-Q4_K_M-00002-of-00002.gguf \
        --ids-file /home/caf/inference-lab/hy4/spec_code.ids --context 4096 --reps 5 > "$OUT/hy4prof.txt" 2>&1
      log "hy4prof rc=$? $(grep -E 'step median' "$OUT/hy4prof.txt")"
      python3 tests/hy4_prof_summary.py $OUT/hy4prof > "$OUT/hy4prof-summary.txt" 2>&1
      ;;
    hy4pre)
      R101=/home/caf/rocm101/lib/python3.12/site-packages/_rocm_sdk_devel
      G=/home/caf/models/Hy4-flash-GGUF
      LD_LIBRARY_PATH=$R101/lib timeout 1500 $R101/bin/rocprofv3 --kernel-trace --output-format csv -d $OUT/hy4pre -- \
        /home/caf/inference-lab/hy4/bin/strix-hy4-rows $G/Hy4-flash-Q4_K_M-00001-of-00002.gguf $G/Hy4-flash-Q4_K_M-00002-of-00002.gguf \
        --content long=/home/caf/vllm-strix/tests/models/hy4_long6k.ids --prompt-rows 2048 --context 8192 --spec 8 > "$OUT/hy4pre.txt" 2>&1
      log "hy4pre rc=$? $(grep -E 'PRIME|PLAIN|prefill' "$OUT/hy4pre.txt" | head -3 | tr '\n' ' ')"
      python3 tests/hy4_prof_summary.py $OUT/hy4pre > "$OUT/hy4pre-summary.txt" 2>&1
      ;;
    inkprof)
      R101=/home/caf/rocm101/lib/python3.12/site-packages/_rocm_sdk_devel
      IB=/home/caf/inference-lab/inkling-pair-serve-20261123g/bin/strix-inkling2-mini-serve
      IM=/home/caf/models/inkling-2-mini
      ssh amd-halo 'systemctl --user start gorgon-inkling-pair-abl'
      env STRIX_INK_DSPARK=${INK_DSPARK:-3} STRIX_INK_DSPARK_ADAPT=1 STRIX_INK_DSPARK_MAX_CONTEXT=262144 STRIX_INK_DSPARK_VOCAB=$IM/dspark-vocab16k.bin \
        STRIX_INK_TP_RANK=0 STRIX_INK_SERVE_PEER=192.168.68.67:18450 STRIX_INK_SERVE_PAIR_APPEND=1 \
        STRIX_INK_ABLATE=$IM/abliteration/inkling-2-mini-abliterated.safetensors LD_LIBRARY_PATH=$R101/lib \
        $R101/bin/rocprofv3 --kernel-trace --output-format csv -d $OUT/inkprof -- \
        $IB $IM/hf/model-00001-of-00001.safetensors --host 127.0.0.1 --port 8081 --alias ink --ctx 32768 --reasoning-budget 4096 --temperature 0.7 \
        > "$OUT/inkprof.txt" 2>&1 &
      IPID=$!
      up=0; for i in $(seq 600); do curl -sf localhost:8081/health | grep -q '"status":"ok"' && { up=1; break; }; kill -0 $IPID 2>/dev/null || break; sleep 1; done
      if [ $up = 1 ]; then
        $VPY - > "$OUT/inkprof-req.txt" 2>&1 <<'PY'
import requests, time, json
b = {"model": "ink", "messages": [{"role": "user", "content": "Write a long, detailed essay about the history of the printing press."}],
     "max_tokens": 256, "temperature": 0}
t = time.perf_counter(); r = requests.post("http://127.0.0.1:8081/v1/chat/completions", json=b, timeout=600).json()
print(json.dumps(r.get("usage")), round(time.perf_counter() - t, 2), "s")
PY
        log "inkprof request: $(cat "$OUT/inkprof-req.txt" | tail -1)"
      else
        log "inkprof: rank 0 did not come up"
      fi
      kill -TERM $IPID 2>/dev/null; for i in $(seq 120); do kill -0 $IPID 2>/dev/null || break; sleep 1; done
      ssh amd-halo 'systemctl --user stop gorgon-inkling-pair-abl'
      python3 tests/hy4_prof_summary.py $OUT/inkprof > "$OUT/inkprof-summary.txt" 2>&1
      ;;
    pairsweep)
      for mp in 2048 4096 8192; do
        ssh amd-halo "cd ~/vllm-strix && VLLM_STRIX_USB4_MIN_PART=$mp GLOO_SOCKET_IFNAME=enp191s0 timeout 300 $VPY tests/test_usb4_pair.py 1 192.168.68.68" > "$OUT/pair$mp-r1.txt" 2>&1 &
        VLLM_STRIX_USB4_MIN_PART=$mp GLOO_SOCKET_IFNAME=enp191s0 timeout 300 $VPY tests/test_usb4_pair.py 0 192.168.68.68 > "$OUT/pair$mp-r0.txt" 2>&1
        wait; log "min_part $mp: $(grep -E 'eager +(8192|14336|65536|16777216) B|graph:|ALL' "$OUT/pair$mp-r0.txt" | tr -s ' ' | tr '\n' ' ')"
      done
      ping_streams || { log "stream ping failed after pairsweep"; exit 1; }
      ;;
    attn)
      timeout 900 $VPY tests/test_attn.py > "$OUT/attn.txt" 2>&1; log "attn rc=$? $(grep -cE '^OK ' "$OUT/attn.txt") ok / $(grep -cE '^BAD' "$OUT/attn.txt") bad"
      timeout 900 $VPY tests/test_attn_seg.py > "$OUT/attn_seg.txt" 2>&1; log "attn_seg rc=$? $(grep -cE '^OK ' "$OUT/attn_seg.txt") ok / $(grep -cE '^BAD' "$OUT/attn_seg.txt") bad"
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
      ARGS="--load-format dummy --max-model-len 8192 --max-num-seqs 4 --kv-cache-memory-bytes 8589934592 --trust-remote-code ${EXTRA_ARGS:-}"
      for variant in ${VARIANTS:-stock strix}; do
        q=1; [ $variant = stock ] && q=0
        if [ -n "${PSTATE:-}" ]; then
          python3 tests/pstate_hold.py $PSTATE 3600 > "$OUT/pstate-r0.txt" 2>&1 & PSTATE_PID=$!
          ssh amd-halo "nohup python3 ~/vllm-strix/tests/pstate_hold.py $PSTATE 3600 > /tmp/strix-pstate.log 2>&1 & echo \$! > /tmp/strix-pstate.pid"
          sleep 1; log "pstate $PSTATE: r0 $(head -1 "$OUT/pstate-r0.txt") / r1 $(ssh amd-halo head -1 /tmp/strix-pstate.log)"
        fi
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
          if [ "${CLOCKS:-0}" = 1 ]; then
            tests/clock_sampler.sh 25 > "$OUT/clocks-$variant-r0.txt" 2>&1 &
            ssh amd-halo "~/vllm-strix/tests/clock_sampler.sh 25" > "$OUT/clocks-$variant-r1.txt" 2>&1 &
          fi
          [ "${DET:-0}" = 1 ] && { timeout 600 $VPY tests/det_client.py > "$OUT/det-$variant${DET_TAG:-}.jsonl" 2>&1; log "det: $(tr '\n' ' ' < "$OUT/det-$variant${DET_TAG:-}.jsonl" | cut -c1-600)"; }
          timeout 1200 $VPY tests/bench_client.py > "$OUT/bench-$variant.jsonl" 2>&1; log "vllm $variant bench rc=$?: $(tr '\n' ' ' < "$OUT/bench-$variant.jsonl")"
        else
          log "vllm $variant: did not come up; see $OUT/$variant-r0.log"
        fi
        TAG=$variant LOGDIR=$OUT scripts/strix_pair.sh down
        pstate_stop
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
        timeout 900 $VPY tests/profile_client.py $PD ${PREFILL_TOKENS:-2048} prefill > "$OUT/profile-prefill.txt" 2>&1; log "prefill profile rc=$?"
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
