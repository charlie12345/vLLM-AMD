#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sample the GPU DPM levels (sclk / mclk / fclk current state) every 50 ms for $1 seconds.
D=$(ls -d /sys/class/drm/card*/device | while read d; do [ -f $d/pp_dpm_mclk ] && echo $d; done | head -1)
end=$(( $(date +%s) + ${1:-10} ))
while [ $(date +%s) -lt $end ]; do
  echo "$(date +%s.%N | cut -c1-14) sclk=$(grep '\*' $D/pp_dpm_sclk | awk '{print $2}') mclk=$(grep '\*' $D/pp_dpm_mclk | awk '{print $2}') fclk=$(grep '\*' $D/pp_dpm_fclk | awk '{print $2}') busy=$(cat $D/gpu_busy_percent)"
  sleep 0.05
done
