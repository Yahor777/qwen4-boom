#!/usr/bin/env bash
set -u
OUT="$1"
while true; do
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=',' read -r pid mem; do
    pid="$(echo "$pid" | tr -d ' ')"
    mem="$(echo "$mem" | tr -d ' MiB')"
    if [ -n "$mem" ] && [ "$mem" -ge 6144 ] 2>/dev/null; then
      echo "ABORT: pid=$pid reached ${mem}MiB >= 6144MiB at $(date -Is)" >> "$OUT/vram_guard_corrected.log"
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  sleep 0.2
done
