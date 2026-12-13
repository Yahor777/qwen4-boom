#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="results/boom_final/densec_ownerfallback_cache4096_critical_path/raw"
mkdir -p "$OUT"
FALLBACK="/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf"
JOINT="/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf"
VRAM_LIMIT_MIB=6144
VRAM_MIN_HEADROOM_MIB=100

log_gpu() {
  local label="$1"
  {
    echo "== $label $(date -Is) =="
    nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  } >> "$OUT/vram_guard.log"
}

start_guard() {
  local label="$1"
  (
    while true; do
      nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=',' read -r pid mem; do
        pid="$(echo "$pid" | tr -d ' ')"
        mem="$(echo "$mem" | tr -d ' MiB')"
        if [ -n "$mem" ] && [ "$mem" -ge "$VRAM_LIMIT_MIB" ] 2>/dev/null; then
          echo "ABORT: pid=$pid reached ${mem}MiB >= ${VRAM_LIMIT_MIB}MiB during $label at $(date -Is)" >> "$OUT/vram_guard.log"
          kill -TERM "$pid" 2>/dev/null || true
        fi
      done
      sleep 0.2
    done
  ) >/dev/null 2>&1 & echo $!
}

stop_guard() {
  kill "$1" 2>/dev/null || true
  wait "$1" 2>/dev/null || true
}

run_one() {
  local label="$1" model="$2"
  log_gpu "before-$label"
  local guard
  guard=$(start_guard "$label")
  set +e
  env LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 \
    taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
      --baseline-only \
      --model "$model" \
      --outdir "$OUT/$label" \
      --moe-cache-mib 4096 \
      --n-predict 48 --repeats 1 --cases math,code \
      --threads 2 --batch 2 --ubatch 2 \
      --stream-stats --extra-server-arg=--no-warmup \
      > "$OUT/$label.runner.log" 2>&1
  local rc=$?
  set -e
  stop_guard "$guard"
  log_gpu "after-$label"
  echo "$rc" > "$OUT/$label.exitcode"
  return "$rc"
}

python_gate() {
  local label="$1"
  python3 - "$OUT/$label/streaming_external_mtp_probe.json" "$VRAM_LIMIT_MIB" "$VRAM_MIN_HEADROOM_MIB" <<'PY'
import json,sys
p,limit,minhead=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
x=json.load(open(p)); arm=x['arms'][0]
mx=max((s.get('process_memory_mib') or 0 for s in arm.get('gpu_samples',[])), default=0)
print(f'{p}: max_process_gpu_mib={mx} headroom_mib={limit-mx}')
if mx >= limit:
    print('FAIL: process VRAM reached/exceeded 6GiB diagnostic cap')
    sys.exit(2)
if limit-mx < minhead:
    print('FAIL: process VRAM headroom below 100MiB')
    sys.exit(3)
PY
}

log_gpu "initial"
run_one ownerfallback_cache4096_parallel_t2b2ub2 "$FALLBACK"
python_gate ownerfallback_cache4096_parallel_t2b2ub2 | tee "$OUT/ownerfallback_cache4096_parallel_t2b2ub2.vram_gate.txt"
run_one densec_cache4096_parallel_t2b2ub2 "$JOINT"
python_gate densec_cache4096_parallel_t2b2ub2 | tee "$OUT/densec_cache4096_parallel_t2b2ub2.vram_gate.txt"
log_gpu "final"
