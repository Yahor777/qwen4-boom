#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="results/boom_final/densec_ownerfallback_cache4096_critical_path/raw"
mkdir -p "$OUT"
FALLBACK="/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf"
JOINT="/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf"
run_one() {
  local label="$1" model="$2" stats_mode="$3"
  local extra=()
  local envs=(LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1)
  if [ "$stats_mode" = "stats_nohash" ]; then
    extra+=(--stream-stats)
    envs+=(LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1)
  fi
  env "${envs[@]}" \
    taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
      --baseline-only \
      --model "$model" \
      --outdir "$OUT/$label" \
      --moe-cache-mib 4096 \
      --n-predict 48 --repeats 1 --cases math,code \
      --threads 2 --batch 2 --ubatch 2 \
      "${extra[@]}" --extra-server-arg=--no-warmup \
      > "$OUT/$label.runner.log" 2>&1
}
# Cheap absolute production-shaped references without stats instrumentation.
run_one ownerfallback_cache4096_parallel_t2b2ub2_nostats "$FALLBACK" nostats
run_one densec_cache4096_parallel_t2b2ub2_nostats "$JOINT" nostats
# Corrected same-instrumentation primary comparison.
run_one ownerfallback_cache4096_parallel_t2b2ub2_corrected "$FALLBACK" stats_nohash
run_one densec_cache4096_parallel_t2b2ub2_corrected "$JOINT" stats_nohash
