#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
OUT="results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/math48_controls"
mkdir -p "$OUT"
run_one() {
  local label="$1" cache="$2" parallel="$3"
  local extra_env=()
  if [[ "$parallel" == "1" ]]; then
    extra_env+=(LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1)
  fi
  env LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 "${extra_env[@]}" \
    taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
      --baseline-only \
      --outdir "$OUT/$label" \
      --moe-cache-mib "$cache" \
      --n-predict 48 --repeats 1 --cases math \
      --threads 2 --batch 2 --ubatch 2 \
      --stream-stats --extra-server-arg=--no-warmup \
      > "$OUT/$label.runner.log" 2>&1
}
run_one cache1024_default_math48_t2b2ub2 1024 0
run_one cache1024_parallel_math48_t2b2ub2 1024 1
run_one cache3072_default_math48_t2b2ub2 3072 0
run_one cache3072_parallel_math48_t2b2ub2 3072 1
