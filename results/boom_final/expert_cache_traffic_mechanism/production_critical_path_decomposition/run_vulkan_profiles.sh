#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
OUT="results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/profiles"
mkdir -p "$OUT"
run_profile() {
  local label="$1" parallel="$2"
  local extra_env=()
  if [[ "$parallel" == "1" ]]; then
    extra_env+=(LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1)
  fi
  env LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000000 "${extra_env[@]}" \
    taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
      --baseline-only \
      --outdir "$OUT/$label" \
      --moe-cache-mib 1024 \
      --n-predict 32 --repeats 1 --cases math \
      --threads 2 --batch 2 --ubatch 2 \
      --stream-stats --extra-server-arg=--no-warmup \
      > "$OUT/$label.runner.log" 2>&1
}
run_profile cache1024_default_vkperf_t2b2ub2 0
run_profile cache1024_parallel_vkperf_t2b2ub2 1
