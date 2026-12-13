#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="results/boom_final/hosttier_async_cache3584_integrated_mtp/raw"
mkdir -p "$OUT"
MODEL="/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf"
run_one() {
  local label="$1" hosttier_mib="$2"
  local hostenv=()
  if [ "$hosttier_mib" != "0" ]; then
    hostenv+=(LLAMA_BOOM_MOE_HOST_TIER_MIB="$hosttier_mib")
  fi
  env LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1 \
    LLAMA_BOOM_IO_MAX_BPS=1400000000 "${hostenv[@]}" \
    LLAMA_BOOM_IO_RATE_LEDGER="$PWD/$OUT/$label.rateledger.json" \
    taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
      --integrated-mtp --arm-mode nmax1-only --pmin 0.5 \
      --model "$MODEL" \
      --outdir "$OUT/$label" \
      --moe-cache-mib 3584 \
      --n-predict 48 --repeats 1 --cases math,code \
      --threads 2 --batch 2 --ubatch 2 \
      --stream-stats --extra-server-arg=--no-warmup \
      > "$OUT/$label.runner.log" 2>&1
}
run_one baseline_cache3584_integrated_mtp_pmin05_parallel_paced1400m 0
run_one hosttier384_cache3584_integrated_mtp_pmin05_parallel_paced1400m 384
