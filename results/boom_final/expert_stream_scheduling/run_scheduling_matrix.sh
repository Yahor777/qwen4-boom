#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="results/boom_final/expert_stream_scheduling/raw"
mkdir -p "$OUT"
MODEL="/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf"
run_one() {
  local label="$1" cache="$2" parallel="$3" rate="$4" stage="$5"
  local rate_env=()
  if [[ "$rate" != unpaced ]]; then
    rate_env=(LLAMA_BOOM_IO_MAX_BPS="$rate")
  fi
  env -u LLAMA_BOOM_IO_MAX_BPS "${rate_env[@]}" \
    LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1 \
    LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ="$parallel" LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1 \
    LLAMA_BOOM_EXPERT_STREAM_STAGE_BYTES="$stage" \
    LLAMA_BOOM_IO_RATE_LEDGER="$PWD/$OUT/$label.rateledger.json" \
    taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
      --integrated-mtp --arm-mode nmax1-only \
      --model "$MODEL" \
      --outdir "$OUT/$label" \
      --moe-cache-mib "$cache" \
      --n-predict 48 --repeats 1 --cases math,code \
      --threads 2 --batch 2 --ubatch 2 \
      --stream-stats --extra-server-arg=--no-warmup \
      > "$OUT/$label.runner.log" 2>&1
}
mode="${1:-all}"
if [[ "$mode" == all || "$mode" == parallel ]]; then
  run_one cache1024_unpaced_parallelon 1024 1 unpaced 1048576
  run_one cache1024_unpaced_paralleloff 1024 0 unpaced 1048576
  run_one cache3584_unpaced_parallelon 3584 1 unpaced 1048576
  run_one cache3584_unpaced_paralleloff 3584 0 unpaced 1048576
fi
