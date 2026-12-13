#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="results/boom_final/densec_integrated_mtp_parallel_control_cache3584/raw"
mkdir -p "$OUT"
MODEL="/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf"
run_one() {
  local label="$1" parallel="$2"
  env LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1 \
    LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ="$parallel" LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH=1 \
    LLAMA_BOOM_IO_MAX_BPS=1400000000 \
    LLAMA_BOOM_IO_RATE_LEDGER="$PWD/$OUT/$label.rateledger.json" \
    taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
      --integrated-mtp --arm-mode nmax1-only \
      --model "$MODEL" \
      --outdir "$OUT/$label" \
      --moe-cache-mib 3584 \
      --n-predict 48 --repeats 1 --cases math,code \
      --threads 2 --batch 2 --ubatch 2 \
      --stream-stats --extra-server-arg=--no-warmup \
      > "$OUT/$label.runner.log" 2>&1
}
# ON first: any residual metadata warmth would favor the later OFF control, making the comparison conservative.
run_one densec_integrated_mtp_nmax1_cache3584_pipeline_parallelon 1
run_one densec_integrated_mtp_nmax1_cache3584_pipeline_paralleloff 0
