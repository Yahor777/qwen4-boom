#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="results/boom_final/densec_ownerfallback_cache3072_critical_path/raw"
mkdir -p "$OUT"
FALLBACK="/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf"
JOINT="/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf"
run_one() {
  local label="$1" model="$2"
  env LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 \
    taskset -c 0,1 python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py \
      --baseline-only \
      --model "$model" \
      --outdir "$OUT/$label" \
      --moe-cache-mib 3072 \
      --n-predict 48 --repeats 1 --cases math,code \
      --threads 2 --batch 2 --ubatch 2 \
      --stream-stats --extra-server-arg=--no-warmup \
      > "$OUT/$label.runner.log" 2>&1
}
run_one ownerfallback_cache3072_parallel_t2b2ub2 "$FALLBACK"
run_one densec_cache3072_parallel_t2b2ub2 "$JOINT"
