#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="$ROOT/results/boom_final/v14_exact_fusion_integration/raw"
MODEL="${MODEL:-/home/ubuntu/models/Qwen4-Boom-denseC-splithead-noNextn.gguf}"
V13="${V13:-/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server}"
V14="${V14:-/home/ubuntu/llama-v14-fusion/build-vulkan/bin/llama-server}"
mkdir -p "$OUT"
run_one() {
  local cache="$1" label="$2" server="$3" split_env="$4"
  env LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 \
      GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1000000 \
      LLAMA_Q4EXP_SPLIT_HC_SCALE="$split_env" \
      taskset -c 0,1 python3 "$ROOT/results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py" \
        --baseline-only --server "$server" --model "$MODEL" \
        --outdir "$OUT/cache${cache}_${label}" \
        --moe-cache-mib "$cache" --moe-cache-cpu-share 0.0 \
        --n-predict 48 --repeats 3 --cases math,code \
        --threads 2 --batch 2 --ubatch 2 \
        --extra-server-arg=--no-warmup \
        > "$OUT/cache${cache}_${label}.runner.log" 2>&1
}
# Empty split_env is intentional for v13: the variable is unknown there and ignored.
# v14 uses the opt-in split HC graph shape, while GDN q/k fusion is the validated default-on patch behavior.
for cache in 3072 4096; do
  run_one "$cache" v13 "$V13" ""
  run_one "$cache" v14 "$V14" "1"
done
python3 "$ROOT/results/boom_final/v14_exact_fusion_integration/summarize_v14_fusion_ab.py"
