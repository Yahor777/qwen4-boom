#!/usr/bin/env bash
set -euo pipefail

# Bounded Phase2D reproduction for the research VM layout.
# Prerequisite: llama.cpp CUDA build and the two local GGUF files used in this project.
REPO_ROOT="${REPO_ROOT:-/home/ubuntu/repos/qwen4-boom}"
LLAMA_ROOT="${LLAMA_ROOT:-/home/ubuntu/repos/llama.cpp}"
CORE_GGUF="${CORE_GGUF:-/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PLE_GGUF="${PLE_GGUF:-/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf}"
CORPUS="${CORPUS:-$REPO_ROOT/results/parallel/agent4/data/diverse_routing_corpus.txt}"
DUMP_DIR="${DUMP_DIR:-/home/ubuntu/data/phase2d_activation_dump}"

# The local research hook is intentionally not upstream llama.cpp code.
if ! grep -q QWEN_ACT_NAME_FILTER "$LLAMA_ROOT/tools/imatrix/imatrix.cpp"; then
  (cd "$LLAMA_ROOT" && git apply "$REPO_ROOT/results/parallel/phase2d/imatrix_activation_dump.patch")
fi
cmake --build "$LLAMA_ROOT/build-cuda" --target llama-imatrix -j4
rm -rf "$DUMP_DIR"
mkdir -p "$DUMP_DIR" "$REPO_ROOT/results/parallel/phase2d"

cd "$LLAMA_ROOT"
QWEN_ACT_DUMP_DIR="$DUMP_DIR" \
QWEN_ACT_MAX_PER_TENSOR=8192 \
QWEN_ACT_NAME_FILTER=ffn_gate_exps \
PYTHONPATH="$REPO_ROOT/src" \
python3 "$REPO_ROOT/experiments/run_monitored.py" \
  --out "$REPO_ROOT/results/parallel/phase2d/capture_monitor.json" \
  --cwd "$LLAMA_ROOT" -- \
  ./build-cuda/bin/llama-imatrix \
  -m "$CORE_GGUF" --ple "$PLE_GGUF" \
  -ngl 99 -cmoe -c 512 -t 4 -tb 4 --seed 20261208 \
  -f "$CORPUS" --chunks 16 \
  -o /tmp/phase2d_imatrix.gguf --output-frequency 1000

cd "$REPO_ROOT"
for gs in 128 64; do
  QWEN_PHASE2D_GROUP_SIZE="$gs" PYTHONPATH=src \
  python3 experiments/run_monitored.py \
    --out "results/parallel/phase2d/routed_gptq_monitor_g${gs}.json" \
    --cwd "$REPO_ROOT" -- \
    python3 experiments/parallel/agent4_route_conditioned_gptq.py
done
