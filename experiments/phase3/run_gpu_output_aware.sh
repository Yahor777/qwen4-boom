#!/usr/bin/env bash
set -euo pipefail

# Bounded reproduction for the Phase3 output-aware GPU pilot on the research VM layout.
REPO_ROOT="${REPO_ROOT:-/home/ubuntu/repos/qwen4-boom}"
LLAMA_ROOT="${LLAMA_ROOT:-/home/ubuntu/repos/llama.cpp}"
CORE_GGUF="${CORE_GGUF:-/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PLE_GGUF="${PLE_GGUF:-/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf}"
CORPUS="${CORPUS:-$REPO_ROOT/results/parallel/agent4/data/diverse_routing_corpus.txt}"
DUMP_DIR="${DUMP_DIR:-/home/ubuntu/data/phase3_activation_dump}"

if ! grep -q QWEN_ACT_NAME_FILTER "$LLAMA_ROOT/tools/imatrix/imatrix.cpp"; then
  (cd "$LLAMA_ROOT" && git apply "$REPO_ROOT/results/parallel/phase2d/imatrix_activation_dump.patch")
fi
cmake --build "$LLAMA_ROOT/build-cuda" --target llama-imatrix -j4
rm -rf "$DUMP_DIR"
mkdir -p "$DUMP_DIR" "$REPO_ROOT/results/phase3/gpu"

cd "$LLAMA_ROOT"
QWEN_ACT_DUMP_DIR="$DUMP_DIR" \
QWEN_ACT_MAX_PER_TENSOR=8192 \
QWEN_ACT_NAME_FILTER=ffn_gate_exps \
PYTHONPATH="$REPO_ROOT/src" \
python3 "$REPO_ROOT/experiments/run_monitored.py" \
  --out "$REPO_ROOT/results/phase3/gpu/capture_monitor.json" \
  --cwd "$LLAMA_ROOT" -- \
  ./build-cuda/bin/llama-imatrix \
  -m "$CORE_GGUF" --ple "$PLE_GGUF" \
  -ngl 99 -cmoe -c 512 -t 4 -tb 4 --seed 20261208 \
  -f "$CORPUS" --chunks 16 \
  -o /tmp/phase3_imatrix.gguf --output-frequency 1000

cd "$REPO_ROOT"
PYTHONPATH=src python3 experiments/run_monitored.py \
  --out results/phase3/gpu/full_monitor.json \
  --cwd "$REPO_ROOT" -- \
  python3 experiments/phase3/gpu_output_aware.py
PYTHONPATH=src python3 experiments/run_monitored.py \
  --out results/phase3/gpu/damping_monitor.json \
  --cwd "$REPO_ROOT" -- \
  python3 experiments/phase3/damping_sensitivity.py
