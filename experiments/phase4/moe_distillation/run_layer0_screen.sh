#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

python3 experiments/phase4/moe_distillation/run_layer0_distillation.py \
  --domains english,russian,polish,math,python,javascript,json_tool \
  --architectures e128_pr8,e160_pr8,perlayer_total5760_layer0,perlayer_total6080_layer0 \
  --modes router,output,combined \
  --expert-train-mode lora \
  --epochs 4 \
  --steps-per-epoch 4 \
  --tokens-per-domain 64 \
  --batch-tokens 224 \
  --lr 3e-4 \
  --cache-dir "$ROOT/data/hf_cache_phase4" \
  --out-dir "$ROOT/results/phase4/moe_distillation"
