#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/repos/qwen4-boom
for f in data/phase2b/*_2048.txt; do
  name=$(basename "$f" _2048.txt)
  python3 experiments/phase2b_ple_mixed_eval.py \
    --two-bit-heads 0,1,2 \
    --text "$f" \
    --backup "/home/ubuntu/models/qwen4-ista/ngram_row_backup_domain_${name}_h012.npz" \
    --out "results/phase2b/domain_mixed_h012_${name}.json" \
    > "results/phase2b/domain_mixed_h012_${name}.log" 2>&1
  echo "done $name"
done
