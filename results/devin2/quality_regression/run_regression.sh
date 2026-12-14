#!/bin/bash
# Quality regression harness for qwen4-boom compressed candidates.
# Usage: run_regression.sh MODEL.gguf OUTDIR [BINARY]
# Compares candidate vs pinned BF16 teacher logits with matched tokens/positions, greedy-equivalent teacher-forced scoring.
# Domains: english, json_tool, math, polish, python_code, russian (val split, independent of all training).
set -e
MOD=$1; OUT=$2; BIN=${3:-/home/ubuntu/repos/llama-integration/build-rt/bin/llama-perplexity}
WORK=/home/ubuntu/work/devin2
mkdir -p "$OUT"
for doc in doc001 doc007 doc011 doc017 doc023 doc029; do
  timeout 2400 "$BIN" -m "$MOD" -f "$WORK/corpus/$doc.trunc.txt" -t 8 -ngl 0 --ctx-size 256 -b 256 \
    --kl-divergence --kl-divergence-base "$WORK/tails_rt/${doc}_bf16_logits.bin" \
    > "$OUT/${doc}_kld.log" 2>&1 &
done
wait
python3 "$(dirname "$0")/parse_regression.py" "$OUT"
echo REGRESSION-DONE
