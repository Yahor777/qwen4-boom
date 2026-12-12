#!/bin/bash
BIN=/home/ubuntu/repos/llama-integration/build-rt/bin/llama-perplexity
MOD=/home/ubuntu/work/devin2/ple_prune/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
OUT=/home/ubuntu/work/devin2/tails_rt
cd /home/ubuntu/work/devin2
for doc in doc001 doc007 doc017 doc029; do
  timeout 1800 $BIN -m $MOD -f corpus/$doc.trunc.txt -t 8 -ngl 0 --ctx-size 256 -b 256 --kl-divergence --kl-divergence-base $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_pleprune_kld.log 2>&1 &
done
wait
echo PRUNE-TEST-DONE
