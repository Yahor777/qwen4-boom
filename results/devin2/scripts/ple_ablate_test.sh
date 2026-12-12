#!/bin/bash
BIN=/home/ubuntu/repos/llama.cpp/build-cpu/bin/llama-perplexity
MOD=/home/ubuntu/work/devin2/ple_ablate/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
OUT=/home/ubuntu/work/devin2/tails
for doc in doc001 doc007 doc017; do
  f=corpus/$doc.trunc.txt
  timeout 900 $BIN -m $MOD -f $f -t 8 -ngl 0 --ctx-size 256 -b 256 --kl-divergence --kl-divergence-base $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_plezero_kld.log 2>&1
  echo "$doc rc=$? done"
done
echo PLEZERO-DONE
