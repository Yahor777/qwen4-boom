#!/bin/bash
BIN=/home/ubuntu/repos/llama.cpp/build-cpu/bin/llama-perplexity
MOD=$(ls ~/.cache/huggingface/hub/models--KarLexAI--Qwen4-35B-A3B-GGUF/snapshots/*/Qwen4-35B-A3B-KLX-IQ1_S.gguf 2>/dev/null | head -1)
OUT=/home/ubuntu/work/devin2/tails
cd /home/ubuntu/work/devin2
for doc in doc001 doc007 doc011 doc017 doc023 doc029 doc002 doc018; do
  f=corpus/$doc.trunc.txt
  timeout 900 $BIN -m $MOD -f $f -t 8 -ngl 0 --ctx-size 256 -b 256 --kl-divergence --kl-divergence-base $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_iq1s_kld.log 2>&1
  echo "$doc rc=$? $(date +%H:%M:%S)"
done
echo IQ1S-EVAL-DONE
