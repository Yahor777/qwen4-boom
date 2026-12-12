#!/bin/bash
# replication with patched integration runtime: bf16 teacher logits fresh + hybrid student paired
BIN=/home/ubuntu/repos/llama-integration/build-rt/bin/llama-perplexity
BF16=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf)
HYB=/home/ubuntu/work/devin2/active_candidate/hybrid_joined.gguf
OUT=/home/ubuntu/work/devin2/tails_rt
mkdir -p $OUT
cd /home/ubuntu/work/devin2
# phase1: bf16 teacher logits on patched runtime, 4 val docs parallel pairs
for doc in doc001 doc007 doc017 doc029; do
  timeout 2400 $BIN -m $BF16 -f corpus/$doc.trunc.txt -t 8 -ngl 0 --ctx-size 256 -b 256 --save-all-logits $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_bf16.log 2>&1 &
done
wait
echo TEACHER-DONE $(date +%H:%M:%S)
# phase2: hybrid student paired KLD
for doc in doc001 doc007 doc017 doc029; do
  timeout 2400 $BIN -m $HYB -f corpus/$doc.trunc.txt -t 8 -ngl 0 --ctx-size 256 -b 256 --kl-divergence --kl-divergence-base $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_hybrid_kld.log 2>&1 &
done
wait
echo STUDENT-DONE $(date +%H:%M:%S)
