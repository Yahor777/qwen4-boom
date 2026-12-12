#!/bin/bash
BIN=/home/ubuntu/repos/llama.cpp/build-cpu/bin/llama-perplexity
BF16=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf)
UDQ3=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf)
CORP=/home/ubuntu/work/devin2/corpus
OUT=/home/ubuntu/work/devin2/tails
mkdir -p $OUT
runone() {
  doc=$1
  f=$CORP/$doc.trunc.txt
  if [ ! -f $OUT/${doc}_bf16_logits.bin ] || [ $(stat -c%s $OUT/${doc}_bf16_logits.bin 2>/dev/null || echo 0) -lt 1000000 ]; then
    $BIN -m $BF16 -f $f -t 8 -ngl 0 --ctx-size 256 -b 256 --save-all-logits $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_bf16.log 2>&1
  fi
  $BIN -m $UDQ3 -f $f -t 8 -ngl 0 --ctx-size 256 -b 256 --kl-divergence --kl-divergence-base $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_udq3_kld.log 2>&1
  echo "$doc done $(date +%H:%M:%S)"
}
for doc in doc002 doc018 doc030; do runone $doc & done
wait
for doc in doc008 doc012 doc024; do runone $doc & done
wait
echo REPLICATION-DONE
