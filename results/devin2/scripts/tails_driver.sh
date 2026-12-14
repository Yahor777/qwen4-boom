#!/bin/bash
# per-domain downstream KLD tails: UD-Q3_K_XL vs BF16 paired per val doc
BIN=/home/ubuntu/repos/llama.cpp/build-cpu/bin/llama-perplexity
BF16=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf)
UDQ3=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf)
CORP=/home/ubuntu/work/devin2/corpus
OUT=/home/ubuntu/work/devin2/tails
mkdir -p $OUT
runone() {
  doc=$1
  f=$CORP/$doc.trunc.txt
  # bf16 base logits per doc
  if [ ! -f $OUT/${doc}_bf16_logits.bin ]; then
    $BIN -m $BF16 -f $f -t 10 -ngl 0 --ctx-size 256 -b 256 --save-all-logits $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_bf16.log 2>&1
  fi
  # udq3 kld vs bf16 base
  $BIN -m $UDQ3 -f $f -t 10 -ngl 0 --ctx-size 256 -b 256 --kl-divergence --kl-divergence-base $OUT/${doc}_bf16_logits.bin > $OUT/${doc}_udq3_kld.log 2>&1
  echo "$doc done $(date +%H:%M:%S)"
}
# two parallel lanes to bound memory (~110GB bf16 model each is big! check RAM: bf16 mmap shared read-only — file-backed, low attributable)
for doc in doc001 doc011 doc029; do runone $doc & done
wait
for doc in doc007 doc017 doc023; do runone $doc & done
wait
echo ALL-TAILS-DONE
