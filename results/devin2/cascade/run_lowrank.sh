#!/bin/bash
set -e
M=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf)
cd /home/ubuntu/work/devin2/cascade
BIN=/home/ubuntu/repos/llama.cpp/build-cpu/bin/llama-perplexity
V=/home/ubuntu/work/devin2/val3.txt
D=/home/ubuntu/work/devin2
# fit injection vs compressed base + vs bf16 teacher
QWEN_WIDTH_K=0 QWEN_WIDTH_MODE=lowrank QWEN_WIDTH_LAYERS=10 QWEN_LRA=$D/l10_lrA.f32 QWEN_LRB=$D/l10_lrB.f32 QWEN_LRR=16 \
  $BIN -m $M -f $V -t 10 -ngl 0 --ctx-size 512 -b 512 --kl-divergence --kl-divergence-base q3xl_base_logits.bin > lrfit_vsbase.log 2>&1 &
QWEN_WIDTH_K=0 QWEN_WIDTH_MODE=lowrank QWEN_WIDTH_LAYERS=10 QWEN_LRA=$D/l10_lrA.f32 QWEN_LRB=$D/l10_lrB.f32 QWEN_LRR=16 \
  $BIN -m $M -f $V -t 10 -ngl 0 --ctx-size 512 -b 512 --kl-divergence --kl-divergence-base base_logits.bin > lrfit_vsbf16.log 2>&1 &
QWEN_WIDTH_K=0 QWEN_WIDTH_MODE=lowrank QWEN_WIDTH_LAYERS=10 QWEN_LRA=$D/l10_lrA_rand.f32 QWEN_LRB=$D/l10_lrB_rand.f32 QWEN_LRR=16 \
  $BIN -m $M -f $V -t 10 -ngl 0 --ctx-size 512 -b 512 --kl-divergence --kl-divergence-base base_logits.bin > lrrand_vsbf16.log 2>&1 &
wait
echo DONE-LOWRANK
