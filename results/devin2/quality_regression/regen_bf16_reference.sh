#!/bin/bash
# Regenerate pinned BF16 teacher logits. Requires BF16 teacher GGUF (Qwen3-Next/Qwen4 hybrid bf16, ~66GB).
# Run once per corpus revision; outputs are the *_bf16_logits.bin files consumed by run_regression.sh.
# Original generation used llama-perplexity patched runtime with --logits-file flag on the bf16 teacher model;
# verify model sha256 against MASTER manifest before trusting comparisons.
echo "Reference generation requires the BF16 teacher artifact; see manifest for sha256."
echo "Command shape: llama-perplexity -m BF16_TEACHER.gguf -f corpus/docNNN.trunc.txt -t 8 -ngl 0 --ctx-size 256 -b 256 --logits-file tails_rt/docNNN_bf16_logits.bin"
