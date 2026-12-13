#!/bin/bash
set -e
EXE=/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-completion
MODEL=/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf
rm -f /tmp/cache_simple_n128.mct /tmp/cache_trace_n128.stdout /tmp/cache_trace_n128.stderr
env LLAMA_BOOM_STREAM_EXPERTS=1 LLAMA_BOOM_IO_FAIL_CLOSED=1 LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1 LLAMA_MOE_CACHE_TRACE=/tmp/cache_simple_n128.mct GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_BFLOAT16=1 GGML_VK_DISABLE_F16=1 "$EXE" -m "$MODEL" -c 512 -b 8 -ub 8 -ngl all -t 4 --lazy-mode on --load-mode dio -cmoe --moe-cache-mib 2048 --moe-cache-cpu-share 0.0 --fit off -p '2+2=' -n 128 --temp 0 --seed 123 --no-warmup -no-cnv --simple-io > /tmp/cache_trace_n128.stdout 2> /tmp/cache_trace_n128.stderr
sha256sum /tmp/cache_simple_n128.mct /tmp/cache_trace_n128.stdout
