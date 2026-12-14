#!/bin/bash
set +e
EXE=/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server
MODEL=/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf
run(){ name=$1; shift; echo TEST:$name; timeout 30 env LLAMA_BOOM_SPEC_NGRAM_RS=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_BFLOAT16=1 GGML_VK_DISABLE_F16=1 "$EXE" -m "$MODEL" -c 512 --spec-type ngram-cache --host 127.0.0.1 --port 19990 -ngl all -t 2 --fit off --ctx-checkpoints 0 "$@" > /tmp/${name}.out 2>/tmp/${name}.err; echo rc=$?; grep -F 'LLAMA_BOOM_SPEC_NGRAM_RS requires' /tmp/${name}.out /tmp/${name}.err | head -4; }
run invalid_ub8 -b 16 -ub 8 --parallel 1
run invalid_batch16_parallel2 -b 16 -ub 16 --parallel 2
