set -u
M=/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf
S=/tmp/pr67-vulkan-build/bin/llama-server
baseenv="LLAMA_BOOM_STREAM_EXPERTS=1 LLAMA_BOOM_IO_FAIL_CLOSED=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_BFLOAT16=1 GGML_VK_DISABLE_F16=1 GGML_CPU_DISABLE_REPACK=1 GGML_CPU_DISABLE_TILED_MMID=1 GGML_CPU_DISABLE_TILED_MM=1 GGML_CPU_DISABLE_LLAMAFILE=1 GGML_CPU_DISABLE_TILED_FA=1"
runone() {
 name=$1; fixed=$2; port=$3
 rm -f /tmp/v11trace_${name}.json /tmp/v11trace_${name}.ledger.json /tmp/v11trace_${name}.out /tmp/v11trace_${name}.err /tmp/v11trace_${name}.mctrace.bin
 if [ "$fixed" = 1 ]; then extra='GGML_VK_BATCH_INVARIANT_MM=1 GGML_VK_FORCE_MUL_MAT_VEC_ID=1 GGML_VK_FA_FIXED_SPLIT_K=4'; else extra=''; fi
 env $baseenv $extra LLAMA_MOE_CACHE_TRACE=/tmp/v11trace_${name}.mctrace.bin LLAMA_BOOM_IO_LEDGER=/tmp/v11trace_${name}.ledger.json python3 /home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools/linux_execution_cost_probe.py --server-exe $S --model $M --output /tmp/v11trace_${name}.json --port $port --threads 4 --context 2048 --batch 8 --ubatch 8 --gpu-layers all --moe-cache-mib 1024 --max-tokens 16 --extra-server-arg=--fit --extra-server-arg=off > /tmp/v11trace_${name}.out 2>/tmp/v11trace_${name}.err
 echo $? > /tmp/v11trace_${name}.rc
}
runone control 0 9984
runone fixed 1 9984
