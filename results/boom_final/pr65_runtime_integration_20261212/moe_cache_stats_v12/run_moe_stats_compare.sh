set -u
M=/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf
S=/tmp/pr67-vulkan-build/bin/llama-server
baseenv="LLAMA_BOOM_STREAM_EXPERTS=1 LLAMA_BOOM_IO_FAIL_CLOSED=1 GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_BFLOAT16=1 GGML_VK_DISABLE_F16=1"
runone() {
 name=$1; fixed=$2
 rm -f /tmp/moestatcmp_${name}.json /tmp/moestatcmp_${name}.ledger.json /tmp/moestatcmp_${name}.out /tmp/moestatcmp_${name}.err /tmp/moestatcmp_${name}.moe-stats.json
 if [ "$fixed" = 1 ]; then extra='GGML_VK_BATCH_INVARIANT_MM=1 GGML_VK_FORCE_MUL_MAT_VEC_ID=1 GGML_VK_FA_FIXED_SPLIT_K=4'; else extra=''; fi
 env $baseenv $extra LLAMA_MOE_CACHE_STATS_JSON=/tmp/moestatcmp_${name}.moe-stats.json LLAMA_BOOM_IO_LEDGER=/tmp/moestatcmp_${name}.ledger.json python3 /home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools/linux_execution_cost_probe.py --server-exe $S --model $M --output /tmp/moestatcmp_${name}.json --port 9984 --threads 4 --context 2048 --batch 8 --ubatch 8 --gpu-layers all --moe-cache-mib 1024 --max-tokens 16 --extra-server-arg=--fit --extra-server-arg=off > /tmp/moestatcmp_${name}.out 2>/tmp/moestatcmp_${name}.err
 echo $? > /tmp/moestatcmp_${name}.rc
}
runone control 0
runone fixed 1
