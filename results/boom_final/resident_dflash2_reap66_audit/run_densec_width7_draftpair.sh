#!/usr/bin/env bash
set -u
H=/home/ubuntu/repos/qwen4-boom/results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py
S=/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server
M=/home/ubuntu/models/Qwen4-Boom-denseC-splithead-noNextn.gguf
run(){
  name=$1; draft=$2
  mkdir -p /home/ubuntu/sprint-speed-audit/resident-reap66/$name
  echo "=== $name $(date -Is)"
  LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 python3 "$H" --server "$S" --model "$M" --draft "$draft" --spec-type draft-dflash2 --widths 7 --outdir /home/ubuntu/sprint-speed-audit/resident-reap66/$name --n-predict 48 --repeats 2 --context 1024 --batch 16 --ubatch 16 --threads 2 --moe-cache-mib 3584 --cases ru,en --nmin 1 --seed 1000 --grouped-exact > /home/ubuntu/sprint-speed-audit/resident-reap66/$name/stdout.log 2>&1
  echo $? > /home/ubuntu/sprint-speed-audit/resident-reap66/$name/exit
}
run densec_width7_grouped_exact_oceanzbf16_ruen /home/ubuntu/sprint-speed-audit/oceanz-dflash2/OceanZ-Qwen4-35B-A3B-DFlash2-BF16-officialmeta.gguf
run densec_width7_grouped_exact_sagmxfp4_ruen /home/ubuntu/sprint-speed-audit/resident-reap66/Qwen4-35B-A3B-DFlash2-MXFP4.gguf
