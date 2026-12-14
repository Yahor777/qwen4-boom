#!/usr/bin/env bash
set -u
H=/home/ubuntu/repos/qwen4-boom/results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py
S=/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server
M=/home/ubuntu/sprint-speed-audit/resident-reap66/TableFree-REAP66-noNextn.gguf
D=/home/ubuntu/sprint-speed-audit/resident-reap66/Qwen4-35B-A3B-DFlash2-MXFP4.gguf
run(){
  name=$1; shift
  mkdir -p /home/ubuntu/sprint-speed-audit/resident-reap66/$name
  echo "=== $name $(date -Is)"
  LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 python3 "$H" --server "$S" --model "$M" --draft "$D" --spec-type draft-dflash2 --widths 4 --outdir /home/ubuntu/sprint-speed-audit/resident-reap66/$name --threads 2 --moe-cache-mib 3328 --nmin 1 --grouped-exact "$@" > /home/ubuntu/sprint-speed-audit/resident-reap66/$name/stdout.log 2>&1
  echo $? > /home/ubuntu/sprint-speed-audit/resident-reap66/$name/exit
}
run reap66_grouped_exact_adaptive_core96 --n-predict 96 --repeats 2 --context 1024 --batch 16 --ubatch 16 --cases math,code,ru,en --seed 1000 --spec-adaptive 1
run reap66_grouped_exact_sampling_smoke --n-predict 16 --repeats 4 --context 1024 --batch 16 --ubatch 16 --cases math,code --seed 1000 --temperature 1.0 --top-k 40 --top-p 0.95 --spec-draft-sampling probabilistic
