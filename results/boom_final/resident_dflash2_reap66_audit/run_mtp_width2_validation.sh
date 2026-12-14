#!/usr/bin/env bash
set -u
H=/home/ubuntu/repos/qwen4-boom/results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py
S=/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server
M=/home/ubuntu/sprint-speed-audit/resident-reap66/TableFree-REAP66-noNextn.gguf
D=/home/ubuntu/models/qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf
run(){
  name=$1; shift
  mkdir -p /home/ubuntu/sprint-speed-audit/resident-reap66/$name
  echo "=== $name $(date -Is)"
  LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 python3 "$H" --server "$S" --model "$M" --draft "$D" --spec-type draft-mtp --widths 2 --outdir /home/ubuntu/sprint-speed-audit/resident-reap66/$name --threads 2 --moe-cache-mib 3328 --nmin 1 --grouped-exact "$@" > /home/ubuntu/sprint-speed-audit/resident-reap66/$name/stdout.log 2>&1
  echo $? > /home/ubuntu/sprint-speed-audit/resident-reap66/$name/exit
}
run reap66_mtp_rv_width2_b8 --n-predict 48 --repeats 1 --context 1024 --batch 8 --ubatch 8 --cases math,code --seed 1000
run reap66_mtp_rv_width2_b32 --n-predict 48 --repeats 1 --context 1024 --batch 32 --ubatch 32 --cases math,code --seed 1000
run reap66_mtp_rv_width2_promptlong4096 --n-predict 48 --repeats 1 --context 4096 --batch 16 --ubatch 16 --cases math,code --seed 1000 --prompt-repeat 96
run reap66_mtp_rv_width2_seed2000 --n-predict 48 --repeats 1 --context 1024 --batch 16 --ubatch 16 --cases math,code,ru,en --seed 2000
run reap66_mtp_rv_width2_ctx128k_smoke --n-predict 8 --repeats 1 --context 131072 --batch 16 --ubatch 16 --cases math --seed 1000
