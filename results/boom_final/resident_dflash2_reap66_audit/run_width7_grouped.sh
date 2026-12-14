#!/usr/bin/env bash
set -u
H=/home/ubuntu/repos/qwen4-boom/results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py
S=/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server
M=/home/ubuntu/sprint-speed-audit/resident-reap66/TableFree-REAP66-noNextn.gguf
D=/home/ubuntu/sprint-speed-audit/resident-reap66/Qwen4-35B-A3B-DFlash2-MXFP4.gguf
name=reap66_grouped_exact_width7_core96
mkdir -p /home/ubuntu/sprint-speed-audit/resident-reap66/$name
LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 python3 "$H" --server "$S" --model "$M" --draft "$D" --spec-type draft-dflash2 --widths 7 --outdir /home/ubuntu/sprint-speed-audit/resident-reap66/$name --n-predict 96 --repeats 2 --context 1024 --batch 16 --ubatch 16 --threads 2 --moe-cache-mib 3328 --cases math,code,ru,en --nmin 1 --seed 1000 --grouped-exact > /home/ubuntu/sprint-speed-audit/resident-reap66/$name/stdout.log 2>&1
echo $? > /home/ubuntu/sprint-speed-audit/resident-reap66/$name/exit
