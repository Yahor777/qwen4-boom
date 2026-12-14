#!/usr/bin/env bash
set -u
H=/home/ubuntu/repos/qwen4-boom/results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py
S=/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server
M=/home/ubuntu/sprint-speed-audit/resident-reap128/TableFree-REAP128-noNextn.gguf
D=/home/ubuntu/models/qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf
name=reap128_mtp_rv_width2_core96
mkdir -p /home/ubuntu/sprint-speed-audit/resident-reap128/$name
LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1 python3 "$H" --server "$S" --model "$M" --draft "$D" --spec-type draft-mtp --widths 2 --outdir /home/ubuntu/sprint-speed-audit/resident-reap128/$name --threads 2 --moe-cache-mib 3328 --nmin 1 --grouped-exact --n-predict 96 --repeats 2 --context 1024 --batch 16 --ubatch 16 --cases math,code,ru,en --seed 1000 > /home/ubuntu/sprint-speed-audit/resident-reap128/$name/stdout.log 2>&1
echo $? > /home/ubuntu/sprint-speed-audit/resident-reap128/$name/exit
