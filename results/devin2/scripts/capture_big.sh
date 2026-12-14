#!/bin/bash
set -u
GGUF=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf)
BIN=/home/ubuntu/repos/llama.cpp/build-cpu/bin
CORP=/home/ubuntu/work/devin2/corpus
OUT=/home/ubuntu/work/devin2/capture_big
mkdir -p $OUT
for doc in doc021 doc003 doc033 doc032 doc030 doc002; do
  [ -f $OUT/$doc/done ] && continue
  mkdir -p $OUT/$doc
  QWEN_CAP_DIR=$OUT/$doc $BIN/llama-imatrix -m "$GGUF" -f "$CORP/$doc.txt" -c 256 -ngl 0 -t 28 -o $OUT/$doc/imatrix.out > $OUT/$doc/run.log 2>&1
  echo $? > $OUT/$doc/rc
  touch $OUT/$doc/done
  echo "$doc done $(date +%H:%M:%S)"
done
echo BIGCAP-ALL-DONE
