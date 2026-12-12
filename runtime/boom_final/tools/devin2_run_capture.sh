#!/bin/bash
set -u
GGUF=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf)
BIN=/home/ubuntu/repos/llama.cpp/build-cpu/bin
CORP=/home/ubuntu/work/devin2/corpus
OUT=/home/ubuntu/work/devin2/capture
mkdir -p $OUT
for f in $CORP/doc*.trunc.txt; do
  doc=$(basename $f .trunc.txt)
  [ -f $OUT/$doc/done ] && continue
  mkdir -p $OUT/$doc
  rm -f $OUT/$doc/t_*.bin $OUT/$doc/x_*.bin
  QWEN_CAP_DIR=$OUT/$doc $BIN/llama-imatrix -m "$GGUF" -f "$f" -c 256 -ngl 0 -t 32 -o $OUT/$doc/imatrix.out > $OUT/$doc/run.log 2>&1
  echo $? > $OUT/$doc/rc
  touch $OUT/$doc/done
  echo "$doc done rc=$(cat $OUT/$doc/rc) $(date +%H:%M:%S)"
done
echo ALL-DONE
