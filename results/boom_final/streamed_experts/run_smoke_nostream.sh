#!/usr/bin/env bash
set -u
BIN=$1
MODEL=$2
TAG=$3
shift 3
OUTDIR=/home/ubuntu/boom-speed-artifacts/streamed
LOG=$OUTDIR/${TAG}.log
TIME=$OUTDIR/${TAG}.time
GPUPEAK=$OUTDIR/${TAG}.gpupeak
rm -f "$LOG" "$TIME" "$GPUPEAK"
/usr/bin/time -v -o "$TIME" env -u LLAMA_BOOM_STREAM_EXPERTS LLAMA_BOOM_IO_FAIL_CLOSED=1 LD_LIBRARY_PATH=/home/ubuntu/cuda-toolchain/lib/python3.10/site-packages/nvidia/cu13/lib "$BIN" -m "$MODEL" "$@" >"$LOG" 2>&1 &
pid=$!
peak=0
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
io_last="0 0 0 0"
while kill -0 "$pid" 2>/dev/null; do
  cur=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
  case "$cur" in ''|*[!0-9]*) cur=0;; esac
  if [ "$cur" -gt "$peak" ]; then peak=$cur; fi
  if [ -r "/proc/$pid/io" ]; then
    io_last=$(awk '/^rchar:/{r=$2}/^wchar:/{w=$2}/^read_bytes:/{rb=$2}/^write_bytes:/{wb=$2} END{print r,w,rb,wb}' "/proc/$pid/io" 2>/dev/null || echo "$io_last")
  fi
  sleep 0.1
done
echo "$io_last" > "$OUTDIR/${TAG}.io"
wait "$pid"
rc=$?
echo "${peak} ${base}" > "$GPUPEAK"
echo "$rc" > "$OUTDIR/${TAG}.rc"
exit "$rc"
