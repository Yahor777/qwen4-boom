set -u
E=/home/ubuntu/repos/qwen4-boom/results/boom_final/cold_pager_payload_crosscheck/payload_pager_crosscheck
T=/tmp/pool_access_trace_real_indexer.bin
F=/tmp/payloadpager/pools_packed.bin
O=/tmp/payloadpager/results_final.jsonl
: > $O
$E run $T $F slice 64 /tmp/payloadpager >> $O 2>>/tmp/payloadpager/run_final.err & pid=$!
python3 /tmp/payloadpager/monitor_pid.py $pid /tmp/payloadpager/slice64_utilization_final.jsonl & mon=$!
wait $pid; echo $? > /tmp/payloadpager/slice64.rc; wait $mon 2>/dev/null || true
for spec in 'slice 256' 'whole 64' 'whole 256'; do
  set -- $spec
  $E run $T $F $1 $2 /tmp/payloadpager >> $O 2>>/tmp/payloadpager/run_final.err
  echo $? > /tmp/payloadpager/$1$2.rc
done
$E negative $T $F slice 64 /tmp/payloadpager >> $O 2>>/tmp/payloadpager/run_final.err
echo $? > /tmp/payloadpager/negative.rc
