#!/bin/bash
# usage: arm_runner.sh TAG TARGET_TYPE — expects groupsense/TAG_meta.json extracted fp32 files present
set -e
cd /home/ubuntu/work/devin2
TAG=$1; TYPE=$2
python3 - "$TAG" "$TYPE" << 'PYEOF'
import json, subprocess, numpy as np, sys, os
tag, qtype = sys.argv[1], sys.argv[2]
meta = json.load(open(f'groupsense/{tag}_meta.json'))
spec = {}
for m in meta:
    fp = m['file']
    base = fp[:-4]
    packed = base + '.packed'
    deq = base + '.rt.f32'
    nrows = 1
    for d in m['shape'][1:]: nrows *= d
    ncols = m['shape'][0]
    if not os.path.exists(deq):
        subprocess.run(['./quant_roundtrip_tool', qtype, str(nrows), str(ncols), fp, packed, deq], check=True, capture_output=True)
    # convert to f16
    f16p = base + '.rt.f16'
    if not os.path.exists(f16p):
        arr = np.memmap(deq, dtype=np.float32, mode='r')
        out = np.memmap(f16p, dtype=np.float16, mode='w+', shape=arr.shape)
        step = 32*2**20
        for s in range(0, arr.size, step):
            out[s:s+step] = arr[s:s+step].astype(np.float16)
        out.flush(); del out
    spec[m['name']] = f16p
json.dump(spec, open(f'groupsense/{tag}_spec.json','w'))
print('spec ready', len(spec))
PYEOF
python3 rewrite_multi.py groupsense/cand_${TAG}.gguf groupsense/${TAG}_spec.json
OUT=groupsense/eval_${TAG}; mkdir -p $OUT
BIN=/home/ubuntu/repos/llama-integration/build-rt/bin/llama-perplexity
for doc in doc001 doc007 doc011 doc017 doc023 doc029; do
  timeout 2400 $BIN -m groupsense/cand_${TAG}.gguf -f corpus/$doc.trunc.txt -t 8 -ngl 0 --ctx-size 256 -b 256 --kl-divergence --kl-divergence-base tails_rt/${doc}_bf16_logits.bin > $OUT/${doc}_kld.log 2>&1 &
done
wait
echo ARM-${TAG}-EVAL-DONE
