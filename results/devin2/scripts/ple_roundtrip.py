# PLE quant error screening: sample rows from bf16 PLE memmap, ggml roundtrip at iq4_nl (production) vs q2_K (package lever)
import numpy as np, subprocess, json, time
import gguf
base = '/home/ubuntu/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/'
r3 = gguf.GGUFReader(base + 'BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf')
t3 = [t for t in r3.tensors if 'per_layer' in t.name][0]
arr = t3.data  # memmap (160003584, 256) uint8-pair? shape cols 256 = 128 bf16 elems
print('view dtype', arr.dtype, flush=True)
nrows_total = arr.shape[0]
# interpret rows as bf16 -> fp32
rng = np.random.default_rng(0)
nsel = 40000
sel = np.sort(rng.choice(nrows_total, nsel, replace=False))
# read in chunks
rows = np.empty((nsel, 128), dtype=np.float32)
CH = 2000
for i in range(0, nsel, CH):
    blk = arr[sel[i:i+CH]]  # (c,256) uint8
    u16 = blk.view(np.uint16) if blk.dtype != np.uint16 else blk
    # bf16 -> fp32: shift <<16
    if blk.dtype == np.uint8:
        u16 = blk.reshape(len(blk), -1, 2).astype(np.uint16)
        u16 = (u16[:,:,1] << 8) | u16[:,:,0]
    u16 = u16.reshape(len(blk), 128)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    rows[i:i+CH] = f32
print('sampled rows', rows.shape, 'row rms', float(np.sqrt((rows**2).mean())), flush=True)
rows.tofile('/tmp/ple_rows.f32')
json.dump({'nrows': nsel, 'ncols': 128}, open('/tmp/ple_meta.json','w'))
