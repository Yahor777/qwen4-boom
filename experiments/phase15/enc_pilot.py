import sys, time, numpy as np, torch
sys.path.insert(0, '/tmp/lamq')
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/experiments/phase14/lamq_decode')
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/experiments/phase8/width_adaptive')
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/src')
torch.set_num_threads(8)
from opgraph.codes import viterbi
from decode import load_safetensors, rotation_matrix
from qwen4boom.hf_stream import HfStreamingCheckpoint
import run_phase8_width_oracle as p8

LUT = load_safetensors('/tmp/p14/lamq/luts.safetensors')
L = load_safetensors('/tmp/p14/lamq/layer_10_packed.safetensors')
ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, '/home/ubuntu/repos/qwen4-boom/data/phase5_hf_cache')
g, u, d, _1, _2 = p8.load_bf16_expert(ck, 10, 0)

# encode gate at rtr2: rotate columns, scale rows to unit RMS, viterbi, decode back
sgu = np.where(L['exp.gu.s_in'] < 0, -1.0, 1.0).astype(np.float64)
R = rotation_matrix(2048, sgu).astype(np.float64)  # forward rotation matrix: y = R x
# original weight W acts as y = W x. rotated-representation W_rot satisfies W_rot (R x) = W x -> W_rot = W R^{-1} = W R^T
W = g.astype(np.float64)
Wrot = W @ R.T
rms = np.sqrt((Wrot**2).mean(1, keepdims=True))
Wn = Wrot / rms
t0 = time.time()
for k, lbl in ((2, 'rtr2'), (1, 'rtr1')):
    vals = torch.tensor(LUT[lbl].astype(np.float32))
    st = viterbi(torch.tensor(Wn, dtype=torch.float32), vals, 12, k, chunk=128)
    rec = vals[st].numpy() * rms
    Wrec = rec @ R  # back to original basis
    rel = np.linalg.norm(Wrec - W) / np.linalg.norm(W)
    print(f'{lbl} encode+decode weight relL2: {rel:.4f} (published rtr2 reference 0.310) time {round(time.time()-t0,1)}')
