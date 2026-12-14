#!/usr/bin/env python3
"""Low-rank surrogate sensitivity scaling screen."""
import json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'));sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf import GGUFReader
from ngram_quantization_screen import fit_projections,load_gguf_rows
from ngram_trace_analysis import PLE_HEAD_OFFSETS
from phase2c_sensitivity_codec import ROW_WIDTH,TOTAL_ROWS,SEED,metrics,projection_error,quantize_weighted

def main():
 t0=time.time();rng=np.random.default_rng(SEED);reader=GGUFReader('/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf')
 key,value=fit_projections();proj=np.concatenate([key,value],0).astype(np.float32)
 screen=json.loads((ROOT/'results'/'phase2'/'ngram_quantization_screen.json').read_text())
 centers={b:np.array(next(x for x in screen['results'] if x['method']==f'scalar_lloyd_{b}bit_rms')['codebook'],dtype=np.float32) for b in [1,2]}
 out=[]
 for head in [0,1,2,8,15]:
  start=int(PLE_HEAD_OFFSETS[head]);end=int(PLE_HEAD_OFFSETS[head+1]) if head+1<len(PLE_HEAD_OFFSETS) else TOTAL_ROWS
  ids=rng.choice(end-start,320,replace=False);ev=load_gguf_rows(reader,start+np.sort(ids[128:]))
  ps=proj[:,head*ROW_WIDTH:(head+1)*ROW_WIDTH];hf=(ps.T@ps).astype(np.float32);hd=np.maximum(np.diag(hf),1e-12);hf=(hf/np.mean(hd)).astype(np.float32);hd=(hd/np.mean(np.diag((ps.T@ps).astype(np.float32)))).astype(np.float32)
  vals,vecs=np.linalg.eigh(hf)
  for bits in [1,2]:
   for rank in [4,8,16,32]:
    v=vecs[:,-rank:];lam=vals[-rank:];hl=(v*lam)@v.T
    idx,sc,rec=quantize_weighted(ev,centers[bits],hd,hl)
    m=metrics(ev,rec,hd,hf);m.update(projection_error(ev,rec,ps))
    out.append({'head':head,'bits':bits,'rank':rank,'method':f'lowrank{rank}_sensitivity_scale',**m})
  print('done',head,flush=True)
 res={'seed':SEED,'scope':'low-rank approximation of projection-energy surrogate H; not full Jacobian','wall_time_s':time.time()-t0,'results':out}
 p=ROOT/'results'/'phase2c'/'lowrank_sensitivity_screen.json';p.write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({'out':str(p),'wall_time_s':res['wall_time_s']},indent=2))
if __name__=='__main__':main()
