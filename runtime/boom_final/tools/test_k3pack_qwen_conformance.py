#!/usr/bin/env python3
"""Validate exact packed byte roundtrip for the K3Pack-inspired Qwen codec."""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
import pilot_k3pack_codec as p
import k3pack_qwen_codec as c

def main():
 torch.set_num_threads(2)
 ap=argparse.ArgumentParser();ap.add_argument('bf16_gguf');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--expert',type=int,default=236);ap.add_argument('--out',required=True);args=ap.parse_args()
 ts=p.tensors_by_name(args.bf16_gguf)
 # deterministic small table sample around the requested expert; conformance does not tune quality
 ids=sorted(set([args.expert,236,112,216,6,44,164,178,20]))
 sample=[p.load_bf16_expert(ts,args.layer,e) for e in ids]
 results=[]
 for group in [128,16]:
  cbs,tabs=p.learn_tables(sample,group)
  cbs=[x.half().float() for x in cbs];tabs=[x.half().float() for x in tabs]
  st=p.load_bf16_expert(ts,args.layer,args.expert)
  for mi,(name,w) in enumerate(zip(['gate','up','down'],st)):
   y,idx,sc=p.k3_quant_matrix(w,group,cbs[mi],tabs[mi],return_codes=True)
   blob=c.pack_matrix(idx.numpy().astype(np.uint8),sc.numpy().astype(np.uint8),w.shape[0],w.shape[1],group,alpha_code=128,bias_code=0)
   dec,meta=c.decode_matrix(blob,w.shape[0],w.shape[1],group,cbs[mi].numpy(),tabs[mi].numpy())
   diff=np.abs(dec-y.numpy()).max()
   results.append({'group':group,'matrix':name,'shape':list(w.shape),'packed_bytes':len(blob),'expected_bytes':c.matrix_storage(w.shape[0],w.shape[1],group),'roundtrip_exact':bool(np.array_equal(dec,y.numpy())),'max_abs_diff':float(diff),'meta':meta})
 out={'schema':'qwen4boom.k3pack-codec-conformance.v1','status':'PACKED_FORMAT_CONFORMANCE_NOT_QUALITY_PROOF','layer':args.layer,'expert':args.expert,'results':results,'all_exact':all(r['roundtrip_exact'] for r in results)}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
