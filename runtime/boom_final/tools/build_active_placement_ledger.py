#!/usr/bin/env python3
"""Build tensor-by-tensor active/placement ledger for qwen4exp GGUF.

This is a static execution-layout ledger. Active compute bytes are logical weight
bytes scanned by batch-1 decode; they are distinct from physical SSD/PCIe traffic.
"""
import argparse,json,re,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
import gguf

LAYER_RE=re.compile(r'^blk\.(\d+)\.(.+)$')

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
 return h.hexdigest()

def u32(reader,key,default=None):
 f=reader.fields.get(key)
 if f is None:return default
 try:return int(f.parts[-1][0])
 except Exception:return default

def classify(name):
 if 'ffn_gate_up_exps.weight' in name or 'ffn_down_exps.weight' in name or 'ffn_gate_exps.weight' in name or 'ffn_up_exps.weight' in name:
  return 'routed_experts','external_host_streamed_experts'
 if name=='per_layer_token_embd.packed':
  return 'ple_packed_sparse_table','cpu_mapped_lazy_sparse_table'
 if name=='token_embd.weight':
  return 'token_embedding_sparse_table','vulkan_host_embedding_buffer'
 m=LAYER_RE.match(name)
 if m and '.ple_' in name:
  return 'layer_ple_dense_projection','vulkan0_resident_model_buffer'
 if name.startswith('output'):
  return 'output_head','vulkan0_resident_model_buffer'
 if 'ffn_gate_inp' in name:
  return 'router_dense','vulkan0_resident_model_buffer'
 if name.startswith('blk.'):
  return 'layer_dense','vulkan0_resident_model_buffer'
 return 'global_dense','vulkan0_resident_model_buffer'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('output')
 ap.add_argument('--no-file-hash',action='store_true')
 args=ap.parse_args()
 r=gguf.GGUFReader(args.model)
 nexp=u32(r,'qwen4exp.expert_count',256);topk=u32(r,'qwen4exp.expert_used_count',8)
 rows=[];cats={};places={}
 for t in r.tensors:
  name=t.name;size=int(t.n_bytes);typ=str(t.tensor_type).split('.')[-1];shape=[int(x) for x in t.shape]
  m=LAYER_RE.match(name);layer=int(m.group(1)) if m else None
  role,placement=classify(name)
  if role=='routed_experts':
   active=size*topk/nexp
   active_note='topk expert slots per layer assuming distinct experts; logical compute scan, not physical cache miss traffic'
  elif role=='token_embedding_sparse_table':
   rows_count=shape[1] if len(shape)>1 else 1
   active=size/rows_count
   active_note='one input embedding row per token; full resident table is not scanned'
  elif role=='ple_packed_sparse_table':
   active=0.0
   active_note='sparse row table; measured runtime logical/direct-row cost is recorded separately, full table is not scanned'
  else:
   active=float(size)
   active_note='dense weight scanned for batch-1 decode logical compute'
  row={'name':name,'layer':layer,'shape':shape,'type':typ,'bytes':size,'role':role,'placement':placement,'active_decode_logical_bytes_per_token':round(active,3),'active_note':active_note}
  rows.append(row)
  for key,val in ((cats,role),(places,placement)):
   d=key.setdefault(val,{'resident_bytes':0,'tensors':0,'active_decode_logical_bytes_per_token':0.0})
   d['resident_bytes']+=size;d['tensors']+=1;d['active_decode_logical_bytes_per_token']+=active
 total_active=sum(x['active_decode_logical_bytes_per_token'] for x in rows)
 dense_gpu_active=sum(x['active_decode_logical_bytes_per_token'] for x in rows if x['placement']=='vulkan0_resident_model_buffer')
 expert_active=sum(x['active_decode_logical_bytes_per_token'] for x in rows if x['role']=='routed_experts')
 emb_row=next((x['active_decode_logical_bytes_per_token'] for x in rows if x['role']=='token_embedding_sparse_table'),0)
 out={
  'schema':'qwen4boom.active-placement-ledger.v1',
  'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
  'model':{'path':args.model,'bytes':Path(args.model).stat().st_size,'sha256':None if args.no_file_hash else sha256(args.model)},
  'metadata':{'expert_count':nexp,'expert_used_count':topk},
  'tensor_count':len(rows),
  'placement_reconciliation':{
   'vulkan0_model_buffer_bytes_reported_by_runtime':1695.04*1024*1024,
   'vulkan0_static_weight_bytes':places.get('vulkan0_resident_model_buffer',{}).get('resident_bytes',0),
   'vulkan_host_model_buffer_bytes_reported_by_runtime':272.81*1024*1024,
   'vulkan_host_static_weight_bytes':places.get('vulkan_host_embedding_buffer',{}).get('resident_bytes',0),
   'cpu_mapped_model_buffer_bytes_reported_by_runtime':3082.34*1024*1024,
   'cpu_mapped_static_packed_ple_bytes':places.get('cpu_mapped_lazy_sparse_table',{}).get('resident_bytes',0),
   'external_streamed_expert_bytes_reported_by_runtime':13200*1024*1024,
   'external_streamed_expert_static_bytes':places.get('external_host_streamed_experts',{}).get('resident_bytes',0)
  },
  'summary':{
   'active_decode_logical_weight_bytes_per_token':round(total_active,3),
   'active_decode_logical_weight_mib_per_token':round(total_active/1048576,3),
   'vulkan0_resident_dense_active_bytes_per_token':round(dense_gpu_active,3),
   'routed_expert_active_logical_bytes_per_token':round(expert_active,3),
   'token_embedding_row_logical_bytes_per_token':round(emb_row,3),
   'student_bank16_q45_contract_expert_bytes_per_token':283115520,
   'student_bank16_reduction_vs_current_expert_active':round(expert_active/283115520,4) if expert_active else None
  },
  'runtime_sparse_read_measurements':{
   'ple_direct_rows':{'logical_read_bytes_per_token':360.7857142857143,'system_read_request_bytes_per_token':8510.984126984127,'rows_per_token':16,'source':'results/boom_final/pr65_runtime_integration_20261212/current_pr67_qsa/ple_direct_rows_incremental_cost.json'},
   'ple_logical_lookup_rows_only':{'logical_row_bytes_per_token':288.0,'source':'results/boom_final/ple_sparse_bytes/ple_sparse_bytes.json'}
  },
  'categories':cats,
  'placements':places,
  'tensors':rows,
  'notes':[
   'active decode bytes are logical weight scan bytes for batch-1 autoregressive decode, not physical SSD, PCIe or DRAM traffic',
   'routed expert active bytes scale linearly with topk expert evaluations; cache hits reduce physical traffic but not dequant/compute scan of the selected resident copy',
   'embedding and packed PLE tables are sparse-row resident footprints, so their full multi-GB size is excluded from per-token active scan',
   'prefill weight traffic can be amortized across positions by matrix multiplication and is not represented by this batch-1 decode metric',
   'KV cache, recurrent state, activations, dequant scratch, output sampling and runtime workspaces are excluded',
   'runtime placement names are inferred from exact buffer-size reconciliation in Vulkan streamed production logs; CUDA/CPU-only placement differs'
  ]
 }
 Path(args.output).parent.mkdir(parents=True,exist_ok=True)
 Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out['summary'],indent=2))
if __name__=='__main__':main()
