#!/usr/bin/env python3
"""Capture consecutive hidden layers 9-12 under controlled external PLE codecs."""
import json, os, subprocess, threading, time, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/home/ubuntu/data/phase13_quality/captures")
OUT = ROOT / "results/phase13/quality"
RESEARCH = ROOT / "research/phase13/quality"
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
REFSEQ = Path("/home/ubuntu/data/phase12_quality/phase8_ref_sequential.kld")
LAYERS = [9,10,11,12]

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
 return h.hexdigest()

def vram():
 try:
  x=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=2)
  return max(int(v.strip()) for v in x.splitlines() if v.strip())
 except Exception:return 0

def account(wall,failed,peak,label):
 p=RESEARCH/'GPU_ACCOUNTING.json'; x=json.loads(p.read_text());a=x.setdefault('actual_execution_accounting',{})
 a['total_gpu_wall_s']=float(a.get('total_gpu_wall_s',0))+wall
 a['failed_gpu_launches']=int(a.get('failed_gpu_launches',0))+failed
 a['peak_vram_mib_observed']=max(int(a.get('peak_vram_mib_observed',0)),peak)
 a.setdefault('completed_launches',[]).append({'label':label,'wall_s':wall,'peak_vram_mib':peak,'failed':failed})
 p.write_text(json.dumps(x,indent=2)+'\n')

def run(codec):
 run=DATA/codec
 if run.exists():
  import shutil;shutil.rmtree(run)
 (run/'hidden').mkdir(parents=True)
 env=os.environ.copy()
 for k in list(env):
  if k.startswith('QWEN_') or k=='KLD_TOKEN_DUMP_PATH':env.pop(k,None)
 env.update({
  'KLD_TOKEN_DUMP_PATH':str(run/'tokens.csv'),
  'QWEN_PROBE_DIR':str(run/'hidden'),'QWEN_PROBE_LAYERS':'9,10,11,12','QWEN_PROBE_MODE':'capture',
  'QWEN_PLE_MODE':'external','QWEN_PLE_EXTERNAL_PATH':f'/home/ubuntu/data/phase13_quality/replacements/{codec}.plexr1',
  'QWEN_PERTURB_CTX':'512','QWEN_PERTURB_NSEQ':'1'})
 cmd=[str(BIN),'-m',str(CORE),'--ple',str(PLE),'-ngl','99','-cmoe','-c','512','-b','512','-t','4','-tb','4','--seed','20261210','-f',str(CORPUS),'--chunks','7','--kl-divergence','--kl-divergence-base',str(REFSEQ)]
 peak=[vram()];stop=threading.Event()
 def poll():
  while not stop.is_set():peak[0]=max(peak[0],vram());stop.wait(.3)
 t=time.perf_counter();th=threading.Thread(target=poll,daemon=True);th.start()
 with open(run/'run.log','w') as f:rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
 stop.set();th.join(1);wall=time.perf_counter()-t;account(wall,int(rc!=0),peak[0],f'capture9_12_{codec}')
 if rc:raise RuntimeError(f'{codec} rc {rc}')
 return {'wall_s':wall,'peak_vram_mib':peak[0]}

def compare(codecs):
 base=DATA/'bf16_exact'/'hidden'
 rows=[]
 for codec in codecs:
  if codec=='bf16_exact':continue
  for layer in LAYERS:
   a=np.memmap(base/f'probe_layer{layer}.f32',dtype='<f4',mode='r')
   b=np.memmap(DATA/codec/'hidden'/f'probe_layer{layer}.f32',dtype='<f4',mode='r')
   # sample every 17th element for memory-efficient diagnostic, plus exact norm estimates on chunks
   aa=np.asarray(a[::17],dtype=np.float64);bb=np.asarray(b[::17],dtype=np.float64)
   rel=float(np.linalg.norm(bb-aa)/max(np.linalg.norm(aa),1e-20))
   rows.append({'codec':codec,'layer':layer,'sampled_relative_l2_vs_exact':rel,'sample_stride':17})
 return rows

def main():
 codecs=['bf16_exact','gguf_iq4_nl','pvq17_m17']
 DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 runs={}
 for c in codecs:runs[c]=run(c)
 comp=compare(codecs)
 files=[]
 for c in codecs:
  for layer in LAYERS:
   p=DATA/c/'hidden'/f'probe_layer{layer}.f32'
   files.append({'codec':c,'layer':layer,'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
 x={'schema':'qwen4boom.phase13.consecutive-captures.v1','layers':LAYERS,'position_semantics':'sequential global_pos=chunk_index*512+local_pos; -b512; QWEN_PERTURB_NSEQ=1','runs':runs,'comparison':comp,'files':files,'evidence_boundary':'controlled external PLE replacement on IQ3_XXS core; hidden propagation diagnostic, not integrated packed codec'}
 (OUT/'CONSECUTIVE_CAPTURES_9_12.json').write_text(json.dumps(x,indent=2)+'\n')
 print(json.dumps({'event':'captures_done','comparison':comp},indent=2))
if __name__=='__main__':main()
