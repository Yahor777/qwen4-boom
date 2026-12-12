#!/usr/bin/env python3
"""Create GitHub-release-sized exact byte parts plus a verifiable manifest."""
import argparse,hashlib,json,os,time
from pathlib import Path

def sha256_file(p,chunk=64*1024*1024):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  while b:=f.read(chunk): h.update(b)
 return h.hexdigest()

def split_file(src,outdir,part_size=1500*1000*1000):
 src=Path(src); outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
 parts=[]
 with open(src,'rb') as f:
  i=0
  while True:
   name=f'{src.name}.part{i+1:02d}'
   dst=outdir/name
   h=hashlib.sha256(); n=0
   with open(dst,'wb') as o:
    while chunk:=f.read(min(64*1024*1024,part_size-n)):
     if n+len(chunk)>part_size: chunk=chunk[:part_size-n]
     o.write(chunk); h.update(chunk); n+=len(chunk)
     if n>=part_size: break
   if n==0:
    dst.unlink(); break
   parts.append({'name':name,'size_bytes':n,'sha256':h.hexdigest()})
   i+=1
 return parts

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--target',required=True); ap.add_argument('--mmproj'); ap.add_argument('--draft'); ap.add_argument('--outdir',required=True); ap.add_argument('--release-tag',required=True); ap.add_argument('--notes',default='')
 args=ap.parse_args()
 out=Path(args.outdir); out.mkdir(parents=True,exist_ok=True)
 files=[]
 def add_final(path,kind,split):
  p=Path(path); entry={'kind':kind,'name':p.name,'size_bytes':p.stat().st_size,'sha256':sha256_file(p)}
  if split: entry['parts']=split_file(p,out/'parts')
  else:
   dst=out/p.name
   if str(dst.resolve())!=str(p.resolve()):
    dst.write_bytes(p.read_bytes())
  files.append(entry)
 add_final(args.target,'target',True)
 if args.mmproj: add_final(args.mmproj,'mmproj',False)
 if args.draft: add_final(args.draft,'draft',False)
 total=sum(x['size_bytes'] for x in files)
 manifest={'schema':'qwen4boom.release-manifest.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'release_tag':args.release_tag,'package_model_bytes':total,'package_limit_bytes':20000000000,'files':files,'notes':args.notes}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps({'outdir':str(out),'package_model_bytes':total,'headroom_bytes':20000000000-total},indent=2))
if __name__=='__main__': main()
