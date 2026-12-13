#!/usr/bin/env python3
"""Write an exact modified-file manifest for a patched llama.cpp worktree."""
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path

PINNED_SHA = '59b716523f1ba73be12a9f0f51eb4c072b7fa523'

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('worktree')
    ap.add_argument('patch_path')
    ap.add_argument('out')
    ap.add_argument('--schema',default='qwen4boom.canonical-runtime-tree-manifest.v1')
    args=ap.parse_args()
    root=Path(args.worktree)
    actual=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if actual!=PINNED_SHA:
        raise SystemExit(f'unexpected pinned sha: {actual}')
    lines=subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).splitlines()
    entries=[]
    for line in lines:
        if len(line)<4: continue
        status=line[:2].strip()
        path=line[3:]
        if ' -> ' in path: raise SystemExit(f'renamed paths unsupported: {path}')
        full=root/path
        if not full.is_file(): raise SystemExit(f'missing or non-file path: {path}')
        entries.append({'path':path,'worktree_status':status,'sha256':sha256(full),'bytes':full.stat().st_size})
    entries.sort(key=lambda x:x['path'])
    patch_bytes=Path(args.patch_path).read_bytes()
    manifest={
        'schema':args.schema,
        'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'upstream':'https://github.com/ggml-org/llama.cpp',
        'pinned_sha':PINNED_SHA,
        'patch_path':args.patch_path,
        'patch_sha256':hashlib.sha256(patch_bytes).hexdigest(),
        'status':'EXACT_WORKTREE_MANIFEST_FOR_DIAGNOSTIC_BUILD_VALIDATION_NOT_RELEASE_GO',
        'rules':[
            'every modified or untracked file in the llama.cpp worktree must exactly match this manifest',
            'no additional modified, untracked, ignored-generated source files are allowed in the source checkout at build validation time',
            'this validates source tree provenance only; compiler, flags, binary behavior, physical resources and strict gates require separate ledgers'
        ],
        'files':entries,
    }
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'out':str(out),'files':len(entries),'manifest_sha256':sha256(out),'patch_sha256':manifest['patch_sha256']}))
if __name__=='__main__':main()
