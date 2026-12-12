#!/usr/bin/env python3
"""Analyze logical/physical sparse PLE row traffic for fixed real token sequences."""
import json,struct,statistics
from pathlib import Path

MODEL='/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf'
ROW_BYTES=18
PAGE=4096

def read_meta(p):
    f=open(p,'rb');magic,ver,nt,nkv=struct.unpack('<4sIQQ',f.read(24))
    def rs():
        n=struct.unpack('<Q',f.read(8))[0];return f.read(n).decode()
    def val(t):
        fmt={0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',10:'<Q',11:'<q',12:'<d'}
        if t in fmt:return struct.unpack(fmt[t],f.read(struct.calcsize(fmt[t])))[0]
        if t==7:return bool(f.read(1)[0])
        if t==8:return rs()
        if t==9:
            et=struct.unpack('<I',f.read(4))[0];n=struct.unpack('<Q',f.read(8))[0]
            return [val(et) for _ in range(n)]
        raise ValueError(t)
    kv={}
    for _ in range(nkv):
        k=rs();t=struct.unpack('<I',f.read(4))[0];kv[k]=val(t)
    return kv

def ple_rows(tokens,meta):
    ng=meta['qwen4exp.ple.ngram_size'];per=meta['qwen4exp.ple.heads_per_ngram']
    mult=meta['qwen4exp.ple.layer_multipliers'];offs=meta['qwen4exp.ple.head_offsets'];vs=meta['qwen4exp.ple.head_vocab_sizes'];eos=meta['qwen4exp.ple.eos_token_id']
    nh=(ng-1)*per;allrows=[]
    for i,tok in enumerate(tokens):
        ctx=[tok];cut=False
        for s in range(1,ng):
            t=tokens[i-s] if i-s>=0 else eos
            cut=cut or t==eos
            ctx.append(eos if cut else t)
        rows=[]
        for n in range(2,ng+1):
            mixed=ctx[0]*mult[0]
            for j in range(1,n):mixed ^= ctx[j]*mult[j]
            base=(n-2)*per
            for g in range(per):
                h=base+g;rows.append((mixed%vs[h])+offs[h])
        assert len(rows)==nh
        allrows.append(rows)
    return allrows

def pages_for_rows(rows):
    ps=set()
    for r in rows:
        a=r*ROW_BYTES;b=a+ROW_BYTES-1
        ps.update(range(a//PAGE,b//PAGE+1))
    return ps

def sim_lru(page_seq,cap_bytes):
    cap=max(1,cap_bytes//PAGE);cache=[];instore=set();miss=0
    for p in page_seq:
        if p in instore:
            cache.remove(p);cache.append(p)
        else:
            miss+=1
            if len(cache)>=cap:
                old=cache.pop(0);instore.remove(old)
            cache.append(p);instore.add(p)
    return miss

def analyze(name,tokens,meta):
    rows=ple_rows(tokens,meta);flat=[r for x in rows for r in x]
    token_pages=[pages_for_rows(x) for x in rows]
    page_seq=[p for x in token_pages for p in sorted(x)]
    d={'tokens':len(tokens),'lookups':len(flat),'unique_rows':len(set(flat)),'row_repeat_fraction':1-len(set(flat))/len(flat),
       'logical_row_bytes':len(flat)*ROW_BYTES,'logical_row_bytes_per_token':len(flat)*ROW_BYTES/len(tokens),
       'unique_row_bytes':len(set(flat))*ROW_BYTES,'touched_4k_pages':len(set().union(*token_pages)),
       'worst_case_new_page_bytes_per_token':len(set().union(*token_pages))*PAGE/len(tokens),
       'mean_new_pages_per_token_incremental':0}
    seen=set();new=[]
    for ps in token_pages:
        n=len(ps-seen);new.append(n);seen.update(ps)
    d['mean_new_pages_per_token_incremental']=statistics.mean(new)
    d['mean_new_page_bytes_per_token_incremental']=statistics.mean(new)*PAGE
    d['mean_new_rows_per_token_incremental']=len(set(flat))/len(tokens)
    d['direct512_mean_new_bytes_per_token_approx']=(len(set(flat))/len(tokens))*(1+(ROW_BYTES-1)/512)*512
    d['direct512_all_lookups_bytes_per_token_upper']=(len(flat)/len(tokens))*(1+(ROW_BYTES-1)/512)*512
    d['lru_miss_mb_per_token']={}
    for mib in (64,128,256,512,1024):
        # compressed sequence: repeated consecutive pages still count as hits, direct sequence is adequate for LRU
        d['lru_miss_mb_per_token'][str(mib)]=sim_lru(page_seq,mib*1024*1024)*PAGE/len(tokens)/1e6
    return d

def main():
    meta=read_meta(MODEL)
    mtp=json.load(open(Path(__file__).with_name('fixed_sequences.json')))
    out={'schema':'ple_sparse_bytes_v1','model':MODEL,'row_bytes':ROW_BYTES,'metadata':{k:meta[k] for k in ('qwen4exp.ple.ngram_size','qwen4exp.ple.heads_per_ngram','qwen4exp.ple.head_offsets','qwen4exp.ple.head_vocab_sizes','qwen4exp.ple.eos_token_id')},'sets':{}}
    for name,row in mtp['sets'].items():
        toks=row['all_token_ids']
        out['sets'][name]=analyze(name,toks,meta)
    agg={}
    keys=['logical_row_bytes_per_token','row_repeat_fraction','mean_new_page_bytes_per_token_incremental','direct512_mean_new_bytes_per_token_approx','direct512_all_lookups_bytes_per_token_upper']
    for k in keys:agg[k]=statistics.mean(x[k] for x in out['sets'].values())
    agg['lru_miss_mb_per_token']={m:statistics.mean(x['lru_miss_mb_per_token'][m] for x in out['sets'].values()) for m in ('64','128','256','512','1024')}
    out['aggregate']=agg
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
