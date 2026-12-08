#!/usr/bin/env python3
"""Analyze diverse-domain routing id dumps from Agent 4 imatrix run."""
import json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[2]
DUMP=Path('/home/ubuntu/data/agent4_routing_dump')
CORP=ROOT/'results/parallel/agent4/data/diverse_routing_corpus.txt'

def load_chunk(p):
    lines=p.with_suffix('.csv').read_text().splitlines();ne0,ne1,nb0,nb1=map(int,lines[1].split(','))
    raw=np.fromfile(p,dtype=np.uint8);out=np.empty((ne1,ne0),dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):out[row,idx]=np.frombuffer(raw[row*nb1+idx*nb0:row*nb1+idx*nb0+4],dtype=np.int32)[0]
    return out

def entropy(counts):
    p=counts[counts>0]/counts.sum();return float(-(p*np.log(p)).sum()/np.log(256))

def exact_ranges(tok,ids):
    ranges=[]
    for dom in ['english','russian','python_code','math','json_tool']:
        for split in ['calibration','heldout']:
            marker=f'===== DOMAIN {dom} SPLIT {split} ====='
            q=tok.encode(marker,add_special_tokens=False).ids
            hits=[i for i in range(len(ids)-len(q)+1) if ids[i:i+len(q)]==q]
            if len(hits)!=1:raise RuntimeError((dom,split,hits))
            ranges.append({'domain':dom,'split':split,'marker_start':hits[0],'content_start':hits[0]+len(q)+1})
    ranges.sort(key=lambda x:x['marker_start'])
    for i,r in enumerate(ranges):
        r['content_end']=ranges[i+1]['marker_start'] if i+1<len(ranges) else len(ids)
    return ranges

def main():
    tok=Tokenizer.from_file('/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json')
    text=CORP.read_text();ids_tok=tok.encode(text,add_special_tokens=False).ids;total=len(ids_tok)
    ranges=exact_ranges(tok,ids_tok);nchunks=(total+511)//512
    posmap=np.full(total,'boundary',dtype=object)
    for r in ranges:posmap[r['content_start']:r['content_end']]=r['domain']+'_'+r['split']
    out={'corpus':str(CORP),'corpus_sha256':hashlib.sha256(CORP.read_bytes()).hexdigest(),'tokens_no_special':total,'chunks':nchunks,'token_ranges':ranges,'positional_domain_mapping':'exact marker-token positions; final partial 99-token chunk was not processed by llama-imatrix','layers':{}}
    for layer in [0,10,39]:
        chunks=[]
        for ci in range(nchunks):
            p=DUMP/f'blk_{layer}_ffn_gate_exps_weight_ids_chunk{ci}.bin'
            if p.exists():chunks.append(load_chunk(p))
        ids=np.concatenate(chunks,0);nrows=ids.shape[0]
        layerout={'rows':int(nrows),'domains':{}}
        for key in sorted(set(posmap[:nrows])-{'boundary'}):
            rows=np.array([i for i in range(nrows) if posmap[i]==key],dtype=np.int64)
            if len(rows)==0:continue
            arr=ids[rows];c=np.bincount(arr.reshape(-1),minlength=256);order=np.argsort(c)[::-1]
            cooc=Counter()
            for row in arr[::16]:
                u=sorted(set(map(int,row)))
                for i,a in enumerate(u):
                    for b in u[i+1:]:cooc[(a,b)]+=1
            layerout['domains'][key]={'rows':int(len(rows)),'normalized_entropy':entropy(c),'active_experts':int((c>0).sum()),'top8_coverage':float(c[order[:8]].sum()/c.sum()),'top32_coverage':float(c[order[:32]].sum()/c.sum()),'top_experts':[{'expert':int(e),'count':int(c[e])} for e in order[:12]],'rare_nonzero_experts':[{'expert':int(e),'count':int(c[e])} for e in order[::-1] if c[e]>0][:12],'top_cooccurrences':[{'a':int(a),'b':int(b),'count':int(n)} for (a,b),n in cooc.most_common(12)]}
        out['layers'][str(layer)]=layerout
    p=ROOT/'results/parallel/agent4/routing_analysis.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'out':str(p),'tokens':total,'ranges':ranges}))
if __name__=='__main__':main()
