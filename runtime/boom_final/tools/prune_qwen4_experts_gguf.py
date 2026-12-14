#!/usr/bin/env python3
"""Surgically prune Qwen4 routed experts in a GGUF and strip blk.40 NextN.

This is byte-level surgery for tensors whose expert axis is the outermost GGML
dimension. It preserves every non-expert tensor byte-for-byte and rewrites only:
- blk.*.ffn_gate_exps.weight
- blk.*.ffn_up_exps.weight
- blk.*.ffn_down_exps.weight
- blk.*.ffn_gate_inp.weight
- qwen4exp.expert_count and trunk/NextN metadata
"""
import argparse,json,mmap,os,struct
from make_hybrid_ple_gguf import QT,align,parse,ser_tensor_info,copy_chunks,ser_string


def scalar_size(t):
    sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    return sizes.get(t)


def rewrite_metadata(raw,expert_count):
    scalar_sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    out=bytearray(); last=0; pos=0
    def u32at(p): return struct.unpack_from('<I',raw,p)[0]
    def u64at(p): return struct.unpack_from('<Q',raw,p)[0]
    def skip_value(t,p):
        if t in scalar_sizes: return p+scalar_sizes[t]
        if t==8:
            n=u64at(p); return p+8+n
        if t==9:
            et=u32at(p); n=u64at(p+4); q=p+12
            if et==8:
                for _ in range(n):
                    ln=u64at(q); q+=8+ln
                return q
            if et not in scalar_sizes: raise RuntimeError(f'unsupported array element type {et}')
            return q+scalar_sizes[et]*n
        raise RuntimeError(f'unsupported metadata type {t}')
    while pos<len(raw):
        start=pos
        klen=u64at(pos); pos+=8
        key=raw[pos:pos+klen].decode(); pos+=klen
        typ=u32at(pos); pos+=4
        vpos=pos
        end=skip_value(typ,vpos)
        replacement=None
        if key=='qwen4exp.block_count' and typ==4 and u32at(vpos)==41:
            replacement=ser_string(key)+struct.pack('<II',typ,40)
        elif key=='qwen4exp.nextn_predict_layers' and typ==4 and u32at(vpos)!=0:
            replacement=ser_string(key)+struct.pack('<II',typ,0)
        elif key=='qwen4exp.expert_count' and typ==4:
            replacement=ser_string(key)+struct.pack('<II',typ,expert_count)
        elif key in ('qwen4exp.attention.recurrent_layers','qwen4exp.attention.compress_ratios') and typ==9:
            et=u32at(vpos); n=u64at(vpos+4); esz=scalar_sizes[et]
            if n==41:
                vals=raw[vpos+12:vpos+12+esz*40]
                replacement=ser_string(key)+struct.pack('<IIQ',typ,et,40)+vals
        if replacement is not None:
            out+=raw[last:start]; out+=replacement; last=end
        pos=end
    out+=raw[last:]
    return bytes(out)


def selection_order(sel,layer):
    row=sel['layers'][str(layer)]
    ids=list(row['kept'])+list(row.get('restored',[]))
    if len(ids)!=len(set(ids)): raise RuntimeError(f'layer {layer}: duplicate expert ids')
    return ids


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('input'); ap.add_argument('selection_json'); ap.add_argument('output')
    args=ap.parse_args()
    sel=json.load(open(args.selection_json))
    ver,nt,nk,ms,me,alignment,tensors,data_start=parse(args.input)
    src_file=open(args.input,'rb'); src=mmap.mmap(src_file.fileno(),0,access=mmap.ACCESS_COPY)
    rewritten=[]; ordered=[]
    for t in sorted(tensors,key=lambda x:x['offset']):
        name=t['name']
        if name.startswith('blk.40.'):
            continue
        parts=name.split('.')
        layer=int(parts[1]) if len(parts)>2 and parts[0]=='blk' and parts[1].isdigit() else None
        is_router=(layer is not None and 0<=layer<40 and name==f'blk.{layer}.ffn_gate_inp.weight')
        is_expert=(layer is not None and 0<=layer<40 and name in (
            f'blk.{layer}.ffn_gate_exps.weight',f'blk.{layer}.ffn_up_exps.weight',f'blk.{layer}.ffn_down_exps.weight'))
        if is_router or is_expert:
            ids=selection_order(sel,layer); keep=len(ids)
            old_experts=t['dims'][-1]
            if old_experts!=256: raise RuntimeError(f'{name}: expected 256 experts, got {old_experts}')
            if t['bytes']%old_experts: raise RuntimeError(f'{name}: byte size not divisible by expert count')
            row_bytes=t['bytes']//old_experts
            pieces=[]
            for eid in ids:
                if not 0<=eid<old_experts: raise RuntimeError(f'{name}: bad expert id {eid}')
                pos=data_start+t['offset']+eid*row_bytes
                pieces.append((pos,row_bytes))
            nt2=dict(t)
            nt2['dims']=list(t['dims'][:-1])+[keep]
            nt2['bytes']=row_bytes*keep
            nt2['pieces']=pieces
            rewritten.append((name,old_experts,keep,row_bytes))
            ordered.append(nt2)
        else:
            t['pieces']=[(data_start+t['offset'],t['bytes'])]
            ordered.append(t)
    if len(rewritten)!=160:
        raise RuntimeError(f'expected 160 rewritten expert/router tensors, got {len(rewritten)}')
    expert_count=len(selection_order(sel,0))
    rel=0
    for t in ordered:
        rel=align(rel,alignment); t['new_offset']=rel; rel+=t['bytes']
    removed=nt-len(ordered)
    with open(args.output+'.tmp','wb') as dst:
        dst.write(b'GGUF'); dst.write(struct.pack('<IQQ',ver,len(ordered),nk))
        meta=rewrite_metadata(src[ms:me],expert_count)
        dst.write(meta)
        for t in ordered: dst.write(ser_tensor_info(t))
        pad=align(dst.tell(),alignment)-dst.tell()
        if pad: dst.write(b'\0'*pad)
        cur=0
        for t in ordered:
            pad=t['new_offset']-cur
            if pad: dst.write(b'\0'*pad); cur+=pad
            for pos,n in t['pieces']:
                copy_chunks(dst,src,n,pos); cur+=n
        final_pad=align(cur,alignment)-cur
        if final_pad: dst.write(b'\0'*final_pad)
    os.replace(args.output+'.tmp',args.output)
    print({'output':args.output,'size':os.path.getsize(args.output),'tensors':len(ordered),'removed_nextn_tensors':removed,'rewritten_expert_router_tensors':len(rewritten),'experts_per_layer':expert_count})
if __name__=='__main__': main()
