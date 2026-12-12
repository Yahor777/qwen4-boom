#!/usr/bin/env python3
"""Estimate per-token active weight bytes for qwen4exp GGUF artifacts.

This is a static execution-layout estimate: dense/output/shared-expert weights are
counted fully per token; routed experts are scaled by expert_used_count/expert_count.
Embedding/PLE sparse row lookups are reported separately as resident footprint, not
as full per-token reads.
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
import gguf

LAYER_RE = re.compile(r'^blk\.(\d+)\.(.+)$')

def field_value(reader, key, default=None):
    f = reader.fields.get(key)
    if f is None: return default
    try:
        if len(f.types) > 1 and str(f.types[0]).endswith('ARRAY'):
            return [int(x[0]) for x in f.parts[5:]]
        if len(f.parts) >= 4:
            return int(f.parts[-1][0])
    except Exception:
        pass
    return default

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--json-out')
    args=ap.parse_args()
    r=gguf.GGUFReader(args.model)
    n_exp=int(field_value(r,'qwen4exp.expert_count',256))
    n_used_raw=field_value(r,'qwen4exp.expert_used_count',8)
    ple_layers=field_value(r,'qwen4exp.ple.layers',[])
    if not isinstance(ple_layers,list): ple_layers=[]
    ple_ngram=int(field_value(r,'qwen4exp.ple.ngram_size',0) or 0)
    ple_hpn=int(field_value(r,'qwen4exp.ple.heads_per_ngram',0) or 0)
    ple_n_heads=max(0,ple_ngram-1)*ple_hpn if ple_ngram and ple_hpn else 0
    n_used=n_used_raw
    kv_heads=int(field_value(r,'qwen4exp.attention.head_count_kv',0) or 0)
    attn_key_len=int(field_value(r,'qwen4exp.attention.key_length',0) or 0)
    attn_val_len=int(field_value(r,'qwen4exp.attention.value_length',0) or 0)
    full_attn_layers=set(); indexer_key_dims={}
    cats={}
    layers={}
    patterns={}
    for t in r.tensors:
        name=t.name; size=int(t.n_bytes); typ=str(t.tensor_type).split('.')[-1]
        m=LAYER_RE.match(name)
        layer=int(m.group(1)) if m else -1
        base=m.group(2) if m else name
        if 0 <= layer < 40 and base == 'indexer.k_proj.weight':
            full_attn_layers.add(layer); indexer_key_dims[layer]=int(t.shape[-1])
        if layer >= 40:
            cat='mtp_nextn_resident'; active=0; active_cat=None
        elif any(x in base for x in ('ffn_gate_up_exps','ffn_down_exps','ffn_gate_exps','ffn_up_exps')):
            cat='routed_experts_resident'
            if isinstance(n_used_raw,list) and 0 <= layer < len(n_used_raw):
                n_used_layer=n_used_raw[layer]
            elif isinstance(n_used_raw,int):
                n_used_layer=n_used_raw
            else:
                n_used_layer=8
            active=size*n_used_layer/n_exp
            active_cat='routed_experts_active_topk'
        elif base.startswith(('ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp')):
            cat='shared_expert'; active=size; active_cat=cat
        elif base.startswith(('attn_','ssm_','hc_','indexer.')) or base in ('attn_norm.weight','ffn_norm.weight'):
            cat='layer_dense'; active=size; active_cat=cat
        elif base.startswith('ple_'):
            cat='layer_ple_projection'; active=size; active_cat=cat
        elif layer >= 0:
            cat='layer_other'; active=size; active_cat=cat
        elif name == 'output.weight':
            cat='output'; active=size; active_cat=cat
        elif 'embd' in name:
            cat='embedding_resident'; active=0; active_cat=None
        else:
            cat='global_other'; active=size; active_cat=cat
        d=cats.setdefault(cat,{'resident_bytes':0,'active_bytes_per_token':0.0,'tensors':0,'types':{}})
        d['resident_bytes']+=size; d['tensors']+=1; d['types'][typ]=d['types'].get(typ,0)+1
        if active_cat:
            cats.setdefault(active_cat,{'resident_bytes':0,'active_bytes_per_token':0.0,'tensors':0,'types':{}})
            d['active_bytes_per_token']+=active
        pkey=('mtp.'+base) if layer >= 40 else (base if layer >= 0 else name)
        pd=patterns.setdefault(pkey,{'resident_bytes':0,'active_bytes_per_token':0.0,'tensors':0,'types':{},'category':cat,'layers':[]})
        pd['resident_bytes']+=size; pd['active_bytes_per_token']+=active; pd['tensors']+=1; pd['types'][typ]=pd['types'].get(typ,0)+1
        if layer not in pd['layers']: pd['layers'].append(layer)
        ld=layers.setdefault(layer,{'resident_bytes':0,'routed_resident_bytes':0,'routed_active_bytes_per_token':0.0,'dense_active_bytes_per_token':0.0})
        ld['resident_bytes']+=size
        if cat=='routed_experts_resident':
            ld['routed_resident_bytes']+=size; ld['routed_active_bytes_per_token']+=active
        elif active:
            ld['dense_active_bytes_per_token']+=active
    ple_sparse={'rows_gathered_per_token_per_ple_layer':ple_n_heads,'logical_bytes_per_token':0.0,'layers':ple_layers,'status':'not applicable'}
    for t in r.tensors:
        if t.name == 'per_layer_token_embd.weight' and len(t.shape) >= 2:
            rows=int(t.shape[1]); row_bytes=float(t.n_bytes)/rows if rows else 0.0
            ple_sparse.update({'status':'estimated_logical_row_bytes_only','row_bytes':row_bytes,'logical_bytes_per_token':row_bytes*ple_n_heads*max(1,len(ple_layers)),'table_rows':rows})
        elif t.name == 'per_layer_token_embd.packed':
            try:
                with open(args.model, 'rb') as f:
                    f.seek(int(t.data_offset))
                    header = f.read(128)
                if len(header) != 128 or header[:8] != b'QPLEH01\x00':
                    raise ValueError('unsupported packed PLE header')
                import struct
                rows, n_q2, ids_off, q1_off, q2_off, total = struct.unpack('<6Q', header[16:64])
                if rows <= 0 or n_q2 > rows or int(total) != int(t.n_bytes):
                    raise ValueError('inconsistent packed PLE header')
                row_payload_bytes = (rows - n_q2)*18 + n_q2*36
                avg_row_bytes = row_payload_bytes/rows
                logical = avg_row_bytes*ple_n_heads*max(1,len(ple_layers))
                q2_frac = n_q2/rows
                def aligned_expected(row_len, alignment):
                    return alignment*(1.0 + (row_len - 1)/alignment)
                row_reads = ple_n_heads*max(1,len(ple_layers))
                expected_512 = row_reads*((1-q2_frac)*aligned_expected(18,512) + q2_frac*aligned_expected(36,512))
                expected_4096 = row_reads*((1-q2_frac)*aligned_expected(18,4096) + q2_frac*aligned_expected(36,4096))
                ple_sparse.update({
                    'status':'packed_header_exact_logical_rows_physical amplification estimated separately',
                    'table_rows':int(rows),
                    'q2_rows':int(n_q2),
                    'q1_rows':int(rows-n_q2),
                    'q2_row_fraction':round(n_q2/rows,9),
                    'average_logical_row_bytes':round(avg_row_bytes,6),
                    'logical_bytes_per_token':round(logical,3),
                    'logical_bytes_per_token_upper':36.0*ple_n_heads*max(1,len(ple_layers)),
                    'directio_read_amplification_estimate':{
                        'row_reads_per_token':ple_n_heads*max(1,len(ple_layers)),
                        'approx_512B_aligned_bytes_per_token':round(expected_512,1),
                        'approx_4096B_aligned_bytes_per_token':round(expected_4096,1),
                        'boundary':'analytical scattered independent-row estimate only; approximation assumes independent uniformly scattered rows and table-average q2 frequency; exact row crossings, actual traffic q2 frequency, OS/device merging and cache behavior are not measured here'
                    }
                })
            except Exception as exc:
                ple_sparse.update({'status':'packed_header_parse_failed_upper_bound_only','error':repr(exc),'logical_bytes_per_token_upper':36.0*ple_n_heads*max(1,len(ple_layers))})
    kv_bytes_per_token=0
    if full_attn_layers and kv_heads and attn_key_len and attn_val_len:
        kv_bytes_per_token=len(full_attn_layers)*kv_heads*(attn_key_len+attn_val_len)*2
    indexer_bytes_per_token=sum(2*int(indexer_key_dims.get(layer,0)) for layer in full_attn_layers)
    kv_indexer_architecture={
      'status':'ARCHITECTURE_DERIVED_BF16_UPPER_REFERENCE_NOT_RUNTIME_ALLOCATION',
      'full_attention_layers':sorted(full_attn_layers),
      'kv_bf16_bytes_per_token_per_sequence':kv_bytes_per_token,
      'indexer_bf16_bytes_per_token_per_sequence':indexer_bytes_per_token,
      'combined_bf16_bytes_per_token_per_sequence':kv_bytes_per_token+indexer_bytes_per_token,
      'combined_bf16_gib_per_sequence':{
        '128Ki':round((kv_bytes_per_token+indexer_bytes_per_token)*131072/1073741824,3),
        '1Mi':round((kv_bytes_per_token+indexer_bytes_per_token)*1048576/1073741824,3)
      },
      'owner_backlog_q4_layout_warning':{
        'bytes_per_token_per_sequence':7200,
        'gib_per_sequence':{'128Ki':0.879,'1Mi':7.031},
        'status':'layout-specific q4_0 K/V plus indexer estimate from independent audit; recurrent state and overhead excluded'
      },
      'boundary':'KV/indexer cache memory is reported separately and is not included in active_weight_bytes_per_token'
    }
    active_total=sum(v['active_bytes_per_token'] for v in cats.values()) + float(ple_sparse.get('logical_bytes_per_token',0.0))
    layer_rows=[]
    for layer in sorted(k for k in layers if k>=0):
        v=layers[layer]
        layer_rows.append({'layer':layer,**{kk:(round(vv,3) if isinstance(vv,float) else vv) for kk,vv in v.items()},'active_total_bytes_per_token':round(v['routed_active_bytes_per_token']+v['dense_active_bytes_per_token'],3)})
    out={
      'schema':'qwen4boom.active-bytes-estimate.v1',
      'model':args.model,
      'expert_count':n_exp,
      'expert_used_count':n_used,
      'active_weight_bytes_per_token':round(active_total,3),
      'active_weight_mib_per_token':round(active_total/1048576,3),
      'categories':cats,
      'tensor_patterns':patterns,
      'ple_sparse_gather':ple_sparse,
      'kv_indexer_architecture':kv_indexer_architecture,
      'layers':layer_rows,
      'notes':[
        'routed expert bytes scaled linearly by expert_used_count/expert_count',
        'PLE projection weights are counted fully per token; packed PLE table rows use exact header q1/q2 row sizes for logical gathered bytes, while direct-I/O alignment amplification is reported only as a separate analytical estimate; blk.40+ MTP/NextN weights are resident footprints and are not counted as target trunk per-token reads',
        'KV/indexer cache is reported separately in kv_indexer_architecture; activations, dequantization scratch and runtime workspaces are excluded'
      ]
    }
    s=json.dumps(out,indent=2)
    if args.json_out: Path(args.json_out).write_text(s+'\n')
    print(json.dumps({k:out[k] for k in ('active_weight_bytes_per_token','active_weight_mib_per_token','expert_count','expert_used_count')},indent=2))
if __name__=='__main__': main()
