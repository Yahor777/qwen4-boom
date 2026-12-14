#!/usr/bin/env python3
"""Verify tokenizer/capture metadata from leading GGUF ranges without downloading weights."""
import hashlib
import json
import os
import struct
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase12" / "integration" / "REMOTE_METADATA_CHECK.json"
CACHE = Path.home() / ".cache" / "qwen4-boom" / "phase12-gguf-heads"

fixed = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
type_names = {0:'f32',1:'f16',2:'q4_0',3:'q4_1',6:'q5_0',7:'q5_1',8:'q8_0',9:'q8_1',10:'q2_k',11:'q3_k',12:'q4_k',13:'q5_k',14:'q6_k',15:'q8_k',16:'iq2_xxs',17:'iq2_xs',18:'iq3_xxs',19:'iq1_s',20:'iq4_nl',21:'iq3_s',22:'iq2_s',23:'iq4_xs',24:'i8',25:'i16',26:'i32',27:'i64',28:'f64',29:'iq1_m',30:'bf16'}

def read_str(b, o):
    n = struct.unpack_from('<Q', b, o)[0]
    o += 8
    s = b[o:o+n].decode('utf8', 'replace')
    return s, o+n

def parse_gguf_head(path):
    b = path.read_bytes()
    o = 4
    version = struct.unpack_from('<I', b, o)[0]; o += 4
    nt, nkv = struct.unpack_from('<QQ', b, o); o += 16
    kv = {}
    def val(t, o):
        if t in fixed:
            fmt = fixed[t]
            return struct.unpack_from('<'+fmt, b, o)[0], o+struct.calcsize(fmt)
        if t == 8:
            return read_str(b, o)
        if t == 9:
            et = struct.unpack_from('<I', b, o)[0]
            n = struct.unpack_from('<Q', b, o+4)[0]
            o += 12
            arr = []
            for _ in range(n):
                x, o = val(et, o)
                arr.append(x)
            return arr, o
        raise ValueError(f'unsupported gguf metadata type {t}')
    for _ in range(nkv):
        key, o = read_str(b, o)
        typ = struct.unpack_from('<I', b, o)[0]; o += 4
        x, o = val(typ, o)
        kv[key] = x
    tensor_types = Counter()
    tensor_names = []
    for _ in range(nt):
        name, o = read_str(b, o)
        nd = struct.unpack_from('<I', b, o)[0]; o += 4 + 8*nd
        typ = struct.unpack_from('<I', b, o)[0]; o += 4
        o += 8
        tensor_types[type_names.get(typ, str(typ))] += 1
        tensor_names.append(name)
    digest = {}
    for key in ['tokenizer.ggml.tokens', 'tokenizer.ggml.token_type', 'tokenizer.ggml.merges']:
        if key in kv:
            raw = json.dumps(kv[key], ensure_ascii=False, separators=(',', ':')).encode()
            digest[key] = {'sha256': hashlib.sha256(raw).hexdigest(), 'length': len(kv[key])}
    chat_template = kv.get('tokenizer.chat_template')
    return {
        'gguf_version': version,
        'tensor_count': nt,
        'kv_count': nkv,
        'metadata_end_offset': o,
        'split_no': kv.get('split.no'),
        'split_count': kv.get('split.count'),
        'split_tensors_count': kv.get('split.tensors.count'),
        'architecture': kv.get('general.architecture'),
        'model_type': kv.get('general.type'),
        'general_size_label': kv.get('general.size_label'),
        'block_count': kv.get('qwen4exp.block_count') or kv.get('dflash.block_count'),
        'nextn_predict_layers': kv.get('qwen4exp.nextn_predict_layers'),
        'trunk_block_count': (kv.get('qwen4exp.block_count') - kv.get('qwen4exp.nextn_predict_layers', 0)) if kv.get('qwen4exp.block_count') else kv.get('dflash.block_count'),
        'expert_count': kv.get('qwen4exp.expert_count'),
        'dflash_target_feature_source': kv.get('dflash.target.feature_source'),
        'dflash_target_feature_legacy': kv.get('dflash.target_feature'),
        'dflash_target_layers': kv.get('dflash.target_layers'),
        'tokenizer_digests': digest,
        'chat_template_sha256': hashlib.sha256(chat_template.encode()).hexdigest() if isinstance(chat_template, str) else None,
        'chat_template_length': len(chat_template) if isinstance(chat_template, str) else 0,
        'tensor_type_counts': dict(sorted(tensor_types.items())),
        'first_tensor': tensor_names[0] if tensor_names else None,
        'last_tensor': tensor_names[-1] if tensor_names else None,
    }

def fetch_head(repo, revision, filename, cache_name, nbytes):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / cache_name
    if not path.exists() or path.stat().st_size != nbytes:
        url = f'https://huggingface.co/{repo}/resolve/{revision}/{filename}'
        req = urllib.request.Request(url, headers={'Range': f'bytes=0-{nbytes-1}'})
        data = urllib.request.urlopen(req, timeout=90).read()
        if len(data) != nbytes:
            raise RuntimeError(f'short range for {filename}: {len(data)}')
        path.write_bytes(data)
    return path

def main():
    items = {
        'target_gsq_iq3xxs_shard1': fetch_head(
            'SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF', '2fd6dc3541d7c673ece1be452d4decac9208bd55',
            'standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf', 'gsq-iq3xxs-shard1.head', 11_006_722),
        'target_gsq_iq3xxs_shard2_ple': fetch_head(
            'SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF', '2fd6dc3541d7c673ece1be452d4decac9208bd55',
            'standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf', 'gsq-iq3xxs-shard2.head', 173),
        'target_ista_bf16_shard2_ple': fetch_head(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF', '5ad37d0645bfce69cab202c1077fad1243e25bed',
            'ngram/Qwen4-35B-A3B-ngram-BF16.gguf', 'ista-ngram-bf16.head', 173),
        'target_ista_q8_shard2_ple': fetch_head(
            'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF', '5ad37d0645bfce69cab202c1077fad1243e25bed',
            'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf', 'ista-ngram-q8.head', 173),
        'draft_gufo_q4km': fetch_head(
            'gufo-org/Qwen4-35B-A3B-DFlash2-GGUF', '66d7eb473e4a26ce6331e7cf78a2551b439e341a',
            'Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf', 'gufo-dflash2-q4km.head', 10_950_907),
        'draft_gufo_bf16': fetch_head(
            'gufo-org/Qwen4-35B-A3B-DFlash2-GGUF', '66d7eb473e4a26ce6331e7cf78a2551b439e341a',
            'Qwen4-35B-A3B-DFlash2-BF16.gguf', 'gufo-dflash2-bf16.head', 10_950_907),
    }
    out = {k: parse_gguf_head(v) for k, v in items.items()}
    t = out['target_gsq_iq3xxs_shard1']['tokenizer_digests']
    d = out['draft_gufo_q4km']['tokenizer_digests']
    out['cross_artifact'] = {
        key.replace('tokenizer.ggml.', '').replace('.', '_') + '_sha256_equal': t.get(key, {}).get('sha256') == d.get(key, {}).get('sha256')
        for key in ['tokenizer.ggml.tokens', 'tokenizer.ggml.token_type', 'tokenizer.ggml.merges']
    }
    db = out['draft_gufo_bf16']['tokenizer_digests']
    for key in ['tokenizer.ggml.tokens', 'tokenizer.ggml.token_type', 'tokenizer.ggml.merges']:
        name = 'bf16_' + key.replace('tokenizer.ggml.', '').replace('.', '_') + '_sha256_equal'
        out['cross_artifact'][name] = t.get(key, {}).get('sha256') == db.get(key, {}).get('sha256')
    shard1 = out['target_gsq_iq3xxs_shard1']
    shard2 = out['target_gsq_iq3xxs_shard2_ple']
    complete_count = shard1['tensor_count'] + shard2['tensor_count']
    out['target_split_inventory'] = {
        'shard1_tensor_count': shard1['tensor_count'],
        'shard2_ple_tensor_count': shard2['tensor_count'],
        'complete_split_tensor_count': complete_count,
        'split_tensors_count_shard1': shard1['split_tensors_count'],
        'split_tensors_count_shard2': shard2['split_tensors_count'],
        'complete_count_matches_split_metadata': complete_count == shard1['split_tensors_count'] == shard2['split_tensors_count'],
        'ple_tensor_name': shard2['first_tensor'],
        'ple_tensor_type_counts': shard2['tensor_type_counts'],
        'shard2_metadata_end_offset': shard2['metadata_end_offset'],
        'alternative_bf16_ple_split_metadata': {
            'split_no': out['target_ista_bf16_shard2_ple']['split_no'],
            'split_count': out['target_ista_bf16_shard2_ple']['split_count'],
            'split_tensors_count': out['target_ista_bf16_shard2_ple']['split_tensors_count'],
            'tensor_type_counts': out['target_ista_bf16_shard2_ple']['tensor_type_counts'],
        },
        'alternative_q8_ple_split_metadata': {
            'split_no': out['target_ista_q8_shard2_ple']['split_no'],
            'split_count': out['target_ista_q8_shard2_ple']['split_count'],
            'split_tensors_count': out['target_ista_q8_shard2_ple']['split_tensors_count'],
            'tensor_type_counts': out['target_ista_q8_shard2_ple']['tensor_type_counts'],
        },
    }
    out['evidence_type'] = 'MEASURED_REMOTE_GGUF_METADATA_RANGE_ONLY_NO_WEIGHT_PAYLOAD'
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(out['cross_artifact'], indent=2))

if __name__ == '__main__':
    main()
