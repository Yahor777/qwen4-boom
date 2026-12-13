#!/usr/bin/env python3
"""Implementation-accurate local activation screen for fused qkv+gate Q4->K-quant compression.

Uses real captured hc_mixed inputs from the production-artifact runtime. This measures
local linear-operator perturbation only; it is not a downstream/BF16/runtime proof.
"""

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_qcap import iter_qcap, sha256_file


def sha256_path(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_qcap_rows(path):
    rows = []
    for rec in iter_qcap(path):
        a = rec['array'].reshape(-1, rec['array'].shape[-1]).astype(np.float32, copy=False)
        rows.append(a)
    if not rows:
        raise ValueError(f'no records in {path}')
    return np.concatenate(rows, axis=0)


def load_tensor(model, name):
    sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf.gguf_reader import GGUFReader
    from gguf import dequantize
    reader = GGUFReader(model)
    tensor = next(t for t in reader.tensors if t.name == name)
    weight = np.ascontiguousarray(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32)
    return weight, {'shape': [int(x) for x in weight.shape], 'type': str(tensor.tensor_type), 'stored_bytes': int(tensor.n_bytes)}


def quantize_ggml(weight, typ, fn_name, lib):
    sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf import GGML_QUANT_SIZES
    flat = np.ascontiguousarray(weight.reshape(-1), dtype=np.float32)
    bs, ts = GGML_QUANT_SIZES[typ]
    if flat.size % bs:
        raise ValueError('weight size does not divide quant block')
    raw = np.empty((flat.size // bs) * ts, dtype=np.uint8)
    fn = getattr(lib, fn_name)
    fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64]
    st = time.time()
    fn(flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), raw.ctypes.data, flat.size)
    return raw, time.time() - st


def dequantize_ggml(raw, typ, shape, lib):
    sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf import GGMLQuantizationType
    name = {
        GGMLQuantizationType.Q2_K: 'dequantize_row_q2_K',
        GGMLQuantizationType.Q3_K: 'dequantize_row_q3_K',
        GGMLQuantizationType.Q4_K: 'dequantize_row_q4_K',
        GGMLQuantizationType.Q5_K: 'dequantize_row_q5_K',
        GGMLQuantizationType.Q6_K: 'dequantize_row_q6_K',
        GGMLQuantizationType.Q8_0: 'dequantize_row_q8_0',
    }[typ]
    fn = getattr(lib, name)
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    n = int(np.prod(shape))
    sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf import GGML_QUANT_SIZES
    bs, ts = GGML_QUANT_SIZES[typ]
    expected = (n // bs) * ts if n % bs == 0 else -1
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    if n % bs or raw.nbytes != expected:
        raise ValueError(f'malformed quantized payload: nbytes={raw.nbytes}, expected={expected}, n={n}, block={bs}')
    out = np.empty(n, dtype=np.float32)
    fn(raw.ctypes.data, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n)
    return out.reshape(shape)


def batch_stats(x_np, w0, wq, device, batch_size=512):
    x = torch.from_numpy(x_np).to(device)
    a = torch.from_numpy(w0).to(device)
    b = torch.from_numpy(wq).to(device)
    rel2_sum = 0.0
    ref2_sum = 0.0
    cos_vals = []
    err_rms_vals = []
    ref_rms_vals = []
    abs_p = []
    with torch.no_grad():
        for st in range(0, x.shape[0], batch_size):
            xx = x[st:st + batch_size].float()
            y0 = xx @ a.T
            yq = xx @ b.T
            d = yq - y0
            rel2_sum += float(d.square().sum().cpu())
            ref2_sum += float(y0.square().sum().cpu())
            cos_vals.append(torch.nn.functional.cosine_similarity(y0, yq, dim=1).cpu().numpy())
            err_rms_vals.append(d.square().mean(dim=1).sqrt().cpu().numpy())
            ref_rms_vals.append(y0.square().mean(dim=1).sqrt().cpu().numpy())
            abs_p.append(d.abs().amax(dim=1).cpu().numpy())
    cos = np.concatenate(cos_vals)
    er = np.concatenate(err_rms_vals)
    rr = np.concatenate(ref_rms_vals)
    ap = np.concatenate(abs_p)
    ratio = er / np.maximum(rr, 1e-12)
    return {
        'rel_l2_sq': float(rel2_sum / max(ref2_sum, 1e-30)),
        'rel_l2': float(np.sqrt(rel2_sum / max(ref2_sum, 1e-30))),
        'token_cosine_mean': float(cos.mean()),
        'token_cosine_p05': float(np.quantile(cos, 0.05)),
        'token_err_over_ref_rms_mean': float(ratio.mean()),
        'token_err_over_ref_rms_p90': float(np.quantile(ratio, 0.9)),
        'token_absmax_error_p90': float(np.quantile(ap, 0.9)),
        'token_absmax_error_max': float(ap.max()),
    }


def split_stats(x_np, w0, wq, device, splits):
    out = {}
    for name, sl in splits.items():
        out[name] = batch_stats(x_np, w0[sl], wq[sl], device)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--capture-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--artifact-dir', required=True)
    ap.add_argument('--layers', default='0,10,20,30,38')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    os.makedirs(args.artifact_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf import GGMLQuantizationType
    lib = ctypes.CDLL('/home/ubuntu/build-llama-qwen4-cpu/bin/libggml-cpu.so')
    layers = [int(x) for x in args.layers.split(',')]
    qspec = [
        ('q2_K', GGMLQuantizationType.Q2_K, 'quantize_row_q2_K'),
        ('q3_K', GGMLQuantizationType.Q3_K, 'quantize_row_q3_K'),
        ('q4_K_requant', GGMLQuantizationType.Q4_K, 'quantize_row_q4_K'),
    ]
    result = {
        'schema': 'qwen4boom.qkvgate-ggml-quant-local-screen.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'BOUNDED_LOCAL_LINEAR_OPERATOR_SCREEN_NOT_DOWNSTREAM_OR_RUNTIME_PROOF',
        'model': {'path': args.model, 'sha256': sha256_path(args.model)},
        'method': 'production Q4_K fused qkv+gate weights are dequantized, requantized with exact ggml reference quantizers, and applied to real captured hc_mixed inputs; q4_requant is an implementation/control row',
        'split_assumption': 'fused rows are [attn_qkv rows 0:8192 | attn_gate rows 8192:12288], per gguf/constants.py and conv width 8192',
        'layers': {},
    }
    for layer in layers:
        name = f'blk.{layer}.attn_qkv_gate.weight'
        w0, meta = load_tensor(args.model, name)
        xtrain = load_qcap_rows(os.path.join(args.capture_root, 'train', f'hc_mixed-{layer}.qcap'))
        xval = load_qcap_rows(os.path.join(args.capture_root, 'heldout', f'hc_mixed-{layer}.qcap'))
        train_qcap_path = os.path.join(args.capture_root, 'train', f'hc_mixed-{layer}.qcap')
        val_qcap_path = os.path.join(args.capture_root, 'heldout', f'hc_mixed-{layer}.qcap')
        ld = {
            'tensor': name,
            'source_meta': meta,
            'train_rows': int(xtrain.shape[0]),
            'validation_rows': int(xval.shape[0]),
            'capture_files': {
                'train': {'path': train_qcap_path, 'sha256': sha256_path(train_qcap_path)},
                'validation': {'path': val_qcap_path, 'sha256': sha256_path(val_qcap_path)},
            },
            'capture_identity_limitation': 'qcap rows are chunk-position activations without token IDs; local operator screen does not require target alignment, but exact sequence/position identity is not independently verified',
            'baseline_bytes_per_layer': int(meta['stored_bytes']),
            'variants': {},
        }
        baseline_train = batch_stats(xtrain, w0, w0, device)
        ld['self_control_train'] = baseline_train
        y0_train = None
        with torch.no_grad():
            xt = torch.from_numpy(xtrain[:4096]).to(device)
            wt = torch.from_numpy(w0).to(device)
            y0_train = (xt.float() @ wt.T).cpu().numpy()
        row_ms = (y0_train ** 2).mean(axis=0)
        energy_order = np.argsort(-row_ms, kind='stable')
        rng = np.random.default_rng(1234 + layer)
        rand_rows = rng.choice(w0.shape[0], size=4096, replace=False)
        for qname, typ, fn_name in qspec:
            raw, qsec = quantize_ggml(w0, typ, fn_name, lib)
            wq = dequantize_ggml(raw, typ, w0.shape, lib)
            raw_path = os.path.join(args.artifact_dir, f'blk{layer}_attn_qkv_gate_{qname}.raw')
            raw.tofile(raw_path)
            item = {
                'type': qname,
                'bytes_per_layer': int(raw.nbytes),
                'row_bytes': int(raw.nbytes // w0.shape[0]),
                'sha256': hashlib.sha256(raw.data).hexdigest(),
                'quantize_seconds': qsec,
                'train': split_stats(xtrain, w0, wq, device, {'all': slice(None), 'qkv_rows': slice(0, 8192), 'gate_rows': slice(8192, 12288)}),
                'validation': split_stats(xval, w0, wq, device, {'all': slice(None), 'qkv_rows': slice(0, 8192), 'gate_rows': slice(8192, 12288)}),
            }
            ld['variants'][qname] = item
            if qname == 'q3_K':
                for high_n in (2048, 4096):
                    for mode, rows in [('energytier', energy_order[:high_n]), ('randtier', rand_rows[:high_n])]:
                        wt = wq.copy()
                        wt[rows] = w0[rows]
                        q4_row = meta['stored_bytes'] // w0.shape[0]
                        q3_row = raw.nbytes // w0.shape[0]
                        bytes_t = high_n * q4_row + (w0.shape[0] - high_n) * q3_row
                        key = f'q3_K_{mode}{high_n}'
                        ld['variants'][key] = {
                            'type': key,
                            'bytes_per_layer': int(bytes_t),
                            'row_bytes_effective': float(bytes_t / w0.shape[0]),
                            'high_rows_basis': 'train output mean-square energy' if mode == 'energytier' else 'fixed random control',
                            'train': split_stats(xtrain, w0, wt, device, {'all': slice(None), 'qkv_rows': slice(0, 8192), 'gate_rows': slice(8192, 12288)}),
                            'validation': split_stats(xval, w0, wt, device, {'all': slice(None), 'qkv_rows': slice(0, 8192), 'gate_rows': slice(8192, 12288)}),
                        }
        result['layers'][str(layer)] = ld
        print('done layer', layer, flush=True)
    result['scan_impact'] = {
        'layers_measured': layers,
        'production_qkv_gate_total_bytes_30_layers': 424673280,
        'q3_uniform_estimated_total_bytes_30_layers': int((880 * 12288) * 30),
        'q3_uniform_estimated_scan_reduction_bytes_per_token': int(424673280 - (880 * 12288) * 30),
        'note': 'row_bytes use exact ggml K layout for width 2048; selected-layer screen is extrapolated arithmetically to 30 recurrent layers, not measured downstream',
    }
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(args.out, flush=True)


if __name__ == '__main__':
    main()
