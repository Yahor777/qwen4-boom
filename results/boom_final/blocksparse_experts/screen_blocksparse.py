#!/usr/bin/env python3
"""Pilot screen for block-structured sparse expert matrices on layer-10 captures.

This is a local functional sensitivity screen, not runtime evidence.  It uses
real q3_K expert weights dequantized with gguf-py and the compact routed-input
capture extracted from the integration branch.
"""
import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.constants import GGMLQuantizationType
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize

MODEL = '/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf'
CAPTURE = '/home/ubuntu/boom-speed-artifacts/blocksparse/layer10_expert_compact_capture.npz'
OUTDIR = Path(__file__).resolve().parent
EXPERT_BYTES_DENSE = 1351680
Q3_EFFECTIVE_BITS = 880 * 8 / 2048


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def silu(x):
    return x / (1.0 + np.exp(-x))


def forward(x, gu, down, masks=None):
    g = gu[:512]
    u = gu[512:]
    d = down
    if masks is not None:
        mg, mu, md = masks
        g = g * mg
        u = u * mu
        d = d * md
    pg = x @ g.T
    pu = x @ u.T
    h = silu(pg) * pu
    return h @ d.T


def tile_importance(x, w, b):
    # x: rows x input, w: output x input, square tiles b x b.
    xb = x.reshape(x.shape[0], x.shape[1] // b, b)
    wb = w.reshape(w.shape[0] // b, b, w.shape[1] // b, b)
    p = np.einsum('nib,okib->noik', xb, wb, optimize=True)
    return np.einsum('noik->oi', p * p, optimize=True)


def masks_from_importance(imps, shapes, b, retain_frac):
    masks = []
    keep_counts = []
    for imp, shape in zip(imps, shapes):
        ob = shape[0] // b
        ib = shape[1] // b
        nt = ob * ib
        nk = max(1, int(round(nt * retain_frac)))
        flat = np.argsort(imp.reshape(-1))[::-1][:nk]
        keep = np.zeros(nt, dtype=bool)
        keep[flat] = True
        keep = keep.reshape(ob, ib)
        mask = np.kron(keep, np.ones((b, b), dtype=np.float32)).astype(np.float32, copy=False)
        masks.append(mask)
        keep_counts.append(int(keep.sum()))
    return masks, keep_counts


def random_masks(shapes, b, keep_counts, rng):
    masks = []
    for imp_shape, shape, nk in zip([None] * len(shapes), shapes, keep_counts):
        ob = shape[0] // b
        ib = shape[1] // b
        nt = ob * ib
        flat = rng.choice(nt, size=nk, replace=False)
        keep = np.zeros(nt, dtype=bool)
        keep[flat] = True
        keep = keep.reshape(ob, ib)
        mask = np.kron(keep, np.ones((b, b), dtype=np.float32)).astype(np.float32, copy=False)
        masks.append(mask)
    return masks


def width_masks(x, h, gu, down, retain_frac, block=None):
    # Previous failed width-style control: retain intermediate channels, either
    # arbitrary aggregate importance or contiguous hardware-aligned blocks.
    gnorm = np.linalg.norm(gu[:512], axis=1)
    unorm = np.linalg.norm(gu[512:], axis=1)
    dnorm = np.linalg.norm(down, axis=0)
    hmag = np.mean(np.abs(h), axis=0) if len(h) else np.ones(512, dtype=np.float32)
    score = hmag * dnorm * (gnorm + unorm)
    if block is None:
        nk = max(1, int(round(512 * retain_frac)))
        keep_ch = np.zeros(512, dtype=bool)
        keep_ch[np.argsort(score)[::-1][:nk]] = True
    else:
        nb = 512 // block
        nk = max(1, int(round(nb * retain_frac)))
        bs = score.reshape(nb, block).sum(axis=1)
        keepb = np.zeros(nb, dtype=bool)
        keepb[np.argsort(bs)[::-1][:nk]] = True
        keep_ch = np.repeat(keepb, block)
    mg = np.tile(keep_ch[:, None], (1, gu.shape[1])).astype(np.float32)
    mu = mg.copy()
    md = np.tile(keep_ch[None, :], (down.shape[0], 1)).astype(np.float32)
    return [mg, mu, md]


def relerr(a, b):
    den = np.linalg.norm(b, axis=1)
    den = np.maximum(den, 1e-12)
    return np.linalg.norm(a - b, axis=1) / den


def packed_bytes(total_tiles, kept_tiles, b):
    values = b * b
    ideal_payload = int(math.ceil(kept_tiles * values * Q3_EFFECTIVE_BITS / 8.0))
    bitmap = int(math.ceil(total_tiles / 8.0))
    u16_index = kept_tiles * 2
    index_bytes = min(bitmap, u16_index)
    header = 64
    optimistic = ideal_payload + index_bytes + header
    raw3 = int(math.ceil(values * 3 / 8.0))
    rec4 = ((raw3 + 4 + 3) // 4) * 4
    rec32 = ((raw3 + 4 + 31) // 32) * 32
    conservative_align4 = kept_tiles * rec4 + index_bytes + header
    conservative_align32 = kept_tiles * rec32 + index_bytes + header
    return {
        'tile_values': values,
        'total_tiles_per_expert': total_tiles,
        'kept_tiles_per_expert': kept_tiles,
        'index_bytes': index_bytes,
        'header_bytes': header,
        'optimistic_q3equiv_exact_bytes': optimistic,
        'concrete_3bit_fp32scale_align4_exact_bytes': conservative_align4,
        'concrete_3bit_fp32scale_align32_exact_bytes': conservative_align32,
        'optimistic_ratio_vs_q3dense': optimistic / EXPERT_BYTES_DENSE,
        'concrete_3bit_fp32scale_align4_ratio_vs_q3dense': conservative_align4 / EXPERT_BYTES_DENSE,
        'concrete_3bit_fp32scale_align32_ratio_vs_q3dense': conservative_align32 / EXPERT_BYTES_DENSE,
    }


def sample_resources():
    out = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'cpu_count': os.cpu_count(),
        'loadavg': list(os.getloadavg()),
        'ru_maxrss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
    }
    try:
        with open('/proc/meminfo') as f:
            mem = {}
            for line in f:
                k, v = line.split(':', 1)
                mem[k] = int(v.strip().split()[0]) * 1024
        out['ram_total_bytes'] = mem.get('MemTotal')
        out['ram_available_bytes'] = mem.get('MemAvailable')
    except Exception:
        pass
    try:
        st = os.statvfs('/home/ubuntu')
        out['disk_total_bytes'] = st.f_blocks * st.f_frsize
        out['disk_free_bytes'] = st.f_bavail * st.f_frsize
    except Exception:
        pass
    try:
        smi = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu', '--format=csv,noheader'], text=True, timeout=5).strip()
        out['gpu'] = smi
    except Exception as e:
        out['gpu'] = 'unavailable: ' + repr(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-experts', type=int, default=16)
    ap.add_argument('--random-seeds', type=int, default=1)
    ap.add_argument('--retentions', default='0.75,0.5,0.25,0.125,0.03125')
    args = ap.parse_args()

    t0 = time.time()
    z = np.load(CAPTURE, allow_pickle=True)
    x_all = z['hidden_inputs_to_routed_experts_f16'].astype(np.float32)
    ids_all = z['captured_top8_ids'].astype(np.int32)
    probs_all = z['recomputed_top8_probs_normalized_f16'].astype(np.float32)
    seq = z['sequence_id'].astype(np.int32)
    train_row = seq <= 2
    test_row = seq >= 3

    train_counts = Counter(map(int, ids_all[train_row].ravel()))
    test_counts = Counter(map(int, ids_all[test_row].ravel()))
    candidates = [e for e, n in train_counts.most_common() if n >= 3 and test_counts.get(e, 0) >= 1]
    experts = candidates[:args.max_experts]

    reader = GGUFReader(MODEL)
    tg = next(x for x in reader.tensors if x.name == 'blk.10.ffn_gate_up_exps.weight')
    td = next(x for x in reader.tensors if x.name == 'blk.10.ffn_down_exps.weight')

    # Aggregate slots per expert for all rows in compact capture.
    slots = defaultdict(list)
    for i in range(ids_all.shape[0]):
        for k in range(8):
            slots[int(ids_all[i, k])].append((i, k))

    retentions = [float(x) for x in args.retentions.split(',')]
    blocks = [16, 32, 64]
    rng = np.random.default_rng(20261212)
    results = []
    expert_summaries = []
    skipped = []

    for e in experts:
        ent = slots[e]
        tr_idx = [(i, k) for i, k in ent if train_row[i]]
        te_idx = [(i, k) for i, k in ent if test_row[i]]
        if len(tr_idx) < 3 or not te_idx:
            skipped.append({'expert': e, 'train_slots': len(tr_idx), 'test_slots': len(te_idx)})
            continue
        xtr = np.stack([x_all[i] for i, k in tr_idx])
        xte = np.stack([x_all[i] for i, k in te_idx])
        wte = np.array([probs_all[i, k] for i, k in te_idx], dtype=np.float32)

        texpert0 = time.time()
        gu = dequantize(np.asarray(tg.data[e]), GGMLQuantizationType.Q3_K)
        down = dequantize(np.asarray(td.data[e]), GGMLQuantizationType.Q3_K)
        print(f"expert {e} dequant {time.time()-texpert0:.3f}s train={len(tr_idx)} test={len(te_idx)}", flush=True)
        g = gu[:512]
        u = gu[512:]
        shapes = [g.shape, u.shape, down.shape]

        yref_tr = forward(xtr, gu, down)
        yref_te = forward(xte, gu, down)
        htr = silu(xtr @ g.T) * (xtr @ u.T)
        hte = silu(xte @ g.T) * (xte @ u.T)
        refnorm = float(np.mean(np.linalg.norm(yref_te, axis=1)))

        expert_summaries.append({
            'expert': e,
            'train_slots': len(tr_idx),
            'test_slots': len(te_idx),
            'heldout_domains': sorted(set(map(str, z['domain'][[i for i, k in te_idx]]))),
            'reference_output_norm_mean': refnorm,
        })

        for b in blocks:
            ntile_mat = (512 // b) * (2048 // b)
            total_tiles = 3 * ntile_mat
            timp0 = time.time()
            imps_train = [tile_importance(xtr, g, b), tile_importance(xtr, u, b), tile_importance(htr, down, b)]
            imps_test_oracle = [tile_importance(xte, g, b), tile_importance(xte, u, b), tile_importance(hte, down, b)]
            print(f"expert {e} block {b} importance {time.time()-timp0:.3f}s", flush=True)
            for r in retentions:
                variants = {}
                m, kc = masks_from_importance(imps_train, shapes, b, r)
                variants['train_sensitivity'] = (m, kc)
                mo, kco = masks_from_importance(imps_test_oracle, shapes, b, r)
                variants['test_oracle_sensitivity_optimistic'] = (mo, kco)
                random_errors = []
                for seed in range(args.random_seeds):
                    mr = random_masks(shapes, b, kc, np.random.default_rng(20261212 + seed))
                    yr = forward(xte, gu, down, mr)
                    random_errors.append(relerr(yr, yref_te))
                # Width controls are at approximately the same active-value fraction.
                mw = width_masks(xtr, htr, gu, down, r, block=None)
                yw = forward(xte, gu, down, mw)
                mwb = width_masks(xtr, htr, gu, down, r, block=b)
                ywb = forward(xte, gu, down, mwb)

                tr0 = time.time()
                row = {
                    'expert': e,
                    'block': b,
                    'retention_target': r,
                    'test_slots': len(te_idx),
                    'train_slots': len(tr_idx),
                }
                for name, (mm, kk) in variants.items():
                    ys = forward(xte, gu, down, mm)
                    er = relerr(ys, yref_te)
                    row[name + '_rel_mean'] = float(np.mean(er))
                    row[name + '_rel_weighted'] = float(np.sum(er * wte) / max(np.sum(wte), 1e-12))
                    row[name + '_rel_p90'] = float(np.quantile(er, 0.9))
                    row['kept_tile_counts'] = kk
                re_all = np.concatenate(random_errors)
                row['random_tile_rel_mean'] = float(np.mean(re_all))
                row['random_tile_rel_p90'] = float(np.quantile(re_all, 0.9))
                ew = relerr(yw, yref_te)
                ewb = relerr(ywb, yref_te)
                row['width_unstructured_rel_mean'] = float(np.mean(ew))
                row['width_contiguous_block_rel_mean'] = float(np.mean(ewb))
                row['width_unstructured_rel_weighted'] = float(np.sum(ew * wte) / max(np.sum(wte), 1e-12))
                row['width_contiguous_block_rel_weighted'] = float(np.sum(ewb * wte) / max(np.sum(wte), 1e-12))
                row['packed_bytes'] = packed_bytes(total_tiles, sum(kc), b)
                results.append(row)
                print(f"expert {e} block {b} retention {r} eval {time.time()-tr0:.3f}s", flush=True)

    # Aggregate across experts, weighting each expert equally and slot-weighted.
    aggregate = defaultdict(list)
    aggregate_weighted = defaultdict(list)
    for row in results:
        key = (row['block'], row['retention_target'])
        for field in ['train_sensitivity_rel_mean', 'test_oracle_sensitivity_optimistic_rel_mean', 'random_tile_rel_mean', 'width_unstructured_rel_mean', 'width_contiguous_block_rel_mean']:
            aggregate[(key, field)].append(row[field])
            aggregate_weighted[(key, field)].extend([row[field]] * row['test_slots'])

    agg_rows = []
    for b in blocks:
        for r in retentions:
            out = {'block': b, 'retention_target': r, 'experts': len(expert_summaries)}
            for field in ['train_sensitivity_rel_mean', 'test_oracle_sensitivity_optimistic_rel_mean', 'random_tile_rel_mean', 'width_unstructured_rel_mean', 'width_contiguous_block_rel_mean']:
                vals = aggregate[((b, r), field)]
                valsw = aggregate_weighted[((b, r), field)]
                out[field + '_expertmean'] = float(np.mean(vals)) if vals else None
                out[field + '_slotweighted_mean'] = float(np.mean(valsw)) if valsw else None
            # Byte rows are same structure for equal kept fractions except rounding.
            byte_rows = [row['packed_bytes'] for row in results if row['block'] == b and row['retention_target'] == r]
            if byte_rows:
                for field in byte_rows[0]:
                    vals = [br[field] for br in byte_rows]
                    out['packed_bytes_mean_' + field] = float(np.mean(vals))
            agg_rows.append(out)

    dense_controls = {
        'iq2_s_layer10_test_rel_mean_measured_gsq_rco': 0.32830909290159394,
        'iq2_xxs_layer10_test_rel_mean_measured_gsq_rco': 0.44347895586222524,
        'iq2_s_expert_bytes_ratio_vs_q3d6_dense': (85983232 / 256) * 3 / EXPERT_BYTES_DENSE,
        'iq2_xxs_expert_bytes_ratio_vs_q3d6_dense': (69206016 / 256) * 3 / EXPERT_BYTES_DENSE,
        'source': 'results/phase13/quant_lowbit/layer10_IQ2_{S,XXS}/QUANT_FUNCTIONAL.csv on PR65 branch',
        'note': 'Published controls are layer-wide measured functional errors; pilot rows are compact-capture local expert errors, so comparison is directional rather than exact downstream equivalence.',
    }

    artifact = {
        'schema': 'qwen4boom.blocksparse-expert-screen.v1',
        'status': 'PILOT_LOCAL_FUNCTIONAL_SCREEN_NOT_RUNTIME_PROOF',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_sec': time.time() - t0,
        'model': {'path': MODEL, 'sha256': '803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2', 'sha256_note': 'previously verified hash reused to avoid repeated 18GiB reads; file path unchanged'},
        'capture': {'path': CAPTURE, 'sha256': sha256_file(CAPTURE)},
        'script_sha256': sha256_file(__file__),
        'split': {'train_sequences': [0, 1, 2], 'heldout_sequences': [3, 4], 'train_domains': ['english', 'russian', 'python_code', 'math', 'other'], 'heldout_domains': ['json_tool', 'javascript', 'polish']},
        'method': {
            'weights': 'layer10 q3_K gate_up and down expert matrices dequantized with gguf-py; fused gate rows 0:512, up rows 512:1024 validated by orientation check cos=0.970 vs 0.875 swapped on first capture row',
            'mask_selection': 'first-order sensitivity sum((activation times tile weights)^2), same retention fraction independently in gate/up/down; test-oracle variant is an optimistic non-deployable upper diagnostic',
            'dense_reference': 'unmasked dequantized q3_K expert computation; sparse error is relative to that reference',
            'limitations': ['90 captured positions only', 'capture hidden tensors are f16 analysis copies, not bit-exact BF16 runtime tensors', 'few heldout slots per expert', 'no retraining/bias correction', 'local expert output error not full-model downstream quality', 'q3 dequantized reconstruction cos 0.970 vs native capture, not bitwise runtime reference', 'layer10 MoE capture is marked as a contaminated diagnostic control in its source manifest, so this is a pruning feasibility screen rather than final quality evidence'],
        },
        'strict_active_byte_context': {
            'routed_unique_bytes_per_scan_batch1': 432537600,
            'ideal_bytes_per_output_batch16_if_all_rows_accepted': 151139413.33333334,
            'strict_physical_read_budget_bytes_per_output': 1000000,
            'required_retention_batch1': 1000000 / 432537600,
            'required_retention_ideal_perfect_batch16': 1000000 / 151139413.33333334,
            'note': 'These thresholds ignore all dense/head/PLE traffic and assume perfect acceptance for batch16, so they are optimistic lower bounds.',
        },
        'packed_byte_model_note': 'optimistic_q3equiv uses the existing q3_K effective payload rate of 3.4375 bits/value plus a bitmap-or-u16 index and 64-byte expert header; it is a lower-bound accounting model because arbitrary tiles may need additional scale metadata. concrete_3bit_fp32scale records are exact byte counts for a hypothetical 3-bit plus one fp32-scale-per-tile format, but that format was not numerically validated and is not evidence that q3 values can be represented losslessly.',
        'dense_controls': dense_controls,
        'expert_summaries': expert_summaries,
        'skipped_experts': skipped,
        'aggregate': agg_rows,
        'rows': results,
        'cloud_resources': sample_resources(),
    }
    out = OUTDIR / 'blocksparse_screen_l10.json'
    out.write_text(json.dumps(artifact, indent=2, sort_keys=True))
    print(json.dumps({'out': str(out), 'results': len(results), 'experts': len(expert_summaries), 'elapsed_sec': artifact['elapsed_sec'], 'aggregate': agg_rows}, indent=2))


if __name__ == '__main__':
    main()
