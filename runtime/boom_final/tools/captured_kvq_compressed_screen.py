#!/usr/bin/env python3
"""Compressed-retrieval attention screen over real runtime-captured Q/K/V tensors.

The input capture is real executor output, but its quality meaning still depends on
the checkpoint that produced it. Synthetic/random checkpoints must be labelled as
mechanism evidence only, never teacher/BF16 quality evidence.
"""
import argparse
import hashlib
import json
import os
import resource
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCHEMA = 'qwen4boom.captured-kvq-compressed-screen.v1'


def qcap_records(path):
    data = Path(path).read_bytes()
    out = []
    off = 0
    while off < len(data):
        if data[off:off + 8] != b'QCAP0001':
            raise ValueError(f'bad qcap magic in {path} at {off}')
        name_len, elem_type, ndim, flags = struct.unpack_from('<4I', data, off + 8)
        ne = struct.unpack_from('<4q', data, off + 24)
        nb = struct.unpack_from('<4q', data, off + 56)
        payload_bytes = struct.unpack_from('<Q', data, off + 88)[0]
        name = data[off + 96:off + 96 + name_len].decode()
        payload_off = off + 96 + name_len
        arr = np.frombuffer(data[payload_off:payload_off + payload_bytes], dtype=np.float32)
        out.append({'name': name, 'ne': ne, 'nb': nb, 'flags': flags, 'elem_type': elem_type, 'payload': arr.copy()})
        off = payload_off + payload_bytes
    if off != len(data):
        raise ValueError(f'qcap trailing bytes in {path}')
    return out


def largest_tensor(records, want):
    candidates = []
    for rec in records:
        n0, n1, n2, n3 = rec['ne']
        if n3 != 1 or n0 <= 0 or n1 <= 0 or n2 <= 1:
            continue
        arr = rec['payload'].reshape((n2, n1, n0))
        candidates.append(arr)
    if not candidates:
        raise ValueError(f'no multi-token capture record for {want}')
    arr = np.concatenate(candidates, axis=0)
    return np.ascontiguousarray(arr.astype(np.float32, copy=False))


def export_capture(args):
    cap = Path(args.capture_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for prefix, key in [('qsa_qcur', 'q'), ('qsa_kcur', 'k'), ('qsa_vcur', 'v')]:
        matches = sorted(cap.glob(prefix + '-*.qcap')) + sorted(cap.glob(prefix + '.qcap'))
        if not matches:
            raise ValueError(f'missing capture for {prefix}')
        records = []
        for path in matches:
            records.extend(qcap_records(path))
        tensors[key] = largest_tensor(records, prefix)
    q, k, v = tensors['q'], tensors['k'], tensors['v']
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f'q/k/v shape mismatch: {q.shape} {k.shape} {v.shape}')
    nt, nh, dim = q.shape
    block_size = args.block_size
    nblocks = nt//block_size
    if nblocks <= 0:
        raise ValueError('capture too short for complete blocks')

    keys16 = np.memmap(out/'keys.f16', dtype=np.float16, mode='w+', shape=(nt, nh, dim))
    vals16 = np.memmap(out/'values.f16', dtype=np.float16, mode='w+', shape=(nt, nh, dim))
    queries32 = np.memmap(out/'queries.f32', dtype=np.float32, mode='w+', shape=(nt, nh, dim))
    cent16 = np.memmap(out/'centroids.f16', dtype=np.float16, mode='w+', shape=(nblocks, nh, dim))
    cent32 = np.memmap(out/'centroids.f32', dtype=np.float32, mode='w+', shape=(nblocks, nh, dim))
    topn = args.topnorm_representatives
    topkeys = np.memmap(out/'topnorm_keys.f16', dtype=np.float16, mode='w+', shape=(nblocks, nh, topn, dim))
    toppos = np.memmap(out/'topnorm_positions.i32', dtype=np.int32, mode='w+', shape=(nblocks, nh, topn))

    keys16[:] = k.astype(np.float16)
    vals16[:] = v.astype(np.float16)
    queries32[:] = q
    for b in range(nblocks):
        sl = slice(b*block_size, (b + 1)*block_size)
        kb = k[sl].astype(np.float32)
        cent = kb.mean(axis=0)
        cent16[b] = cent.astype(np.float16)
        cent32[b] = cent.astype(np.float32)
        for h in range(nh):
            norms = np.linalg.norm(kb[:, h, :], axis=1)
            count = min(topn, block_size)
            ids = np.argpartition(-norms, count - 1)[:count]
            ids = ids[np.argsort(ids)]
            topkeys[b, h, :count] = kb[ids, h, :].astype(np.float16)
            toppos[b, h, :count] = (b*block_size + ids).astype(np.int32)
            if count < topn:
                topkeys[b, h, count:] = 0
                toppos[b, h, count:] = -1
    for arr in (keys16, vals16, queries32, cent16, cent32, topkeys, toppos):
        arr.flush()

    meta = {
        'schema': SCHEMA + '.dataset',
        'length': nt,
        'heads': nh,
        'dim': dim,
        'block_size': block_size,
        'complete_blocks': nblocks,
        'topnorm_representatives': topn,
        'capture_files': sorted(p.name for p in cap.glob('*.qcap')),
        'source_payload': 'qcap fp32 conversion of runtime graph tensors; keys/values exported as f16 screening arrays',
        'checkpoint_label': args.checkpoint_label,
    }
    (out/'dataset.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': 'PASS_EXPORT', 'output_dir': str(out), 'shape': [nt, nh, dim], 'complete_blocks': nblocks}, sort_keys=True))
    return 0


def read_status_memory():
    out = {'vm_rss_bytes': 0, 'rss_anon_bytes': 0, 'rss_file_bytes': 0, 'rss_shmem_bytes': 0}
    try:
        for line in open('/proc/self/status'):
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                kb = int(parts[1])*1024
            except ValueError:
                continue
            if parts[0] == 'VmRSS:':
                out['vm_rss_bytes'] = kb
            elif parts[0] == 'RssAnon:':
                out['rss_anon_bytes'] = kb
            elif parts[0] == 'RssFile:':
                out['rss_file_bytes'] = kb
            elif parts[0] == 'RssShmem:':
                out['rss_shmem_bytes'] = kb
    except FileNotFoundError:
        pass
    return out


def peak_rss_bytes():
    try:
        for line in open('/proc/self/status'):
            if line.startswith('VmHWM:'):
                return int(line.split()[1])*1024
    except FileNotFoundError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def attention_exact(keys, values, query, positions):
    dim = query.shape[0]
    scale = 1.0/np.sqrt(float(dim))
    k = np.asarray(keys[positions], dtype=np.float32)
    v = np.asarray(values[positions], dtype=np.float64)
    logits = (k @ query.astype(np.float32))*scale
    mx = float(np.max(logits))
    w = np.exp(logits.astype(np.float64) - mx)
    den = float(np.sum(w))
    if not np.isfinite(den) or den <= 0:
        raise ValueError('invalid attention denominator')
    return (w @ v)/den, mx, den, w


def choose_blocks(scores, ncomplete, top_blocks, tail_blocks):
    if ncomplete <= 0:
        return np.array([], dtype=np.int64)
    count = min(int(top_blocks), int(ncomplete))
    if count == ncomplete:
        chosen = np.arange(ncomplete, dtype=np.int64)
    else:
        part = np.argpartition(-scores, count - 1)[:count]
        chosen = part[np.argsort(-scores[part])]
    if tail_blocks:
        tail = np.arange(max(0, ncomplete - tail_blocks), ncomplete, dtype=np.int64)
        chosen = np.union1d(chosen, tail)
    return np.sort(chosen)


def child_run(args):
    data = Path(args.data)
    meta = json.loads((data/'dataset.json').read_text())
    nt, nh, dim, bs = meta['length'], meta['heads'], meta['dim'], meta['block_size']
    keys = np.memmap(data/'keys.f16', dtype=np.float16, mode='r', shape=(nt, nh, dim))
    vals = np.memmap(data/'values.f16', dtype=np.float16, mode='r', shape=(nt, nh, dim))
    queries = np.memmap(data/'queries.f32', dtype=np.float32, mode='r', shape=(nt, nh, dim))
    t = args.position
    h = args.head
    if t < 0 or t >= nt or h < 0 or h >= nh:
        raise ValueError('query outside capture')
    q = np.array(queries[t, h], dtype=np.float32)
    causal = np.arange(t + 1, dtype=np.int64)
    before = read_status_memory()
    start_time = time.perf_counter()

    if args.method == 'full_exact':
        out, mx, den, weights = attention_exact(keys[:, h, :], vals[:, h, :], q, causal)
        selected = []
        logical_read = int((t + 1)*dim*2*2)
        index_read = 0
    else:
        ncomplete = (t + 1)//bs
        dtype = np.float16 if args.centroid_dtype == 'f16' else np.float32
        if args.method.startswith('centroid'):
            cname = 'centroids.f16' if dtype == np.float16 else 'centroids.f32'
            cent = np.memmap(data/cname, dtype=dtype, mode='r', shape=(meta['complete_blocks'], nh, dim))
            scores = np.asarray(cent[:ncomplete, h, :], dtype=np.float32) @ q if ncomplete else np.array([], dtype=np.float32)
            index_read = int(ncomplete*dim*(2 if dtype == np.float16 else 4))
        elif args.method.startswith('topnorm'):
            topn = meta['topnorm_representatives']
            rep = np.memmap(data/'topnorm_keys.f16', dtype=np.float16, mode='r', shape=(meta['complete_blocks'], nh, topn, dim))
            scores = np.max(np.asarray(rep[:ncomplete, h], dtype=np.float32) @ q, axis=1) if ncomplete else np.array([], dtype=np.float32)
            index_read = int(ncomplete*topn*dim*2)
        else:
            raise ValueError('unknown method')
        chosen = choose_blocks(scores, ncomplete, args.child_top_blocks, args.tail_blocks)
        positions = []
        for b in chosen:
            positions.extend(range(int(b)*bs, (int(b) + 1)*bs))
        tail_start = ncomplete*bs
        positions.extend(range(tail_start, t + 1))
        positions = np.array(sorted(set(positions)), dtype=np.int64)
        if len(positions) == 0:
            raise ValueError('empty compressed positions')
        out, _, _, _ = attention_exact(keys[:, h, :], vals[:, h, :], q, positions)
        mx = args.full_max
        den = args.full_denominator
        selected = [int(x) for x in chosen]
        logical_read = int(index_read + len(positions)*dim*2*2)

    # exact mass accounting uses the previously measured full-control denominator, not an oracle quality score
    scale = 1.0/np.sqrt(float(dim))
    all_logits = (np.asarray(keys[:t + 1, h, :], dtype=np.float32) @ q)*scale
    exact_weights = np.exp(all_logits.astype(np.float64) - float(mx))/float(den)
    mass_selected = 1.0
    top_pos = int(np.argmax(exact_weights))
    top_exact_mass = float(exact_weights[top_pos])
    top_mass_captured = top_exact_mass
    entropy = float(-np.sum(exact_weights*np.log(np.maximum(exact_weights, 1e-300))))
    if args.method != 'full_exact':
        pos_set = set(int(x) for x in positions)
        mass_selected = float(sum(exact_weights[i] for i in pos_set))
        top_mass_captured = top_exact_mass if top_pos in pos_set else 0.0

    wall = time.perf_counter() - start_time
    after = read_status_memory()
    result = {
        'method': args.method,
        'centroid_dtype': args.centroid_dtype if args.method != 'full_exact' else 'exact',
        'top_blocks': args.child_top_blocks,
        'tail_blocks': args.tail_blocks,
        'position': t,
        'head': h,
        'selected_blocks': selected,
        'output': [float(x) for x in out],
        'output_sha256': hashlib.sha256(np.asarray(out, dtype=np.float64).tobytes()).hexdigest(),
        'full_max_logit': float(mx),
        'full_denominator': float(den),
        'exact_softmax_mass_captured': float(mass_selected),
        'top_exact_attention_position': top_pos,
        'top_exact_attention_mass': top_exact_mass,
        'top_exact_attention_mass_captured': float(top_mass_captured),
        'attention_entropy_nats': entropy,
        'complete_blocks_before_query': int((t + 1)//bs),
        'logical_read_bytes': int(logical_read),
        'wall_seconds': wall,
        'memory_before': before,
        'memory_after': after,
        'peak_rss_bytes': peak_rss_bytes(),
    }
    print(json.dumps(result, sort_keys=True))
    return 0


def run_child(script, data, position, head, method, dtype, top_blocks, tail_blocks, ref=None):
    cmd = [sys.executable, str(script), '--child', '--data', str(data), '--position', str(position), '--head', str(head),
           '--method', method, '--centroid-dtype', dtype, '--child-top-blocks', str(top_blocks), '--tail-blocks', str(tail_blocks)]
    if ref:
        cmd += ['--full-max', str(ref['full_max_logit']), '--full-denominator', str(ref['full_denominator'])]
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    if proc.returncode != 0:
        return {'error': proc.stderr[-1200:], 'returncode': proc.returncode, 'method': method, 'position': position, 'head': head}
    return json.loads(proc.stdout)


def parent_run(args):
    data = Path(args.data)
    meta = json.loads((data/'dataset.json').read_text())
    nt, nh = meta['length'], meta['heads']
    positions = sorted(set(min(nt - 1, max(0, int(x))) for x in args.positions))
    if not positions:
        positions = sorted(set([nt//4, nt//2, (3*nt)//4, nt - 2]))
    script = Path(__file__).resolve()

    full_refs = {}
    errors = []
    def one_full(job):
        pos, head = job
        row = run_child(script, data, pos, head, 'full_exact', 'f32', 0, 0)
        row['position'] = pos; row['head'] = head
        return row
    full_jobs = [(p, h) for p in positions for h in range(nh)]
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(one_full, j) for j in full_jobs]):
            row = fut.result()
            if 'error' in row:
                errors.append(row)
            else:
                full_refs[(row['position'], row['head'])] = row

    specs = []
    for dtype in ('f16', 'f32'):
        for top in args.top_blocks:
            specs.append((f'centroid_{dtype}_top{top}_tail{args.tail_blocks}', dtype, top))
    for top in args.top_blocks:
        specs.append((f'topnorm_f16_top{top}_tail{args.tail_blocks}', 'f16', top))

    rows = []
    def one_comp(job):
        pos, head, method, dtype, top = job
        ref = full_refs.get((pos, head))
        if ref is None:
            return {'error': 'missing full reference', 'position': pos, 'head': head, 'method': method}
        row = run_child(script, data, pos, head, method, dtype, top, args.tail_blocks, ref)
        row['position'] = pos; row['head'] = head
        return row
    comp_jobs = [(p, h, m, d, top) for p in positions for h in range(nh) for m, d, top in specs]
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(one_comp, j) for j in comp_jobs]):
            row = fut.result()
            if 'error' in row:
                errors.append(row)
            else:
                rows.append(row)

    comparisons = []
    for row in rows:
        ref = full_refs[(row['position'], row['head'])]
        out = np.array(row['output'], dtype=np.float64)
        rout = np.array(ref['output'], dtype=np.float64)
        denom = np.linalg.norm(out)*np.linalg.norm(rout)
        cosine = float((out @ rout)/denom) if denom else 0.0
        comparisons.append({
            'position': row['position'], 'head': row['head'], 'method': row['method'], 'centroid_dtype': row['centroid_dtype'],
            'top_blocks': row['top_blocks'], 'tail_blocks': row['tail_blocks'],
            'attention_entropy_nats': row['attention_entropy_nats'],
            'exact_softmax_mass_captured': row['exact_softmax_mass_captured'],
            'top_exact_attention_mass': row['top_exact_attention_mass'],
            'top_exact_attention_mass_captured': row['top_exact_attention_mass_captured'],
            'output_cosine_vs_full': cosine,
            'output_max_abs_error_vs_full': float(np.max(np.abs(out - rout))),
            'coverage_is_exact_control': bool(args.tail_blocks + row['top_blocks'] >= row['complete_blocks_before_query']),
            'complete_blocks_before_query': row['complete_blocks_before_query'],
            'logical_read_bytes': row['logical_read_bytes'],
            'full_logical_read_bytes': ref['logical_read_bytes'],
            'logical_read_ratio': row['logical_read_bytes']/ref['logical_read_bytes'],
            'query_rss_delta_bytes': row['memory_after']['vm_rss_bytes'] - row['memory_before']['vm_rss_bytes'],
            'query_file_backed_rss_delta_bytes': row['memory_after']['rss_file_bytes'] - row['memory_before']['rss_file_bytes'],
            'query_file_backed_rss_bytes': row['memory_after']['rss_file_bytes'],
            'query_anonymous_rss_bytes': row['memory_after']['rss_anon_bytes'],
            'query_peak_rss_bytes': row['peak_rss_bytes'],
            'full_peak_rss_bytes': ref['peak_rss_bytes'],
            'wall_seconds': row['wall_seconds'],
            'full_wall_seconds': ref['wall_seconds'],
        })

    grouped = {}
    for row in comparisons:
        grouped.setdefault((row['method'], row['centroid_dtype'], row['top_blocks']), []).append(row)
    aggregates = []
    for (method, dtype, top), vals in sorted(grouped.items()):
        def mean(name):
            return float(np.mean([r[name] for r in vals]))
        diffuse = [r for r in vals if r['top_exact_attention_mass'] < 0.01]
        concentrated = [r for r in vals if r['top_exact_attention_mass'] >= 0.05]
        nontrivial = [r for r in vals if not r['coverage_is_exact_control']]
        aggregates.append({
            'method': method, 'centroid_dtype': dtype, 'top_blocks': top, 'cases': len(vals),
            'exact_softmax_mass_captured_mean': mean('exact_softmax_mass_captured'),
            'top_exact_attention_mass_captured_mean': mean('top_exact_attention_mass_captured'),
            'output_cosine_vs_full_mean': mean('output_cosine_vs_full'),
            'output_max_abs_error_vs_full_mean': mean('output_max_abs_error_vs_full'),
            'logical_read_ratio_mean': mean('logical_read_ratio'),
            'query_rss_delta_bytes_mean': mean('query_rss_delta_bytes'),
            'query_file_backed_rss_delta_bytes_mean': mean('query_file_backed_rss_delta_bytes'),
            'query_peak_rss_bytes_max': max(r['query_peak_rss_bytes'] for r in vals),
            'full_peak_rss_bytes_max': max(r['full_peak_rss_bytes'] for r in vals),
            'wall_seconds_mean': mean('wall_seconds'),
            'full_wall_seconds_mean': mean('full_wall_seconds'),
            'diffuse_topmass_lt_0p01_cases': len(diffuse),
            'diffuse_output_cosine_mean': float(np.mean([r['output_cosine_vs_full'] for r in diffuse])) if diffuse else None,
            'concentrated_topmass_ge_0p05_cases': len(concentrated),
            'concentrated_output_cosine_mean': float(np.mean([r['output_cosine_vs_full'] for r in concentrated])) if concentrated else None,
            'trivial_full_coverage_cases': len(vals) - len(nontrivial),
            'nontrivial_cases': len(nontrivial),
            'nontrivial_output_cosine_mean': float(np.mean([r['output_cosine_vs_full'] for r in nontrivial])) if nontrivial else None,
            'nontrivial_exact_softmax_mass_captured_mean': float(np.mean([r['exact_softmax_mass_captured'] for r in nontrivial])) if nontrivial else None,
        })

    position_aggregates = []
    pos_grouped = {}
    for row in comparisons:
        pos_grouped.setdefault((row['method'], row['centroid_dtype'], row['top_blocks'], row['position']), []).append(row)
    for (method, dtype, top, pos), vals in sorted(pos_grouped.items()):
        position_aggregates.append({
            'method': method, 'centroid_dtype': dtype, 'top_blocks': top, 'position': pos, 'cases': len(vals),
            'output_cosine_vs_full_mean': float(np.mean([r['output_cosine_vs_full'] for r in vals])),
            'exact_softmax_mass_captured_mean': float(np.mean([r['exact_softmax_mass_captured'] for r in vals])),
            'logical_read_ratio_mean': float(np.mean([r['logical_read_ratio'] for r in vals])),
            'coverage_is_exact_control': bool(vals[0]['coverage_is_exact_control']),
        })

    exact_kv_f16 = int(nt*nh*meta['dim']*2*2)
    cent_f16 = int(meta['complete_blocks']*nh*meta['dim']*2)
    cent_f32 = int(meta['complete_blocks']*nh*meta['dim']*4)
    topnorm = int(meta['complete_blocks']*nh*meta['topnorm_representatives']*meta['dim']*2 + meta['complete_blocks']*nh*meta['topnorm_representatives']*4)
    doc = {
        'schema': SCHEMA,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'PASS_CAPTURED_OPERATOR_CONTROL_NOT_MODEL_QUALITY' if not errors else 'FAIL',
        'checkpoint_label': meta.get('checkpoint_label', 'unknown'),
        'boundary': 'operator-level compressed-retrieval screen over runtime-captured tensors; compressed output is approximate unless selected positions match full attention; no downstream task/BF16 teacher quality claim',
        'dataset': meta,
        'derived_state_bytes': {
            'exact_kv_f16': exact_kv_f16,
            'exact_kv_per_token': int(nh*meta['dim']*2*2),
            'centroid_f16_total': cent_f16,
            'centroid_f32_total': cent_f32,
            'topnorm_f16_total': topnorm,
            'centroid_f16_per_token_amortized': cent_f16/nt,
            'centroid_f32_per_token_amortized': cent_f32/nt,
            'topnorm_f16_per_token_amortized': topnorm/nt,
        },
        'full_attention_control_rows': list(full_refs.values()),
        'compressed_rows': rows,
        'comparisons': comparisons,
        'aggregates': aggregates,
        'position_aggregates': position_aggregates,
        'errors': errors,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'rows': len(rows), 'errors': len(errors), 'output': str(out), 'output_sha256': hashlib.sha256((json.dumps(doc, indent=2, sort_keys=True) + '\n').encode()).hexdigest()}, sort_keys=True))
    return 1 if errors else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', action='store_true')
    ap.add_argument('--capture-dir', default='')
    ap.add_argument('--output-dir', default='')
    ap.add_argument('--checkpoint-label', default='unknown')
    ap.add_argument('--child', action='store_true')
    ap.add_argument('--data', default='')
    ap.add_argument('--position', type=int, default=0)
    ap.add_argument('--head', type=int, default=0)
    ap.add_argument('--method', default='full_exact')
    ap.add_argument('--centroid-dtype', default='f16')
    ap.add_argument('--child-top-blocks', type=int, default=0)
    ap.add_argument('--tail-blocks', type=int, default=2)
    ap.add_argument('--full-max', type=float, default=0.0)
    ap.add_argument('--full-denominator', type=float, default=1.0)
    ap.add_argument('--output', default='')
    ap.add_argument('--positions', type=int, nargs='*', default=[])
    ap.add_argument('--top-blocks', type=int, nargs='+', default=[4, 8])
    ap.add_argument('--block-size', type=int, default=32)
    ap.add_argument('--topnorm-representatives', type=int, default=4)
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args()
    if args.child:
        return child_run(args)
    if args.export:
        return export_capture(args)
    if not args.output:
        raise SystemExit('--output is required')
    return parent_run(args)


if __name__ == '__main__':
    raise SystemExit(main())
