#!/usr/bin/env python3
"""Bounded compressed-retrieval attention prototype with exact streaming full-attention controls.

This is an algorithm-level synthetic retrieval experiment. It does not use model
weights and must not be reported as exact BF16 attention or model quality proof.
"""
import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCHEMA = 'qwen4boom.compressed-retrieval-experiment.v1'


def read_status_memory():
    out = {'vm_rss_bytes': 0, 'rss_anon_bytes': 0, 'rss_file_bytes': 0, 'rss_shmem_bytes': 0}
    try:
        for line in open('/proc/self/status'):
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                kb = int(parts[1])
            except ValueError:
                continue
            if parts[0] == 'VmRSS:':
                out['vm_rss_bytes'] = kb*1024
            elif parts[0] == 'RssAnon:':
                out['rss_anon_bytes'] = kb*1024
            elif parts[0] == 'RssFile:':
                out['rss_file_bytes'] = kb*1024
            elif parts[0] == 'RssShmem:':
                out['rss_shmem_bytes'] = kb*1024
    except FileNotFoundError:
        pass
    return out


def peak_rss_bytes():
    # VmHWM is reset across exec, unlike getrusage ru_maxrss inherited through fork.
    try:
        for line in open('/proc/self/status'):
            if line.startswith('VmHWM:'):
                return int(line.split()[1])*1024
    except FileNotFoundError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024


def streaming_attention(keys, values, query, block_size, positions=None, full_max=None, full_denominator=None):
    """Streaming softmax attention; optionally restricted to selected positions."""
    dim = int(query.shape[0])
    if keys.ndim != 2 or values.ndim != 2 or keys.shape[0] != values.shape[0] or keys.shape[1] != dim or block_size <= 0:
        raise ValueError('invalid attention inputs')
    if positions is not None and len(positions) == 0:
        raise ValueError('empty selected positions')
    scale = 1.0/np.sqrt(float(dim))
    m = -np.inf
    denom = 0.0
    acc = np.zeros(values.shape[1], dtype=np.float64)
    mass_captured = 0.0

    if positions is None:
        ranges = range(0, keys.shape[0], block_size)
    else:
        ranges = positions
    for start in ranges:
        end = min(start + block_size, keys.shape[0])
        k = np.asarray(keys[start:end], dtype=np.float32)
        v = np.asarray(values[start:end], dtype=np.float64)
        logits = (k @ query.astype(np.float32))*scale
        bmax = float(np.max(logits))
        newm = max(float(m), bmax)
        corr = np.exp(m - newm) if np.isfinite(m) else 0.0
        weights = np.exp(logits.astype(np.float64) - newm)
        acc = acc*corr + weights @ v
        denom = denom*corr + float(np.sum(weights))
        m = newm
        if full_max is not None and full_denominator is not None:
            mass_captured += float(np.sum(np.exp(logits.astype(np.float64) - float(full_max))))/float(full_denominator)
    if denom <= 0.0 or not np.isfinite(denom):
        raise ValueError('attention denominator is invalid')
    return acc/denom, {'max_logit': float(m), 'denominator': float(denom), 'mass_captured': float(mass_captured)}


def write_dataset(path, length, dim, block_size, seed, needle_strength=8.0):
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    k = np.memmap(path/'keys.f16', dtype=np.float16, mode='w+', shape=(length, dim))
    v = np.memmap(path/'values.f16', dtype=np.float16, mode='w+', shape=(length, dim))
    centroid_count = (length + block_size - 1)//block_size
    cent32 = np.memmap(path/'centroids.f32', dtype=np.float32, mode='w+', shape=(centroid_count, dim))
    cent16 = np.memmap(path/'centroids.f16', dtype=np.float16, mode='w+', shape=(centroid_count, dim))
    topn = 4
    topnorm_keys = np.memmap(path/'topnorm_keys.f16', dtype=np.float16, mode='w+', shape=(centroid_count, topn, dim))
    topnorm_pos = np.memmap(path/'topnorm_positions.i32', dtype=np.int32, mode='w+', shape=(centroid_count, topn))
    for bi, start in enumerate(range(0, length, block_size)):
        end = min(start + block_size, length)
        kb = rng.standard_normal((end - start, dim), dtype=np.float32)
        kb /= np.linalg.norm(kb, axis=1, keepdims=True)
        vb = rng.standard_normal((end - start, dim), dtype=np.float32)
        k[start:end] = kb.astype(np.float16)
        v[start:end] = vb.astype(np.float16)
        c = np.mean(kb, axis=0)
        cent32[bi] = c
        cent16[bi] = c.astype(np.float16)
    queries = []
    for label, frac in [('early', 0.1), ('middle', 0.5), ('late', 0.9)]:
        q = rng.standard_normal(dim, dtype=np.float32)
        q /= np.linalg.norm(q)
        pos = min(length - 1, max(0, int(length*frac)))
        val = rng.standard_normal(dim, dtype=np.float32)
        needle_key = q*float(needle_strength) + rng.standard_normal(dim, dtype=np.float32)*0.01
        k[pos] = needle_key.astype(np.float16)
        v[pos] = val.astype(np.float16)
        queries.append({'label': label, 'position': pos, 'query': q, 'value': val})
    for q in queries:
        pos = q['position']
        bi = pos//block_size
        start = bi*block_size
        end = min(start + block_size, length)
        c = np.mean(np.asarray(k[start:end], dtype=np.float32), axis=0)
        cent32[bi] = c
        cent16[bi] = c.astype(np.float16)
    for bi, start in enumerate(range(0, length, block_size)):
        end = min(start + block_size, length)
        kb = np.asarray(k[start:end], dtype=np.float32)
        count = min(topn, end - start)
        ids = np.argpartition(-np.linalg.norm(kb, axis=1), count - 1)[:count]
        ids = ids[np.argsort(ids)]
        topnorm_keys[bi, :count] = kb[ids].astype(np.float16)
        topnorm_pos[bi, :count] = (start + ids).astype(np.int32)
        if count < topn:
            topnorm_keys[bi, count:] = 0
            topnorm_pos[bi, count:] = -1
    for arr in (k, v, cent32, cent16, topnorm_keys, topnorm_pos):
        arr.flush()
    meta = {'length': length, 'dim': dim, 'block_size': block_size, 'seed': seed, 'topnorm_representatives': 4, 'needle_strength': float(needle_strength),
            'needles': [{'label': q['label'], 'position': q['position']} for q in queries]}
    (path/'dataset.json').write_text(json.dumps(meta, indent=2) + '\n')
    (path/'queries.json').write_text(json.dumps([
        {'label': q['label'], 'position': q['position'], 'query': [float(x) for x in q['query']],
         'value': [float(x) for x in q['value']]} for q in queries
    ]) + '\n')
    return queries


def select_blocks(centroids, query, top_blocks, tail_blocks):
    if top_blocks <= 0 or tail_blocks < 0 or centroids.shape[0] == 0:
        raise ValueError('invalid block selection inputs')
    scores = centroids.astype(np.float32) @ query.astype(np.float32)
    count = min(int(top_blocks), int(centroids.shape[0]))
    if count == centroids.shape[0]:
        chosen = np.arange(centroids.shape[0], dtype=np.int64)
    else:
        part = np.argpartition(-scores, count - 1)[:count]
        chosen = part[np.argsort(-scores[part])]
    if tail_blocks:
        tail = np.arange(max(0, centroids.shape[0] - tail_blocks), centroids.shape[0], dtype=np.int64)
        chosen = np.union1d(chosen, tail)
    return np.sort(chosen), scores


def single_position_exact_mass(keys, query, position, scale, full_max, full_denominator):
    k = np.asarray(keys[position:position + 1], dtype=np.float32)[0]
    logit = float(k @ query.astype(np.float32))*scale
    return float(np.exp(logit - float(full_max))/float(full_denominator))

def child_run(args):
    data = Path(args.data)
    meta = json.loads((data/'dataset.json').read_text())
    keys = np.memmap(data/'keys.f16', dtype=np.float16, mode='r', shape=(meta['length'], meta['dim']))
    values = np.memmap(data/'values.f16', dtype=np.float16, mode='r', shape=(meta['length'], meta['dim']))
    query = np.array(json.loads(args.query), dtype=np.float32)
    before = read_status_memory()
    t0 = time.perf_counter()
    if args.method == 'full_exact':
        positions = None
        selected_blocks = []
        logical_read = int(keys.nbytes + values.nbytes)
    elif args.method.startswith('centroid'):
        dtype = np.float16 if args.centroid_dtype == 'f16' else np.float32
        cname = 'centroids.f16' if args.centroid_dtype == 'f16' else 'centroids.f32'
        centroids = np.memmap(data/cname, dtype=dtype, mode='r', shape=((meta['length'] + meta['block_size'] - 1)//meta['block_size'], meta['dim']))
        selected_blocks, _ = select_blocks(centroids, query, args.top_blocks, args.tail_blocks)
        positions = [int(b)*meta['block_size'] for b in selected_blocks]
        logical_read = int(centroids.nbytes + len(selected_blocks)*(meta['block_size']*meta['dim']*2*2))
    elif args.method.startswith('topnorm'):
        nblocks = (meta['length'] + meta['block_size'] - 1)//meta['block_size']
        topn = int(meta.get('topnorm_representatives', 4))
        rep = np.memmap(data/'topnorm_keys.f16', dtype=np.float16, mode='r', shape=(nblocks, topn, meta['dim']))
        rep_pos = np.memmap(data/'topnorm_positions.i32', dtype=np.int32, mode='r', shape=(nblocks, topn))
        rep_scores = np.max(rep.astype(np.float32) @ query.astype(np.float32), axis=1)
        count = min(int(args.top_blocks), nblocks)
        if count == nblocks:
            chosen = np.arange(nblocks, dtype=np.int64)
        else:
            part = np.argpartition(-rep_scores, count - 1)[:count]
            chosen = part[np.argsort(-rep_scores[part])]
        if args.tail_blocks:
            tail = np.arange(max(0, nblocks - args.tail_blocks), nblocks, dtype=np.int64)
            chosen = np.union1d(chosen, tail)
        selected_blocks = np.sort(chosen)
        positions = [int(b)*meta['block_size'] for b in selected_blocks]
        logical_read = int(rep.nbytes + rep_pos.nbytes + len(selected_blocks)*(meta['block_size']*meta['dim']*2*2))
    else:
        raise ValueError('unknown method')

    nblocks_total = (meta['length'] + meta['block_size'] - 1)//meta['block_size']
    if any(int(b) < 0 or int(b) >= nblocks_total for b in selected_blocks):
        raise ValueError('selected block outside dataset')

    reference = None
    if args.method == 'full_exact':
        reference = streaming_attention(keys, values, query, meta['block_size'], positions)
        out, st = reference
    else:
        full_max = args.full_max
        full_den = args.full_denominator
        out, st = streaming_attention(keys, values, query, meta['block_size'], positions,
                                      full_max=full_max, full_denominator=full_den)
    scale = 1.0/np.sqrt(float(meta['dim']))
    if args.method == 'full_exact':
        needle_exact_mass = single_position_exact_mass(keys, query, args.needle_position, scale, st['max_logit'], st['denominator'])
        needle_mass_captured = needle_exact_mass
    else:
        needle_exact_mass = single_position_exact_mass(keys, query, args.needle_position, scale, args.full_max, args.full_denominator)
        needle_mass_captured = needle_exact_mass if (args.needle_position//meta['block_size']) in set(int(x) for x in selected_blocks) else 0.0
    wall = time.perf_counter() - t0
    after = read_status_memory()
    output_hex = hashlib.sha256(np.asarray(out, dtype=np.float64).tobytes()).hexdigest()
    result = {
        'method': args.method,
        'centroid_dtype': args.centroid_dtype if args.method != 'full_exact' else 'exact',
        'top_blocks': args.top_blocks,
        'tail_blocks': args.tail_blocks,
        'case': args.case,
        'needle_position': args.needle_position,
        'needle_block': args.needle_position//meta['block_size'],
        'selected_blocks': [int(x) for x in selected_blocks],
        'needle_block_selected': bool((args.needle_position//meta['block_size']) in set(int(x) for x in selected_blocks)),
        'needle_exact_attention_mass': needle_exact_mass,
        'needle_exact_attention_mass_captured': needle_mass_captured,
        'logical_read_bytes': logical_read,
        'wall_seconds': wall,
        'memory_before': before,
        'memory_after': after,
        'peak_rss_bytes': peak_rss_bytes(),
        'output_sha256': output_hex,
        'output': [float(x) for x in out],
        'softmax': st,
    }
    print(json.dumps(result, sort_keys=True))
    return 0


def run_child(script, data, query, case, position, method, dtype, top_blocks, tail_blocks, ref=None):
    cmd = [sys.executable, str(script), '--child', '--data', str(data), '--query', json.dumps([float(x) for x in query]),
           '--case', case, '--needle-position', str(position), '--method', method,
           '--centroid-dtype', dtype, '--child-top-blocks', str(top_blocks), '--tail-blocks', str(tail_blocks)]
    if ref:
        cmd += ['--full-max', str(ref['softmax']['max_logit']), '--full-denominator', str(ref['softmax']['denominator'])]
    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    if proc.returncode != 0:
        return {'method': method, 'case': case, 'error': proc.stderr[-1000:], 'returncode': proc.returncode}
    return json.loads(proc.stdout)


def parent_run(args):
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    work = root/'datasets'
    if args.clean and work.exists():
        shutil.rmtree(work)
    work.mkdir(exist_ok=True)
    script = Path(__file__).resolve()
    datasets = []
    build_t0 = time.perf_counter()
    for length in args.lengths:
        for seed in args.seeds:
            dpath = work/f'l{length}_s{seed}'
            if not (dpath/'dataset.json').exists():
                queries = write_dataset(dpath, length, args.dim, args.block_size, seed, args.needle_strength)
            else:
                meta = json.loads((dpath/'dataset.json').read_text())
                if (meta['length'], meta['dim'], meta['block_size'], float(meta.get('needle_strength', 8.0))) != (length, args.dim, args.block_size, float(args.needle_strength)):
                    raise RuntimeError(f'cached dataset parameters do not match requested experiment: {dpath}')
                queries = [
                    {'label': q['label'], 'position': q['position'], 'query': np.array(q['query'], dtype=np.float32), 'value': None}
                    for q in json.loads((dpath/'queries.json').read_text())
                ]
            datasets.append((length, seed, dpath, queries))
    build_seconds = time.perf_counter() - build_t0

    jobs = []
    full_refs = {}
    for length, seed, dpath, queries in datasets:
        for q in queries:
            key = (length, seed, q['label'])
            jobs.append(('full', key, run_child(script, dpath, q['query'], q['label'], q['position'], 'full_exact', 'f32', 0, 0)))
    # The initial implementation intentionally runs full references first so compressed runs can compare captured exact softmax mass.
    for _, key, ref in jobs:
        full_refs[key] = ref

    compressed_specs = []
    for dtype in ('f16', 'f32'):
        for top in args.top_blocks:
            compressed_specs.append((f'centroid_{dtype}_top{top}_tail{args.tail_blocks}', dtype, top, args.tail_blocks))
    for top in args.top_blocks:
        compressed_specs.append((f'topnorm_f16_top{top}_tail{args.tail_blocks}', 'f16', top, args.tail_blocks))

    compressed_jobs = []
    for length, seed, dpath, queries in datasets:
        for q in queries:
            key = (length, seed, q['label'])
            ref = full_refs[key]
            for method, dtype, top, tail in compressed_specs:
                compressed_jobs.append((length, seed, dpath, q, method, dtype, top, tail, ref))

    results = []
    errors = []
    def one(job):
        length, seed, dpath, q, method, dtype, top, tail, ref = job
        row = run_child(script, dpath, q['query'], q['label'], q['position'], method, dtype, top, tail, ref)
        row['length'] = length; row['seed'] = seed; row['dim'] = args.dim; row['block_size'] = args.block_size
        row['length_seed'] = f'{length}/{seed}'
        return row

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(one, job) for job in compressed_jobs]
        for fut in as_completed(futs):
            row = fut.result()
            if 'error' in row:
                errors.append(row)
            else:
                results.append(row)

    full_rows = []
    for (length, seed, dpath, queries) in datasets:
        for q in queries:
            ref = full_refs[(length, seed, q['label'])]
            row = dict(ref)
            row['length'] = length; row['seed'] = seed; row['dim'] = args.dim; row['block_size'] = args.block_size
            full_rows.append(row)

    comparisons = []
    for row in results:
        ref = full_refs[(row['length'], row['seed'], row['case'])]
        out = np.array(row['output'], dtype=np.float64)
        rout = np.array(ref['output'], dtype=np.float64)
        denom = np.linalg.norm(out)*np.linalg.norm(rout)
        cosine = float((out @ rout)/denom) if denom else 0.0
        comparisons.append({
            'length': row['length'], 'seed': row['seed'], 'case': row['case'], 'method': row['method'],
            'centroid_dtype': row['centroid_dtype'], 'top_blocks': row['top_blocks'], 'tail_blocks': row['tail_blocks'],
            'needle_block_selected': row['needle_block_selected'],
            'exact_softmax_mass_captured': row['softmax']['mass_captured'],
            'needle_exact_attention_mass': row['needle_exact_attention_mass'],
            'needle_exact_attention_mass_captured': row['needle_exact_attention_mass_captured'],
            'output_cosine_vs_full': cosine,
            'output_max_abs_error_vs_full': float(np.max(np.abs(out - rout))),
            'logical_read_bytes': row['logical_read_bytes'],
            'full_logical_read_bytes': ref['logical_read_bytes'],
            'logical_read_ratio': row['logical_read_bytes']/ref['logical_read_bytes'],
            'query_rss_after_bytes': row['memory_after']['vm_rss_bytes'],
            'query_rss_delta_bytes': row['memory_after']['vm_rss_bytes'] - row['memory_before']['vm_rss_bytes'],
            'query_file_backed_rss_delta_bytes': row['memory_after']['rss_file_bytes'] - row['memory_before']['rss_file_bytes'],
            'query_file_backed_rss_bytes': row['memory_after']['rss_file_bytes'],
            'query_anonymous_rss_bytes': row['memory_after']['rss_anon_bytes'],
            'query_peak_rss_bytes': row['peak_rss_bytes'],
            'full_peak_rss_bytes': ref['peak_rss_bytes'],
            'wall_seconds': row['wall_seconds'],
            'full_wall_seconds': ref['wall_seconds'],
        })

    invalid_mass = [row for row in comparisons if row['exact_softmax_mass_captured'] > 1.0 + 1e-12]
    if invalid_mass:
        errors.append({'error': 'captured softmax mass exceeds one', 'count': len(invalid_mass)})

    grouped = {}
    for row in comparisons:
        key = (row['length'], row['method'], row['centroid_dtype'], row['top_blocks'])
        grouped.setdefault(key, []).append(row)
    aggregates = []
    for (length, method, dtype, top), rows in sorted(grouped.items()):
        def mean(name):
            return float(np.mean([r[name] for r in rows]))
        aggregates.append({
            'length': length, 'method': method, 'centroid_dtype': dtype, 'top_blocks': top, 'cases': len(rows),
            'needle_block_recall': mean('needle_block_selected'),
            'exact_softmax_mass_captured_mean': mean('exact_softmax_mass_captured'),
            'needle_exact_attention_mass_mean': mean('needle_exact_attention_mass'),
            'needle_exact_attention_mass_captured_mean': mean('needle_exact_attention_mass_captured'),
            'query_rss_delta_bytes_mean': mean('query_rss_delta_bytes'),
            'query_file_backed_rss_delta_bytes_mean': mean('query_file_backed_rss_delta_bytes'),
            'output_cosine_vs_full_mean': mean('output_cosine_vs_full'),
            'output_max_abs_error_vs_full_mean': mean('output_max_abs_error_vs_full'),
            'logical_read_ratio_mean': mean('logical_read_ratio'),
            'query_peak_rss_bytes_max': max(r['query_peak_rss_bytes'] for r in rows),
            'full_peak_rss_bytes_max': max(r['full_peak_rss_bytes'] for r in rows),
            'wall_seconds_mean': mean('wall_seconds'),
            'full_wall_seconds_mean': mean('full_wall_seconds'),
        })

    doc = {
        'schema': SCHEMA,
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'status': 'PASS_SYNTHETIC_ALGORITHM_CONTROL_NOT_MODEL_QUALITY',
        'parameters': {'lengths': args.lengths, 'seeds': args.seeds, 'dim': args.dim, 'block_size': args.block_size, 'needle_strength': args.needle_strength,
                       'top_blocks': args.top_blocks, 'tail_blocks': args.tail_blocks, 'jobs': args.jobs},
        'boundary': 'synthetic unit-norm random-key retrieval attention only; compressed/retrieval output is approximate unless it selects exactly the same blocks as full attention; no model weights or BF16 quality claim',
        'compressed_state_bytes_per_dataset': {
            f"{length}/{seed}": {
                'exact_kv_bytes': int(length*args.dim*2*2),
                'centroid_f16_bytes': int(((length + args.block_size - 1)//args.block_size)*args.dim*2),
                'centroid_f32_bytes': int(((length + args.block_size - 1)//args.block_size)*args.dim*4),
                'topnorm_f16_bytes': int(((length + args.block_size - 1)//args.block_size)*4*args.dim*2 + ((length + args.block_size - 1)//args.block_size)*4*4),
            } for length, seed, _, _ in datasets
        },
        'dataset_build_seconds': build_seconds,
        'full_attention_control_rows': full_rows,
        'compressed_rows': results,
        'comparisons': comparisons,
        'aggregates': aggregates,
        'errors': errors,
    }
    out = root/'compressed_retrieval_experiment.json'
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'rows': len(results), 'errors': len(errors), 'output': str(out)}, indent=2))
    return 1 if errors else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--child', action='store_true')
    ap.add_argument('--data', default='')
    ap.add_argument('--query', default='')
    ap.add_argument('--case', default='')
    ap.add_argument('--needle-position', type=int, default=0)
    ap.add_argument('--method', default='full_exact')
    ap.add_argument('--centroid-dtype', default='f16')
    ap.add_argument('--child-top-blocks', dest='top_blocks', type=int, default=0)
    ap.add_argument('--tail-blocks', type=int, default=0)
    ap.add_argument('--full-max', type=float, default=0.0)
    ap.add_argument('--full-denominator', type=float, default=0.0)
    ap.add_argument('--output-dir', default='')
    ap.add_argument('--lengths', type=int, nargs='+', default=[2048, 8192, 32768, 131072, 1048576])
    ap.add_argument('--seeds', type=int, nargs='+', default=[17, 23])
    ap.add_argument('--dim', type=int, default=64)
    ap.add_argument('--block-size', type=int, default=256)
    ap.add_argument('--needle-strength', type=float, default=8.0)
    ap.add_argument('--top-blocks', type=int, nargs='+', default=[8, 32])
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--clean', action='store_true')
    args = ap.parse_args()
    if args.child:
        return child_run(args)
    if not args.output_dir:
        raise SystemExit('--output-dir is required')
    return parent_run(args)


if __name__ == '__main__':
    raise SystemExit(main())
