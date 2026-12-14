#!/usr/bin/env python3
"""Merge native REAP per-layer score JSON files into pruner selection format."""

import argparse
import glob
import hashlib
import json
import os


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores-glob', required=True)
    ap.add_argument('--keep', type=int, default=128)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    paths = sorted(glob.glob(args.scores_glob))
    if not paths:
        raise SystemExit(f'no score files match {args.scores_glob}')
    layers = {}
    infos = []
    for path in paths:
        data = json.load(open(path))
        layer = str(data['layer'])
        ranking = data['ranking_desc']
        if len(ranking) != 256:
            raise SystemExit(f'{path}: expected 256 experts in ranking, got {len(ranking)}')
        if args.keep > len(ranking):
            raise SystemExit(f'{path}: keep count too large')
        layers[layer] = {
            'kept': sorted(ranking[:args.keep]),
            'restored': [],
        }
        infos.append({
            'path': path,
            'sha256': sha256_file(path),
            'tokens': data.get('tokens'),
            'weight_method': data.get('weight_method'),
            'routed_experts': sum(1 for x in data.get('routed_count', []) if x),
        })
    if len(layers) != 40:
        raise SystemExit(f'expected 40 layers, got {len(layers)}')

    out = {
        'info': {
            'schema': 'qwen4boom.native-reap-selection.v1',
            'method': 'TableFree-native REAP: mean over routed tokens of renormalized top8 router weight * L2(expert_output)',
            'keep_per_layer': args.keep,
            'score_inputs': infos,
        },
        'layers': layers,
    }
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=1)
        f.write('\n')
    print(json.dumps({'output': args.output, 'layers': len(layers), 'keep': args.keep, 'sha256': sha256_file(args.output)}))


if __name__ == '__main__':
    main()
