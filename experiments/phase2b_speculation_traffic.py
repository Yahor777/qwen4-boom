#!/usr/bin/env python3
"""Oracle-style speculative-batch expert traffic screen.

Measures unique expert objects touched by windows of consecutive teacher-forced
routing rows.  It is not a real speculative decoding measurement: acceptance,
draft cost, verifier cost, rollback and latency are modeled only as explicit
simple scenarios.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expert_activation_analysis import load_ids  # noqa: E402
from expert_cache_simulation import object_sizes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    sizes = object_sizes()
    layers = {}
    for layer in range(40):
        layers[layer] = load_ids(Path('/home/ubuntu/data/qwen4_activation_dump') / f'blk_{layer}_ffn_down_exps_weight_ids')
    n = next(iter(layers.values())).shape[0]
    out = {
        'tokens': n,
        'model': 'non-overlapping windows of consecutive teacher-forced WikiText routing rows; unique objects per layer per window; no cross-window cache hits',
        'warning': 'oracle traffic screen only, not real speculative generation; teacher-forced routing is not autoregressive draft routing',
        'windows': [],
    }
    for L in [1, 2, 4, 8, 16, 32]:
        vals = []
        for start in range(0, n - L + 1, L):
            total = 0
            for layer, ids in layers.items():
                seen = set()
                for row in range(start, start + L):
                    seen.update(int(x) for x in ids[row])
                total += sum(sizes[(layer, e)] for e in seen)
            vals.append(total / L)
        arr = np.array(vals)
        rec = {
            'draft_window_length': L,
            'windows': len(vals),
            'unique_expert_bytes_per_position_mean': float(arr.mean()),
            'unique_expert_MB_per_position_mean': float(arr.mean() / 1e6),
            'p10': float(np.quantile(arr, 0.1) / 1e6),
            'p50': float(np.quantile(arr, 0.5) / 1e6),
            'p90': float(np.quantile(arr, 0.9) / 1e6),
        }
        # If a full window is optimistically accepted, accepted tokens equals L.
        # If useful accepted fraction is lower but the whole window is still verified, bytes/accepted token scale inversely.
        for acc in [1.0, 0.75, 0.5]:
            rec[f'oracle_MB_per_accepted_token_acceptfrac_{acc}'] = float(arr.mean() / 1e6 / acc)
            rec[f'bandwidth_only_accepted_tokens_per_s_acceptfrac_{acc}'] = float(100e6 / (arr.mean() / acc))
        out['windows'].append(rec)
    path = ROOT / 'results' / 'phase2b' / 'speculation_traffic_oracle.json'
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out['windows'], indent=2))


if __name__ == '__main__':
    main()
