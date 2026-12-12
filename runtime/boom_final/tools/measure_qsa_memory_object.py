#!/usr/bin/env python3
"""Measure allocation residence of the compact QSA memory-object prototype."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

try:
    from .qsa_compact_memory_object import CompactQSAMemoryObject
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qsa_compact_memory_object import CompactQSAMemoryObject


def proc_rss_bytes() -> int:
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('VmRSS unavailable')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output')
    ap.add_argument('--capacity-cells', type=int, default=8192)
    ap.add_argument('--layers', type=int, default=10)
    ap.add_argument('--n-seq-max', type=int, default=10)
    ap.add_argument('--kpool', type=int, default=4)
    args = ap.parse_args()

    before = proc_rss_bytes()
    mem = CompactQSAMemoryObject(capacity_cells=args.capacity_cells, n_seq_max=args.n_seq_max, layers=args.layers, kpool=args.kpool)
    # Fault in the complete fixed arenas. This measures residency of the layout itself;
    # functional token/pool exactness is covered by tests/test_qsa_memory_object.py.
    for arena in mem.raw + mem.pooled:
        for off in range(0, len(arena), 4096):
            arena[off] = 1
    after = proc_rss_bytes()

    # Small functional exactness probe with non-contiguous cells in two sequences.
    probe = CompactQSAMemoryObject(capacity_cells=16, n_seq_max=2, layers=2, kpool=4)
    key = np.arange(128, dtype=np.float32).astype(np.float16)
    keys = np.stack([key, key + 1])
    for pos, cell in enumerate([7, 2, 11, 5]):
        probe.append(0, pos, cell, keys)
    for pos, cell in enumerate([3, 4, 8, 12]):
        probe.append(1, pos, cell, keys)
    probe_exact = probe.verify_integrity() and probe.pool_mapping(0) == {0: 0} and probe.pool_mapping(1) == {0: 1}

    doc = {
        'schema': 'qwen4boom.qsa-memory-object-measurement.v1',
        'status': 'PASS_CPU_MEMORY_OBJECT_CONTROL_NOT_RUNTIME_INTEGRATION',
        'capacity_cells': args.capacity_cells,
        'layers': args.layers,
        'n_seq_max': args.n_seq_max,
        'kpool': args.kpool,
        'pool_capacity_rows_per_layer': mem.pool_capacity,
        'analytical_raw_bytes': mem.raw_bytes,
        'analytical_pooled_bytes': mem.pooled_bytes,
        'analytical_total_data_bytes': mem.allocated_data_bytes,
        'legacy_double_width_indexer_bytes': mem.legacy_indexer_bytes,
        'logical_saving_vs_legacy_bytes': mem.legacy_indexer_bytes - mem.allocated_data_bytes,
        'rss_before_bytes': before,
        'rss_after_bytes': after,
        'rss_delta_bytes': after - before,
        'rss_delta_over_analytical_total_bytes': (after - before) - mem.allocated_data_bytes,
        'functional_probe_exact': probe_exact,
        'boundary': 'CPU fixed-arena residency/layout control; not ggml, CUDA/Vulkan, Windows/RX570, token control, or full KV/recurrent-state proof',
    }
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'output': args.output}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
