#!/usr/bin/env python3
"""Measure and ledger the compact QSA indexer slot prototype.

This is a CPU memory-layout control, not a llama.cpp runtime integration and not
a universal KV-cache format claim.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

try:
    from .qsa_compact_indexer_model import INDEXER_ROW_BYTES, compact_indexer_bytes, legacy_indexer_bytes
    from .qsa_compact_slots import CompactQSAIndexSlots
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qsa_compact_indexer_model import INDEXER_ROW_BYTES, compact_indexer_bytes, legacy_indexer_bytes
    from qsa_compact_slots import CompactQSAIndexSlots


def proc_rss_bytes() -> int:
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('VmRSS unavailable')


def measure_one(kind: str, tokens: int, layers: int, kpool: int) -> dict:
    key = (np.arange(128, dtype=np.float32) / 128).astype(np.float16)
    before = proc_rss_bytes()
    if kind == 'compact':
        slots = CompactQSAIndexSlots(tokens=tokens, layers=layers, kpool=kpool, integrity=True)
        analytical_data = slots.allocated_bytes
        analytical_total = slots.total_allocated_bytes()
        for layer in range(layers):
            for _ in range(tokens):
                slots.append_key_f16(layer, key)
        assert slots.verify_integrity()
        after = proc_rss_bytes()
        return {
            'kind': kind,
            'tokens': tokens,
            'layers': layers,
            'kpool': kpool,
            'analytical_data_bytes': analytical_data,
            'analytical_total_with_crc32_metadata_bytes': analytical_total,
            'crc32_metadata_bytes': slots.metadata_bytes(),
            'rss_before_bytes': before,
            'rss_after_bytes': after,
            'rss_delta_bytes': after - before,
            'write_count': slots.write_count,
            'integrity_verified': True,
        }
    if kind == 'legacy':
        rows = [bytearray(tokens * 2 * INDEXER_ROW_BYTES) for _ in range(layers)]
        raw = key.astype('<f2').tobytes()
        analytical_data = len(rows[0]) * layers
        for layer in range(layers):
            buf = rows[layer]
            for token in range(tokens):
                off = token * 2 * INDEXER_ROW_BYTES
                buf[off:off + INDEXER_ROW_BYTES] = raw
                buf[off + INDEXER_ROW_BYTES:off + 2*INDEXER_ROW_BYTES] = raw
        after = proc_rss_bytes()
        return {
            'kind': kind,
            'tokens': tokens,
            'layers': layers,
            'analytical_data_bytes': analytical_data,
            'analytical_total_with_crc32_metadata_bytes': analytical_data,
            'crc32_metadata_bytes': 0,
            'rss_before_bytes': before,
            'rss_after_bytes': after,
            'rss_delta_bytes': after - before,
            'write_count': tokens * layers * 2,
        }
    raise ValueError(kind)


def context_totals(tokens: int, *, layers: int = 10, kpool: int = 4) -> dict:
    legacy_idx = legacy_indexer_bytes(tokens, layers=layers)
    compact_idx = compact_indexer_bytes(tokens, kpool=kpool, layers=layers)
    kv_bf16 = 20480 * tokens
    return {
        'tokens': tokens,
        'indexer_current_double_width_bytes': legacy_idx,
        'indexer_compact_distinct_slots_bytes': compact_idx,
        'indexer_saving_bytes': legacy_idx - compact_idx,
        'tensor_bf16_kv_only_bytes_layout_reference': kv_bf16,
        'tensor_bf16_kv_plus_single_row_indexer_upper_reference_bytes': 23040 * tokens,
        'derived_bf16_kv_plus_current_double_width_indexer_scenario_bytes': kv_bf16 + legacy_idx,
        'derived_bf16_kv_plus_compact_distinct_slot_indexer_scenario_bytes': kv_bf16 + compact_idx,
        'owner_q4_layout_warning_total_bytes': 7200 * tokens,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output')
    ap.add_argument('--tokens', type=int, default=8192)
    ap.add_argument('--layers', type=int, default=10)
    ap.add_argument('--kpool', type=int, default=4)
    ap.add_argument('--measure-one', choices=['compact', 'legacy'])
    args = ap.parse_args()

    if args.measure_one:
        print(json.dumps(measure_one(args.measure_one, args.tokens, args.layers, args.kpool), sort_keys=True))
        return 0

    measurements = {}
    for kind in ('compact', 'legacy'):
        cp = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), '--measure-one', kind, '--tokens', str(args.tokens), '--layers', str(args.layers), '--kpool', str(args.kpool)],
            text=True, capture_output=True, check=True,
        )
        measurements[kind] = json.loads(cp.stdout)

    compact = measurements['compact']
    legacy = measurements['legacy']
    doc = {
        'schema': 'qwen4boom.qsa-compact-layout-measurement.v1',
        'status': 'PASS_CPU_LAYOUT_CONTROL_NOT_RUNTIME_INTEGRATION',
        'layout_boundary': 'layout-specific prototype; owner q4 warning and tensor BF16 reference are distinct references and are not merged into a universal claim',
        'measured_child_processes': measurements,
        'measured_memory_comparison': {
            'compact_analytical_data_bytes': compact['analytical_data_bytes'],
            'compact_analytical_total_with_crc32_metadata_bytes': compact['analytical_total_with_crc32_metadata_bytes'],
            'legacy_analytical_data_bytes': legacy['analytical_data_bytes'],
            'compact_rss_delta_bytes': compact['rss_delta_bytes'],
            'legacy_rss_delta_bytes': legacy['rss_delta_bytes'],
            'compact_rss_delta_over_analytical_total_bytes': compact['rss_delta_bytes'] - compact['analytical_total_with_crc32_metadata_bytes'],
            'legacy_rss_delta_over_analytical_data_bytes': legacy['rss_delta_bytes'] - legacy['analytical_data_bytes'],
            'logical_data_saving_bytes': legacy['analytical_data_bytes'] - compact['analytical_data_bytes'],
            'measured_rss_delta_saving_bytes': legacy['rss_delta_bytes'] - compact['rss_delta_bytes'],
        },
        'references': {
            'tensor_bf16_kv_bytes_per_token_per_sequence': 20480,
            'tensor_bf16_single_row_indexer_bytes_per_token_per_sequence': 2560,
            'tensor_bf16_upper_reference_bytes_per_token_per_sequence': 23040,
            'current_double_width_indexer_bytes_per_token_per_sequence': 5120,
            'compact_indexer_asymptotic_bytes_per_token_per_sequence': 3200,
            'owner_q4_layout_warning_bytes_per_token_per_sequence': 7200,
            'owner_q4_warning_status': 'layout-specific q4_0 K/V plus indexer estimate from independent audit; recurrent state and overhead excluded',
        },
        'context_totals': {
            '128Ki': context_totals(128 * 1024, layers=args.layers, kpool=args.kpool),
            '1Mi': context_totals(1024 * 1024, layers=args.layers, kpool=args.kpool),
        },
        'interpretation': {
            'compact_formula': '2560*(T+ceil(T/4)) bytes across 10 QSA layers = raw T rows plus one pooled row per complete block reservation',
            'legacy_formula': '5120*T bytes across 10 QSA layers = raw|pooled double-width row for every token',
            'q4_warning_boundary': 'the owner 7200 B/token warning is reported as a total layout-specific reference; this artifact does not decompose it or subtract indexer savings without owner layout detail',
        },
    }
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': doc['status'], 'output': args.output}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
