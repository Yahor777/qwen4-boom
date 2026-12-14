#!/usr/bin/env python3
"""Compare two guarded Qwen4-Boom diagnostic run directories.

The tool only summarizes artifacts already written by start.ps1,
short_generation_probe.py, IO_RATE_LEDGER and GGML_VK_ALLOC_LEDGER. It does not
combine unlike metrics or claim target acceptance.
"""
import argparse
import json
import time
from pathlib import Path


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def newest_guard_json(run_dir):
    files = sorted(Path(run_dir).glob('*_guard.json'), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def summarize_vk(path):
    p = Path(path)
    if not p.exists():
        return {'present': False}
    rows = []
    bad = 0
    for line in p.read_text(errors='replace').splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            bad += 1
    events = {}
    max_alloc = 0
    max_heap_usage = 0
    max_rss = 0
    max_commit = 0
    ids = set()
    dealloc_ids = set()
    for row in rows:
        events[row.get('event', 'unknown')] = events.get(row.get('event', 'unknown'), 0) + 1
        max_alloc = max(max_alloc, int(row.get('allocation_size_bytes') or 0))
        after = row.get('after') or {}
        before = row.get('before') or {}
        max_heap_usage = max(max_heap_usage, int(after.get('heap_usage_bytes') or 0), int(before.get('heap_usage_bytes') or 0))
        max_rss = max(max_rss, int(after.get('process_rss_bytes') or 0), int(before.get('process_rss_bytes') or 0))
        max_commit = max(max_commit, int(after.get('process_commit_bytes') or 0), int(before.get('process_commit_bytes') or 0))
        if row.get('event') == 'allocate_success':
            ids.add(row.get('allocation_id'))
        if row.get('event') == 'deallocate':
            dealloc_ids.add(row.get('allocation_id'))
    return {
        'present': True,
        'rows': len(rows),
        'bad_lines': bad,
        'events': events,
        'unique_success_ids': len(ids),
        'matching_dealloc_ids': len(ids & dealloc_ids),
        'max_allocation_size_bytes': max_alloc,
        'max_heap_usage_bytes': max_heap_usage,
        'max_process_rss_bytes_in_ledger': max_rss,
        'max_process_commit_bytes_in_ledger': max_commit,
    }


def summarize_run(run_dir):
    d = Path(run_dir)
    guard_path = newest_guard_json(d)
    guard = load_json(guard_path) if guard_path else None
    probe = load_json(d / 'short_generation.json')
    io = load_json(d / 'io_rate_ledger.json')
    stream = load_json(d / 'expert_stream_stats.json')
    vk = summarize_vk(d / 'vk_alloc_ledger.jsonl')
    out = {
        'dir': str(d),
        'guard_json': str(guard_path) if guard_path else None,
        'guard': None,
        'probe': None,
        'io_rate_ledger': None,
        'expert_stream_stats': None,
        'vk_alloc_ledger': vk,
    }
    if guard:
        out['guard'] = {
            'status': guard.get('status'),
            'stop_reason': guard.get('stop_reason'),
            'returncode': guard.get('returncode'),
            'wall_seconds': guard.get('wall_seconds'),
            'peak': guard.get('peak'),
            'physical_disk_integrated_bytes_approx': guard.get('physical_disk_integrated_bytes_approx'),
            'process_io_delta_last_live_sample': guard.get('process_io_delta_last_live_sample'),
            'system_cache_telemetry': guard.get('system_cache_telemetry'),
        }
    if probe:
        res = probe.get('result') or {}
        out['probe'] = {
            'status': probe.get('status'),
            'completion_tokens': res.get('completion_tokens'),
            'wall_seconds': res.get('wall_seconds'),
            'accepted_output_tokens_per_second_end_to_end': res.get('accepted_output_tokens_per_second_end_to_end'),
            'accepted_output_tokens_per_second_server_decode': res.get('accepted_output_tokens_per_second_server_decode'),
            'content_sha256': res.get('content_sha256'),
            'content_chars': res.get('content_chars'),
            'server_predicted_per_second': (res.get('server_timings') or {}).get('predicted_per_second'),
        }
    if io:
        keys = [
            'logical_read_bytes', 'system_read_request_bytes', 'system_read_returned_bytes',
            'read_syscalls', 'direct_read_bytes', 'buffered_read_bytes', 'alignment_padding_bytes',
            'fallback_events', 'stage_allocations', 'stage_allocated_peak_bytes',
            'gguf_read_request_bytes', 'gguf_read_returned_bytes', 'gguf_read_syscalls',
            'paced_read_bytes', 'paced_read_requests', 'paced_wait_nanoseconds',
            'accounted_read_write_request_bytes', 'configured_rate_bps', 'elapsed_nanoseconds',
        ]
        out['io_rate_ledger'] = {k: io.get(k) for k in keys if k in io}
    if stream:
        keys = [
            'stream_read_requests', 'stream_read_bytes', 'stream_uploaded_bytes',
            'stream_read_ns', 'stream_upload_submit_ns', 'stream_backend_sync_ns',
            'stream_event_sync_ns', 'stream_hash_ns', 'stream_upload_fnv1a64',
            'stream_upload_hash_bytes', 'parallel_read', 'parallel_tasks', 'parallel_bytes',
            'parallel_helper_wall_ns', 'parallel_helper_cpu_ns', 'pinned_stage',
            'pipeline', 'stage_buffers', 'stage_buffer_bytes',
            'ubatch_le_8_hits', 'ubatch_le_8_misses', 'ubatch_gt_8_hits', 'ubatch_gt_8_misses',
        ]
        out['expert_stream_stats'] = {k: stream.get(k) for k in keys if k in stream}
    return out


def ratio(a, b):
    try:
        if a is None or b is None or b == 0:
            return None
        return a / b
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='baseline/control guard directory')
    ap.add_argument('--b', required=True, help='comparison guard directory')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    a = summarize_run(args.a)
    b = summarize_run(args.b)
    comparison = {
        'server_decode_tps_ratio_b_over_a': ratio(
            (b.get('probe') or {}).get('accepted_output_tokens_per_second_server_decode'),
            (a.get('probe') or {}).get('accepted_output_tokens_per_second_server_decode')),
        'end_to_end_tps_ratio_b_over_a': ratio(
            (b.get('probe') or {}).get('accepted_output_tokens_per_second_end_to_end'),
            (a.get('probe') or {}).get('accepted_output_tokens_per_second_end_to_end')),
        'content_sha256_equal': (
            (a.get('probe') or {}).get('content_sha256') is not None and
            (a.get('probe') or {}).get('content_sha256') == (b.get('probe') or {}).get('content_sha256')),
        'stream_upload_fnv1a64_equal': (
            (a.get('expert_stream_stats') or {}).get('stream_upload_fnv1a64') is not None and
            (a.get('expert_stream_stats') or {}).get('stream_upload_fnv1a64') == (b.get('expert_stream_stats') or {}).get('stream_upload_fnv1a64')),
        'stream_read_bytes_ratio_b_over_a': ratio(
            (b.get('expert_stream_stats') or {}).get('stream_read_bytes'),
            (a.get('expert_stream_stats') or {}).get('stream_read_bytes')),
        'paced_read_bytes_ratio_b_over_a': ratio(
            (b.get('io_rate_ledger') or {}).get('paced_read_bytes'),
            (a.get('io_rate_ledger') or {}).get('paced_read_bytes')),
        'paced_wait_ns_ratio_b_over_a': ratio(
            (b.get('io_rate_ledger') or {}).get('paced_wait_nanoseconds'),
            (a.get('io_rate_ledger') or {}).get('paced_wait_nanoseconds')),
        'stream_read_ns_ratio_b_over_a': ratio(
            (b.get('expert_stream_stats') or {}).get('stream_read_ns'),
            (a.get('expert_stream_stats') or {}).get('stream_read_ns')),
        'peak_physical_total_bps_ratio_b_over_a': ratio(
            (((b.get('guard') or {}).get('peak') or {}).get('physical_total_bps')),
            (((a.get('guard') or {}).get('peak') or {}).get('physical_total_bps'))),
        'peak_gpu_dedicated_bytes_delta_b_minus_a': (
            (((b.get('guard') or {}).get('peak') or {}).get('gpu_dedicated_bytes') or 0) -
            (((a.get('guard') or {}).get('peak') or {}).get('gpu_dedicated_bytes') or 0)),
        'peak_rss_bytes_delta_b_minus_a': (
            (((b.get('guard') or {}).get('peak') or {}).get('rss_bytes') or 0) -
            (((a.get('guard') or {}).get('peak') or {}).get('rss_bytes') or 0)),
    }
    for row in (a, b):
        io = row.get('io_rate_ledger') or {}
        stream = row.get('expert_stream_stats') or {}
        row['derived_checks'] = {
            'stream_read_bytes_minus_paced_read_bytes': (
                (stream.get('stream_read_bytes') or 0) - (io.get('paced_read_bytes') or 0)
                if stream.get('stream_read_bytes') is not None and io.get('paced_read_bytes') is not None else None),
            'stream_bytes_per_read_request': ratio(stream.get('stream_read_bytes'), stream.get('stream_read_requests')),
            'paced_wait_fraction_of_elapsed': ratio(io.get('paced_wait_nanoseconds'), io.get('elapsed_nanoseconds')),
            'physical_disk_integrated_total_minus_accounted_io_bytes': (
                (((row.get('guard') or {}).get('physical_disk_integrated_bytes_approx') or {}).get('total_bytes') or 0) - (io.get('accounted_read_write_request_bytes') or 0)
                if isinstance((row.get('guard') or {}).get('physical_disk_integrated_bytes_approx'), dict) and io.get('accounted_read_write_request_bytes') is not None else None),
        }

    out = {
        'schema': 'qwen4boom.guarded-ab-compare.v2',
        'created_epoch': time.time(),
        'status': 'PASS_ARTIFACT_SUMMARY_NOT_ACCEPTANCE_PROOF',
        'a': a,
        'b': b,
        'comparison': comparison,
        'boundary': 'matched-run diagnostic summary only; server_decode and end-to-end rates are distinct, physical disk is system-wide PDH telemetry, commit is not resident RAM, and quality/context/concurrency gates are not represented',
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': out['status'], 'output': str(path), 'comparison': comparison}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
