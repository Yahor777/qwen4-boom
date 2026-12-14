#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from statistics import mean


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def mean_or_none(vals):
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def ratio(a, b):
    if a is None or b in (None, 0):
        return None
    return a / b


def rows_by_key(doc):
    out = {}
    for row in doc.get('measurements', []):
        key = (row.get('task'), row.get('repeat'))
        out[key] = row
    return out


def per_output(row, field):
    tokens = row.get('completion_tokens') or 0
    if tokens <= 0:
        return None
    return (row.get(field) or 0) / tokens


def summarize_pair(a, b):
    return {
        'task': a.get('task'),
        'repeat': a.get('repeat'),
        'content_sha256_equal': a.get('content_sha256') == b.get('content_sha256'),
        'a_content_sha256': a.get('content_sha256'),
        'b_content_sha256': b.get('content_sha256'),
        'a_completion_tokens': a.get('completion_tokens'),
        'b_completion_tokens': b.get('completion_tokens'),
        'a_decode_after_ttft_tps': a.get('accepted_output_tokens_per_second_after_ttft'),
        'b_decode_after_ttft_tps': b.get('accepted_output_tokens_per_second_after_ttft'),
        'decode_after_ttft_tps_ratio_b_over_a': ratio(
            b.get('accepted_output_tokens_per_second_after_ttft'),
            a.get('accepted_output_tokens_per_second_after_ttft')),
        'a_server_predicted_tps': (a.get('server_timings') or {}).get('predicted_per_second'),
        'b_server_predicted_tps': (b.get('server_timings') or {}).get('predicted_per_second'),
        'server_predicted_tps_ratio_b_over_a': ratio(
            (b.get('server_timings') or {}).get('predicted_per_second'),
            (a.get('server_timings') or {}).get('predicted_per_second')),
        'a_process_read_bytes_per_output': per_output(a, 'process_io_read_bytes_delta'),
        'b_process_read_bytes_per_output': per_output(b, 'process_io_read_bytes_delta'),
        'process_read_bytes_per_output_ratio_b_over_a': ratio(
            per_output(b, 'process_io_read_bytes_delta'), per_output(a, 'process_io_read_bytes_delta')),
        'a_physical_disk_read_bytes_per_output': per_output(a, 'physical_disk_read_bytes_delta'),
        'b_physical_disk_read_bytes_per_output': per_output(b, 'physical_disk_read_bytes_delta'),
        'physical_disk_read_bytes_per_output_ratio_b_over_a': ratio(
            per_output(b, 'physical_disk_read_bytes_delta'), per_output(a, 'physical_disk_read_bytes_delta')),
    }


def main():
    ap = argparse.ArgumentParser(description='Compare two windows_server_benchmark.py JSON outputs. A must be the nospec control; B the experimental arm.')
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    a_doc = load(args.a)
    b_doc = load(args.b)
    a_rows = rows_by_key(a_doc)
    b_rows = rows_by_key(b_doc)
    keys = sorted(set(a_rows) & set(b_rows))
    missing_in_b = sorted(set(a_rows) - set(b_rows))
    missing_in_a = sorted(set(b_rows) - set(a_rows))
    pairs = [summarize_pair(a_rows[k], b_rows[k]) for k in keys]
    exact = [p for p in pairs if p['content_sha256_equal']]
    mismatched = [p for p in pairs if not p['content_sha256_equal']]

    def field(name):
        return mean_or_none([p[name] for p in pairs])

    out = {
        'schema': 'qwen4boom.server-benchmark-ab-compare.v1',
        'boundary': 'A must be nospec control and B the same-model experimental arm. Accepted output tokens only; draft_n/draft_n_accepted are diagnostics, never output throughput. Process IO can miss mmap/page-cache traffic; physical disk counters are whole-device and include background noise.',
        'a': args.a,
        'b': args.b,
        'a_status': a_doc.get('status'),
        'b_status': b_doc.get('status'),
        'matched_pairs': len(pairs),
        'missing_in_b': [{'task': k[0], 'repeat': k[1]} for k in missing_in_b],
        'missing_in_a': [{'task': k[0], 'repeat': k[1]} for k in missing_in_a],
        'exact_content_pairs': len(exact),
        'mismatched_content_pairs': len(mismatched),
        'exact_content_all_matched': len(pairs) > 0 and len(mismatched) == 0,
        'summary': {
            'a_decode_after_ttft_tps_mean': field('a_decode_after_ttft_tps'),
            'b_decode_after_ttft_tps_mean': field('b_decode_after_ttft_tps'),
            'decode_after_ttft_tps_ratio_b_over_a': ratio(field('b_decode_after_ttft_tps'), field('a_decode_after_ttft_tps')),
            'a_server_predicted_tps_mean': field('a_server_predicted_tps'),
            'b_server_predicted_tps_mean': field('b_server_predicted_tps'),
            'server_predicted_tps_ratio_b_over_a': ratio(field('b_server_predicted_tps'), field('a_server_predicted_tps')),
            'a_process_read_bytes_per_output_mean': field('a_process_read_bytes_per_output'),
            'b_process_read_bytes_per_output_mean': field('b_process_read_bytes_per_output'),
            'process_read_bytes_per_output_ratio_b_over_a': ratio(field('b_process_read_bytes_per_output'), field('a_process_read_bytes_per_output')),
            'a_physical_disk_read_bytes_per_output_mean': field('a_physical_disk_read_bytes_per_output'),
            'b_physical_disk_read_bytes_per_output_mean': field('b_physical_disk_read_bytes_per_output'),
            'physical_disk_read_bytes_per_output_ratio_b_over_a': ratio(field('b_physical_disk_read_bytes_per_output'), field('a_physical_disk_read_bytes_per_output')),
        },
        'pairs': pairs,
    }
    if mismatched:
        out['recommendation'] = 'STOP_SPECULATIVE_ARM: greedy content hashes differ; preserve both benchmark JSON files and server logs.'
    elif len(pairs) == 0:
        out['recommendation'] = 'INCOMPLETE: no matching task/repeat pairs.'
    else:
        speed_ratio = out['summary']['decode_after_ttft_tps_ratio_b_over_a']
        bytes_ratio = out['summary']['physical_disk_read_bytes_per_output_ratio_b_over_a']
        out['recommendation'] = 'Exact-output check passed for matched pairs. Prefer B only if its speed ratio is >1 without a harmful bytes-per-output regression in the same owner run; otherwise keep nospec. Current ratios: speed=%s, physical_read_bytes=%s.' % (
            'unavailable' if speed_ratio is None else round(speed_ratio, 4),
            'unavailable' if bytes_ratio is None else round(bytes_ratio, 4))

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: out[k] for k in ['matched_pairs', 'exact_content_pairs', 'mismatched_content_pairs', 'recommendation']}, indent=2, ensure_ascii=False))
    print(json.dumps(out['summary'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
