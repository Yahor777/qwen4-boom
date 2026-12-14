#!/usr/bin/env python3
"""Bounded one-image llama-server vision memory/function probe for the owner Windows shape."""
import argparse, base64, json, os, subprocess, threading, time, urllib.request
from pathlib import Path

import psutil

from windows_server_benchmark import proc_state, wait_health


def nvidia_process_mib(pid):
    try:
        out = subprocess.check_output([
            'nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'
        ], stderr=subprocess.DEVNULL, timeout=2).decode().strip()
        vals = [int(line.split(',')[1].strip()) for line in out.splitlines() if line.strip() and int(line.split(',')[0].strip()) == pid]
        return max(vals, default=0)
    except Exception:
        return 0


def sample_state(proc):
    state = proc_state(proc)
    if not state.get('gpu_dedicated_bytes'):
        mib = nvidia_process_mib(proc.pid)
        if mib:
            state['gpu_dedicated_bytes'] = mib * 1024 * 1024
            state['gpu_dedicated_source'] = 'nvidia-smi'
    elif state.get('gpu_dedicated_bytes'):
        state['gpu_dedicated_source'] = 'windows-counter'
    return state


def post_completion(base, image_path, prompt, max_tokens, timeout):
    if '<__media__>' not in prompt:
        prompt = prompt + ' <__media__>\n'
    data64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    payload = {
        'prompt': {
            'prompt_string': prompt,
            'multimodal_data': [data64],
        },
        'n_predict': max_tokens,
        'temperature': 0.0,
        'top_k': 1,
        'stream': False,
    }
    req = urllib.request.Request(base + '/completion', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    body['wall_seconds'] = time.perf_counter() - t0
    return body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--server-exe', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--mmproj', required=True)
    ap.add_argument('--image', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--port', type=int, default=9981)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--affinity', default='0,1,2,3')
    ap.add_argument('--context', type=int, default=1024)
    ap.add_argument('--max-tokens', type=int, default=64)
    ap.add_argument('--prompt', default='What color is this image? Answer with one word.')
    ap.add_argument('--expect-substring', default='')
    ap.add_argument('--gpu-layers', default='99')
    ap.add_argument('--moe-cache-mib', type=int, default=3584)
    ap.add_argument('--moe-cache-cpu-share', type=float, default=0.0)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--micro-batch', type=int, default=2)
    ap.add_argument('--cache-type-k', default='q8_0')
    ap.add_argument('--cache-type-v', default='f16')
    ap.add_argument('--io-max-bps', type=int, default=800000000)
    ap.add_argument('--io-stage-bytes', type=int, default=8388608)
    ap.add_argument('--io-rate-ledger')
    ap.add_argument('--startup-timeout', type=float, default=600)
    ap.add_argument('--request-timeout', type=float, default=300)
    ap.add_argument('--extra-server-arg', action='append', default=[])
    args = ap.parse_args()

    os.environ['LLAMA_BOOM_STREAM_EXPERTS'] = '1'
    os.environ['LLAMA_BOOM_IO_FAIL_CLOSED'] = '1'
    os.environ['LLAMA_MEDIA_MARKER'] = '<__media__>'
    if args.io_max_bps > 0:
        os.environ['LLAMA_BOOM_IO_MAX_BPS'] = str(args.io_max_bps)
    if args.io_stage_bytes > 0:
        os.environ['LLAMA_BOOM_IO_STAGE_BYTES'] = str(args.io_stage_bytes)
    if args.io_rate_ledger:
        os.environ['LLAMA_BOOM_IO_RATE_LEDGER'] = args.io_rate_ledger

    cmd = [args.server_exe, '-m', args.model, '--mmproj', args.mmproj, '-c', str(args.context),
           '--host', '127.0.0.1', '--port', str(args.port), '--parallel', '1', '--cont-batching', '--jinja',
           '-t', str(args.threads), '-ngl', args.gpu_layers, '--lazy-mode', 'on', '--load-mode', 'dio',
           '--reasoning', 'off', '--no-reasoning-preserve', '-b', str(args.batch), '-ub', str(args.micro_batch),
           '-ctk', args.cache_type_k, '-ctv', args.cache_type_v, '--fit', 'off', '--no-webui',
           '-cmoe', '--moe-cache-mib', str(args.moe_cache_mib), '--moe-cache-cpu-share', str(args.moe_cache_cpu_share),
           '--no-warmup']
    cmd += list(args.extra_server_arg)

    log_path = Path(args.output + '.server.log')
    with log_path.open('wb') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = f'http://127.0.0.1:{args.port}'
    stop = threading.Event()
    peak = {'rss_bytes': 0, 'private_bytes': 0, 'gpu_dedicated_bytes': 0}
    samples = []

    def sampler():
        try:
            psproc = psutil.Process(proc.pid)
            while not stop.is_set():
                state = sample_state(psproc)
                state['elapsed_seconds'] = time.perf_counter() - start_time
                samples.append(state)
                for key in peak:
                    peak[key] = max(peak[key], state.get(key, 0) or 0)
                stop.wait(0.25)
        except Exception:
            pass

    start_time = time.perf_counter()
    try:
        psproc = psutil.Process(proc.pid)
        if args.affinity.strip():
            cpus = [int(x) for x in args.affinity.split(',')]
            psproc.cpu_affinity(cpus)
            if set(psproc.cpu_affinity()) != set(cpus):
                raise RuntimeError('CPU affinity mismatch')
        startup = wait_health(base, proc, args.startup_timeout)
        initial = sample_state(psproc)
        thread = threading.Thread(target=sampler, daemon=True)
        thread.start()
        try:
            response = post_completion(base, args.image, args.prompt, args.max_tokens, args.request_timeout)
            error = None
        except Exception as exc:
            response = {}
            error = repr(exc)
        stop.set()
        thread.join(timeout=2)
        final = sample_state(psproc)
        content = response.get('content') or ''
        expected_ok = True
        if args.expect_substring:
            expected_ok = args.expect_substring.lower() in content.lower()
        out = {
            'schema': 'qwen4boom.windows-simple-vision-probe.v1',
            'status': 'PASS' if content and error is None and expected_ok else 'FAIL',
            'expect_substring': args.expect_substring or None,
            'expect_substring_found': expected_ok,
            'error': error,
            'model': args.model,
            'mmproj': args.mmproj,
            'image': args.image,
            'server_cmd': cmd,
            'startup_seconds': startup,
            'content': content,
            'timings': response.get('timings'),
            'wall_seconds': response.get('wall_seconds'),
            'process_initial': initial,
            'process_final': final,
            'process_peak_observed': peak,
            'sample_count': len(samples),
            'boundary': 'one-image bounded diagnostic; GPU snapshots can miss peaks; physical RAM/SSD accounting is not a full benchmark',
        }
        Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps({'status': out['status'], 'content': content, 'peak': peak}, indent=2, ensure_ascii=False))
    finally:
        stop.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == '__main__':
    main()
