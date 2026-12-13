"""Bounded startup and short decode at large allocated capacity. Linux only."""
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import psutil
import requests

from bench import BASE, MODELS, post, snapshot


def probe(length, slots):
    if psutil.virtual_memory().available < 80 * 2**30 or shutil.disk_usage(".").free < 45 * 2**30:
        raise RuntimeError("insufficient reserve")
    model, projector = MODELS["tf"]
    cmd = ["llama/gpu/bin/llama-server", "-m", model, "--mmproj", projector,
           "--offline", "--host", "127.0.0.1", "--port", "19056", "--no-warmup",
           "-t", "2", "-tb", "2", "-ngl", "3", "-b", "128", "-ub", "128",
           "-c", str(length*slots), "-np", str(slots), "-lv", "4"]
    path = Path(f"capacity_{length}_{slots}.log")
    result = {"cmd": cmd, "status": "startup_failed"}
    start = time.monotonic()
    peak = {}
    with path.open("w") as stream:
        server = subprocess.Popen(cmd, stdout=stream, stderr=stream)
        process = psutil.Process(server.pid)
        try:
            while server.poll() is None and time.monotonic()-start < 100:
                if psutil.virtual_memory().available < 24*2**30:
                    raise RuntimeError("reserve")
                for k, v in snapshot(process).items():
                    peak[k] = max(peak.get(k, 0), v)
                try:
                    ready = requests.get(BASE+"/health", timeout=1).ok
                except requests.RequestException:
                    ready = False
                if ready:
                    result["ready_s"] = time.monotonic()-start
                    result["status"] = "ready"
                    run, answer = post("/completion", dict(prompt="The capital of France is",
                                       n_predict=2, temperature=0, return_tokens=True), process)
                    result.update(run=run, ids=answer["tokens"], answer=answer["content"])
                    break
                time.sleep(0.1)
        finally:
            if server.poll() is None:
                server.terminate()
            result["exit"] = server.wait(timeout=30)
    result.update(wall_s=time.monotonic()-start, startup_peak=peak)
    result["allocations"] = [s for s in path.read_text().splitlines() if re.search(
        r"n_ctx_seq\s+=|buffer size|: size =|CUDA0 \(T4\)|n_ctx_slot =|out of memory|failed to allocate", s)][:35]
    return result


if __name__ == "__main__":
    results = []
    for length, slots in [(131072, 1), (1048576, 1), (131072, 10)]:
        results.append(probe(length, slots))
        Path("capacity.json").write_text(json.dumps(results, indent=2)+"\n")
