#!/usr/bin/env python3
"""Portable bounded-I/O microbench and resource guard for synthetic weight slices.

Creates one synthetic file inside its own output directory, verifies exact roundtrip
bytes, measures bounded direct-I/O reads, and deletes only that file by default.
No model weights are required and no system settings or foreign processes are touched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def load_provider():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("bounded_weight_provider", here / "bounded_weight_provider.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bounded_weight_provider"] = mod
    spec.loader.exec_module(mod)
    return mod


bwp = load_provider()


def make_block(offset: int, size: int) -> bytes:
    x = np.arange(offset, offset + size, dtype=np.uint64)
    x ^= x >> np.uint64(16)
    x *= np.uint64(2654435761)
    return (x & np.uint64(0xff)).astype(np.uint8).tobytes()


def write_synthetic(path: Path, size: int) -> None:
    chunk = 1024 * 1024
    with path.open("wb") as f:
        for off in range(0, size, chunk):
            n = min(chunk, size - off)
            f.write(make_block(off, n))
        f.flush()
        os.fsync(f.fileno())


def proc_io() -> dict:
    try:
        out = {}
        for line in Path("/proc/self/io").read_text().splitlines():
            key, value = line.split(":", 1)
            out[key.strip()] = int(value.strip())
        return out
    except Exception:
        return {}


def meminfo_available() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def diskstats_total_read_sectors() -> int | None:
    # Whole-machine noisy upper-bound signal, never process attribution.
    try:
        total = 0
        for line in Path("/proc/diskstats").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 6:
                total += int(parts[5])
        return total
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--file-size-mib", type=int, default=128)
    ap.add_argument("--stage-bytes", type=int, default=4 * 1024 * 1024)
    ap.add_argument("--slice-bytes", type=int, default=1024 * 1024)
    ap.add_argument("--patterns", default="sequential,random")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--keep-file", action="store_true")
    ap.add_argument("--no-direct", action="store_true")
    ap.add_argument("--reuse-input", action="store_true", help="reuse an existing input file of the requested size; useful when input creation must be outside guard/cache measurement")
    args = ap.parse_args()

    outdir = Path(args.output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    file_size = args.file_size_mib * 1024 * 1024
    if file_size <= 0 or args.stage_bytes <= 0 or args.slice_bytes <= 0:
        raise SystemExit("sizes must be positive")

    file_path = outdir / f"boom_bounded_io_microbench_{os.getpid()}.bin"
    worst_memory = args.stage_bytes + args.slice_bytes + 64 * 1024 * 1024
    available_mem = meminfo_available()
    free_disk = shutil.disk_usage(outdir).free
    preflight = {
        "expected_file_bytes": file_size,
        "worst_case_process_memory_estimate_bytes": worst_memory,
        "mem_available_bytes": available_mem,
        "disk_free_bytes": free_disk,
        "disk_required_bytes_with_10pct_reserve": int(file_size * 1.1),
    }
    if available_mem is not None and available_mem < worst_memory + 1024 * 1024 * 1024:
        raise SystemExit(json.dumps({"status": "BLOCKED_PREFLIGHT_MEMORY", "preflight": preflight}, indent=2))
    if free_disk < int(file_size * 1.1):
        raise SystemExit(json.dumps({"status": "BLOCKED_PREFLIGHT_DISK", "preflight": preflight}, indent=2))

    result = {
        "schema": "qwen4boom.bounded-io-microbench.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "INCONCLUSIVE",
        "platform": sys.platform,
        "target_boundary": "synthetic microbench only; host OS is recorded separately and this is not full-model/RX570 proof",
        "preflight": preflight,
        "file": str(file_path),
        "patterns": {},
    }

    try:
        write_synthetic(file_path, file_size)
        io0 = proc_io()
        disk0 = diskstats_total_read_sectors()

        # Exact roundtrip control on short, aligned-crossing and EOF-ending ranges.
        with bwp.BoundedWeightProvider(file_path, stage_bytes=args.stage_bytes, direct=not args.no_direct, fail_closed=True) as provider:
            controls = []
            for off, n in [(0, 1), (1, 31), (4095, 4099), (file_size // 2 + 17, 100_001), (file_size - 31, 31)]:
                got = provider.read_at(off, n)
                want = make_block(off, n)
                controls.append({"offset": off, "length": n, "exact": got == want})
            result["roundtrip_controls"] = controls
            result["roundtrip_pass"] = all(x["exact"] for x in controls)
            result["direct_io"] = provider.has_direct_io
            result["alignment_bytes"] = provider.alignment

        for pattern in [x.strip() for x in args.patterns.split(",") if x.strip()]:
            before = proc_io()
            disk_before = diskstats_total_read_sectors()
            bench = bwp.benchmark_file(
                file_path,
                stage_bytes=args.stage_bytes,
                direct=not args.no_direct,
                pattern=pattern,
                slice_bytes=args.slice_bytes,
                seed=args.seed,
            )
            after = proc_io()
            disk_after = diskstats_total_read_sectors()
            bench["process_read_bytes_delta"] = after.get("read_bytes", 0) - before.get("read_bytes", 0)
            bench["process_rchar_bytes_delta"] = after.get("rchar", 0) - before.get("rchar", 0)
            if disk_before is not None and disk_after is not None:
                bench["whole_machine_disk_read_bytes_delta_noisy_upper_bound"] = (disk_after - disk_before) * 512
            result["patterns"][pattern] = bench

        io1 = proc_io()
        disk1 = diskstats_total_read_sectors()
        result["process_io_total_delta"] = {k: io1.get(k, 0) - io0.get(k, 0) for k in sorted(set(io0) | set(io1)) if isinstance(io0.get(k, 0), int)}
        if disk0 is not None and disk1 is not None:
            result["whole_machine_disk_read_bytes_total_delta_noisy_upper_bound"] = (disk1 - disk0) * 512
        result["status"] = "PASS" if result.get("roundtrip_pass") else "FAIL"
    finally:
        if not args.keep_file and file_path.exists() and file_path.parent == outdir and file_path.name.startswith("boom_bounded_io_microbench_"):
            file_path.unlink()

    out_path = outdir / "bounded_io_microbench.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": result["status"], "output": str(out_path), "patterns": {k: {"mib_s": v["logical_mib_per_second"], "bytes": v["logical_read_bytes"]} for k, v in result["patterns"].items()}}, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
