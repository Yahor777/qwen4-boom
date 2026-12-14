#!/usr/bin/env python3
"""Small Windows-only synthetic validation for memory attribution scanning.

The child creates one private allocation and one file-backed mapping of known
sizes, then the parent scans it with windows_file_backed_attribution.py. This is
a primitive validation harness, not model evidence. It must be run on Windows;
Linux execution fails closed.
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from windows_file_backed_attribution import WindowsAttributionError, scan_process_memory

PRIVATE_BYTES = 16 * 1024 * 1024
FILE_BYTES = 32 * 1024 * 1024
TOUCH_FILE_BYTES = 8 * 1024 * 1024


def child_mode(workdir: str) -> int:
    root = Path(workdir)
    path = root / "mapped-file.bin"
    with open(path, "wb") as f:
        f.truncate(FILE_BYTES)
    fd = os.open(path, os.O_RDWR)
    mm = mmap.mmap(fd, FILE_BYTES, access=mmap.ACCESS_WRITE)
    for off in range(0, TOUCH_FILE_BYTES, 4096):
        mm[off] = 1
    private = bytearray(PRIVATE_BYTES)
    for off in range(0, PRIVATE_BYTES, 4096):
        private[off] = 1
    (root / "ready").write_text(str(os.getpid()))
    end = time.time() + 60
    while time.time() < end:
        time.sleep(0.2)
    mm.close()
    os.close(fd)
    return 0


def validate_child_scan(scan: dict) -> dict:
    totals = scan.get("totals", {})
    counters = scan.get("process_memory_counters", {})
    checks = {
        "scan_complete": scan.get("status", "").startswith("COMPLETE_SCAN"),
        "private_commit_at_least_control": totals.get("private_committed_bytes", 0) >= PRIVATE_BYTES,
        "file_backed_commit_at_least_control": totals.get("file_backed_committed_bytes", 0) >= FILE_BYTES,
        "target_matched_control_file_exact": scan.get("target", {}).get("matched_committed_bytes", 0) == FILE_BYTES,
        "target_resident_covers_touched_bytes": scan.get("target", {}).get("matched_resident_bytes", 0) >= TOUCH_FILE_BYTES,
        "counters_present": bool(counters.get("working_set_bytes")) and bool(counters.get("private_usage_bytes")),
    }
    return {
        "schema": "qwen4boom.windows-attribution-synthetic-validation.v1",
        "status": "PASS_SYNTHETIC_WINDOWS_MEMORY_ATTRIBUTION" if all(checks.values()) else "FAIL_SYNTHETIC_WINDOWS_MEMORY_ATTRIBUTION",
        "checks": checks,
        "control_sizes": {
            "private_bytes": PRIVATE_BYTES,
            "mapped_file_bytes": FILE_BYTES,
            "touched_file_bytes_minimum": TOUCH_FILE_BYTES,
        },
        "scan": scan,
        "boundary": "synthetic validation of MEM_PRIVATE vs MEM_MAPPED scanning; not Vulkan/VRAM ownership proof and not model evidence",
    }


def parent_mode(output: str) -> int:
    if sys.platform != "win32":
        raise WindowsAttributionError("synthetic Windows validation must run on Windows")
    with tempfile.TemporaryDirectory(prefix="boom-winattr-") as td:
        child_code = [sys.executable, str(Path(__file__).resolve()), "--child-mode", td]
        proc = subprocess.Popen(child_code, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            ready = Path(td) / "ready"
            deadline = time.time() + 10
            while time.time() < deadline and not ready.exists():
                if proc.poll() is not None:
                    raise WindowsAttributionError(f"child exited early: {proc.stderr.read() if proc.stderr else proc.returncode}")
                time.sleep(0.05)
            if not ready.exists():
                raise WindowsAttributionError("child readiness timeout")
            scan = scan_process_memory(proc.pid, target_paths=[str(Path(td) / "mapped-file.bin")])
            result = validate_child_scan(scan)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "output": str(out)}, sort_keys=True))
    return 0 if result["status"].startswith("PASS") else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output")
    ap.add_argument("--child-mode")
    args = ap.parse_args()
    if args.child_mode:
        return child_mode(args.child_mode)
    if not args.output:
        ap.error("--output is required in parent mode")
    return parent_mode(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
