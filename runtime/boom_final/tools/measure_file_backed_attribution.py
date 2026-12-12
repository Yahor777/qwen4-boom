#!/usr/bin/env python3
"""Synthetic Linux file-backed/page-cache attribution measurement."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from file_backed_attribution import AttributionError, parse_proc_smaps, target_summary_with_pagemap, pagemap_resident_bytes


def _find_private_anon_range(length: int) -> tuple[int, int]:
    entries = parse_proc_smaps("self")
    candidates = [(e.start, e.end) for e in entries if not e.file_backed and e.size == length and e.perms.startswith("rw")]
    if not candidates:
        raise AttributionError("anonymous control mapping not found")
    return candidates[-1]


def anonymous_control(page: int) -> dict:
    length = 16 * page
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    map_private_anonymous = 0x2 | 0x20
    map_fixed = 0x10
    reserve_len = 18 * page
    base = libc.mmap(None, reserve_len, 0, map_private_anonymous, -1, 0)
    if not base or int(base) >= (1 << 64) - 4096:
        raise AttributionError(f"anonymous guard reservation failed: errno {ctypes.get_errno()}")
    base = int(base)
    addr = base + page
    got = libc.mmap(ctypes.c_void_p(addr), length, 1 | 2, map_private_anonymous | map_fixed, -1, 0)
    if not got or int(got) != addr:
        libc.munmap(ctypes.c_void_p(base), reserve_len)
        raise AttributionError(f"anonymous fixed mmap failed: errno {ctypes.get_errno()}")
    try:
        entries = parse_proc_smaps("self")
        entry = next((e for e in entries if e.start == addr and e.end == addr + length), None)
        if entry is None:
            raise AttributionError("anonymous control VMA does not exactly match requested mmap range")
        for i in range(16):
            ctypes.memset(addr + i * page, 1, 1)
        entries = parse_proc_smaps("self")
        entry = next((e for e in entries if e.start == addr and e.end == addr + length), None)
        if entry is None:
            raise AttributionError("anonymous control mapping disappeared")
        resident = pagemap_resident_bytes([(addr, addr + length)])
        return {
            "virtual_bytes": length,
            "touched_bytes": length,
            "smaps_rss_bytes": entry.kb("Rss"),
            "pagemap_present_bytes": resident,
            "private_dirty_bytes": entry.kb("Private_Dirty"),
            "anonymous_bytes": entry.kb("Anonymous"),
            "pagemap_minus_smaps_rss_bytes": resident - entry.kb("Rss"),
        }
    finally:
        libc.munmap(ctypes.c_void_p(base), reserve_len)


def _touch_shared_block(path: str, *, dirty: bool) -> tuple[int, mmap.mmap]:
    page = os.sysconf("SC_PAGE_SIZE")
    fd = os.open(path, os.O_RDWR)
    mm = mmap.mmap(fd, 128 * page, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    for i in range(32, 48):
        _ = mm[i * page]
    if dirty:
        for i in range(40, 44):
            mm[i * page] = 1
    return fd, mm


def _child_mode(path: str) -> None:
    fd, mm = _touch_shared_block(path, dirty=False)
    print("ready", flush=True)
    time.sleep(10)
    mm.close()
    os.close(fd)


def _make_file(path: Path, pages: int) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    with open(path, "wb") as f:
        f.write(os.urandom(pages * page))
        f.flush()
        os.fsync(f.fileno())


def shared_control(tmp: Path, page: int) -> dict:
    path = tmp / "shared-control.bin"
    _make_file(path, 128)
    code = f"import sys;sys.path.insert(0,{str(Path(__file__).parent)!r});import measure_file_backed_attribution as m;m._child_mode(sys.argv[1])"
    proc = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        if line != "ready":
            stderr = proc.stderr.read() if proc.stderr else ""
            raise AttributionError(f"shared child failed to initialize: {line} {stderr}")
        fd, mm = _touch_shared_block(str(path), dirty=True)
        summary = target_summary_with_pagemap(str(path))
        mm.close()
        os.close(fd)
        intended_touched = 16 * page
        intended_dirty = 4 * page
        summary["intended_unique_touched_bytes"] = intended_touched
        summary["intended_dirty_bytes"] = intended_dirty
        summary["fault_around_or_overlap_amplification_bytes"] = max(0, summary["rss_bytes"] - intended_touched)
        summary["control_status"] = "PASS_SHARED_CATEGORIES_PRESENT" if summary["shared_clean_bytes"] + summary["shared_dirty_bytes"] > 0 and summary["shared_dirty_bytes"] >= intended_dirty else "FAIL_SHARED_CATEGORY_CONTROL"
        return summary
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def private_file_control(tmp: Path, page: int) -> dict:
    path = tmp / "private-control.bin"
    _make_file(path, 128)
    fd = os.open(path, os.O_RDWR)
    mm = mmap.mmap(fd, 128 * page, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    for i in range(32, 48):
        _ = mm[i * page]
    for i in range(40, 44):
        mm[i * page] = 1
    summary = target_summary_with_pagemap(str(path))
    summary["intended_unique_touched_bytes"] = 16 * page
    summary["intended_dirty_bytes"] = 4 * page
    summary["fault_around_or_overlap_amplification_bytes"] = max(0, summary["rss_bytes"] - 16 * page)
    summary["control_status"] = "PASS_PRIVATE_COPY_ANONYMOUS_SEPARATION" if summary["anonymous_bytes_inside_file_mappings"] >= 4 * page and summary["private_dirty_bytes"] >= 4 * page else "FAIL_PRIVATE_CATEGORY_CONTROL"
    mm.close()
    os.close(fd)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if not sys.platform.startswith("linux"):
        raise AttributionError("synthetic measurement control currently requires Linux")
    page = os.sysconf("SC_PAGE_SIZE")
    with tempfile.TemporaryDirectory(prefix="boom-fileattr-") as td:
        tmp = Path(td)
        result = {
            "schema": "boom.file_backed_attribution.measurement.v1",
            "platform": sys.platform,
            "page_size_bytes": page,
            "anonymous_control": anonymous_control(page),
            "shared_file_control": shared_control(tmp, page),
            "private_file_control": private_file_control(tmp, page),
        }
    checks = [
        result["anonymous_control"]["pagemap_minus_smaps_rss_bytes"] == 0,
        result["shared_file_control"]["pagemap_minus_smaps_rss_bytes"] == 0,
        result["private_file_control"]["pagemap_minus_smaps_rss_bytes"] == 0,
        result["shared_file_control"]["control_status"].startswith("PASS"),
        result["private_file_control"]["control_status"].startswith("PASS"),
    ]
    result["status"] = "PASS_LINUX_FILE_BACKED_ATTRIBUTION_CONTROL" if all(checks) else "FAIL_LINUX_FILE_BACKED_ATTRIBUTION_CONTROL"
    result["limitations"] = [
        "smaps Rss includes fault-around pages and overlap from the shared child; exact measured bytes are reported, but touched-byte intent is not a strict allocation contract",
        "pagemap equality validates parser/control consistency for present pages, not kernel page-cache ownership",
        "unmapped file page-cache pages remain kernel/global memory and are deliberately not attributed to this process",
        "Pss depends on the number of sharing processes and changes across environments",
    ]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "output": str(out)}, sort_keys=True))
    return 0 if all(checks) else 2


if __name__ == "__main__":
    raise SystemExit(main())
