#!/usr/bin/env python3
"""Implementable but unvalidated Windows memory attribution prototype.

Separates MEM_PRIVATE commit/working-set bytes from resident MEM_MAPPED/MEM_IMAGE
file-backed bytes. This distinction is necessary for lazy model mappings versus
private driver allocations, but it is not sufficient to label which private bytes
belong to a Vulkan driver. Nonresident system cache remains non-attributable.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys


class WindowsAttributionError(RuntimeError):
    pass


MEM_COMMIT = 0x1000
MEM_PRIVATE = 0x20000
MEM_MAPPED = 0x40000
MEM_IMAGE = 0x1000000
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010


class MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wintypes.DWORD),
        ("PartitionId", wintypes.WORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wintypes.DWORD),
        ("Protect", wintypes.DWORD),
        ("Type", wintypes.DWORD),
    ]


class PSAPI_WORKING_SET_EX_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("VirtualAddress", ctypes.c_void_p),
        ("VirtualAttributes", ctypes.c_size_t),
    ]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def implementation_contract() -> dict:
    return {
        "status": "WINDOWS_PROTOTYPE_SYNTHETIC_AND_SINGLE_LIVE_LLAMA_VALIDATED_NOT_STRICT_GATE",
        "supported_api_inputs": [
            "VirtualQueryEx/MEMORY_BASIC_INFORMATION Type separates MEM_PRIVATE from MEM_MAPPED/MEM_IMAGE",
            "K32QueryWorkingSetEx/PSAPI_WORKING_SET_EX_INFORMATION detects resident valid pages in the process working set",
            "K32GetMappedFileNameW can associate MEM_MAPPED regions with a file object when access and naming permit",
            "K32GetProcessMemoryInfo supplies same-instant WorkingSetSize and PrivateUsage for consistency controls",
        ],
        "attribution_boundary": "resident MEM_PRIVATE is private process memory; resident MEM_MAPPED/MEM_IMAGE is file-backed candidate memory; nonresident system cache remains global/non-attributable",
        "vulkan_driver_boundary": "private commit can contain Vulkan user-mode driver allocations, but MEM_PRIVATE alone cannot prove which bytes are Vulkan; use backend/Vulkan memory-object instrumentation or validated vendor telemetry for exact VRAM attribution",
        "uncertainties_requiring_windows_validation": [
            "ShareCount is saturated at 7 and Shared means sharable rather than currently shared; validate actual ownership semantics on target Windows",
            "GetMappedFileNameW device-path normalization and access failure modes",
            "large pages, AWE/locked pages, image section sharing and memory-mapped pagefile-backed sections",
        ],
    }


def _dos_device_map(kernel32) -> dict[str, str]:
    result = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        buf = ctypes.create_unicode_buffer(1024)
        got = kernel32.QueryDosDeviceW(f"{letter}:", buf, len(buf))
        if got:
            result[buf.value.rstrip("\\").upper()] = f"{letter}:"
    return result


def _normalize_device_path(path: str, devices: dict[str, str]) -> str:
    upper = path.upper()
    best = ""
    replacement = ""
    for device, drive in devices.items():
        if upper.startswith(device.upper()) and len(device) > len(best):
            best = device
            replacement = drive
    if best:
        return replacement + path[len(best):]
    return path


def _psapi_func(psapi, kernel32, name: str):
    for candidate in (f"K32{name}", name):
        func = getattr(psapi, candidate, None) or getattr(kernel32, candidate, None)
        if func is not None:
            return func
    raise WindowsAttributionError(f"required Windows API {name} is unavailable")


def scan_process_memory(pid: int, *, target_paths: list[str] | None = None, max_regions: int = 8192, max_committed_pages: int = 8_000_000, chunk_pages: int = 1024) -> dict:
    if sys.platform != "win32":
        raise WindowsAttributionError("Windows attribution prototype is implementable but cannot execute on this platform")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    query_working_set_ex = _psapi_func(psapi, kernel32, "QueryWorkingSetEx")
    get_mapped_file_name = _psapi_func(psapi, kernel32, "GetMappedFileNameW")
    get_process_memory_info = _psapi_func(psapi, kernel32, "GetProcessMemoryInfo")
    handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        raise WindowsAttributionError(f"OpenProcess failed: {ctypes.get_last_error()}")
    target_norm = [os.path.normcase(os.path.normpath(os.path.abspath(p))) for p in (target_paths or [])]
    devices = _dos_device_map(kernel32)
    try:
        counters = PROCESS_MEMORY_COUNTERS_EX(ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX))
        memory_counters = {}
        if get_process_memory_info(handle, ctypes.byref(counters), ctypes.sizeof(counters)):
            memory_counters = {
                "working_set_bytes": int(counters.WorkingSetSize),
                "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
                "private_usage_bytes": int(counters.PrivateUsage),
                "pagefile_usage_bytes": int(counters.PagefileUsage),
            }
        totals = {
            "private_committed_bytes": 0,
            "mapped_committed_bytes": 0,
            "image_committed_bytes": 0,
            "other_committed_bytes": 0,
            "resident_private_bytes": 0,
            "resident_mapped_bytes": 0,
            "resident_image_bytes": 0,
            "resident_other_bytes": 0,
            "resident_shared_file_backed_bytes": 0,
            "resident_sharable_file_backed_bytes": 0,
            "resident_nonshared_file_backed_bytes": 0,
            "queried_pages": 0,
            "valid_pages": 0,
            "query_errors": 0,
        }
        target_totals = {
            "matched_committed_bytes": 0,
            "matched_resident_bytes": 0,
            "matched_regions": 0,
        }
        region_rows = []
        address = 0
        regions = 0
        partial_reason = ""
        while regions < max_regions:
            mbi = MEMORY_BASIC_INFORMATION()
            got = kernel32.VirtualQueryEx(handle, ctypes.c_void_p(address), ctypes.byref(mbi), ctypes.sizeof(mbi))
            if not got:
                break
            base = int(mbi.BaseAddress or 0)
            size = int(mbi.RegionSize)
            if size <= 0 or base + size <= address:
                partial_reason = "virtual query address did not advance"
                break
            address = base + size
            regions += 1
            if mbi.State != MEM_COMMIT:
                continue
            pages = (size + 4095) // 4096
            if totals["queried_pages"] + pages > max_committed_pages:
                partial_reason = "max_committed_pages reached"
                break
            mapped_name = ""
            if mbi.Type in (MEM_MAPPED, MEM_IMAGE):
                buf = ctypes.create_unicode_buffer(2048)
                got_name = get_mapped_file_name(handle, ctypes.c_void_p(base), buf, len(buf))
                if got_name:
                    mapped_name = _normalize_device_path(buf.value, devices)
            normalized_mapped = os.path.normcase(os.path.normpath(mapped_name)) if mapped_name else ""
            matched = bool(target_norm) and bool(normalized_mapped) and any(
                normalized_mapped == t or normalized_mapped.startswith(t.rstrip("\\/") + os.sep)
                for t in target_norm
            )
            type_name = {MEM_PRIVATE: "private", MEM_MAPPED: "mapped", MEM_IMAGE: "image"}.get(mbi.Type, "other")
            if type_name == "private":
                totals["private_committed_bytes"] += size
            elif type_name == "mapped":
                totals["mapped_committed_bytes"] += size
            elif type_name == "image":
                totals["image_committed_bytes"] += size
            else:
                totals["other_committed_bytes"] += size
            if matched:
                target_totals["matched_committed_bytes"] += size
                target_totals["matched_regions"] += 1
            resident_bytes = 0
            shared_resident = 0
            sharable_resident = 0
            for chunk_start in range(base, base + size, chunk_pages * 4096):
                addrs = list(range(chunk_start, min(base + size, chunk_start + chunk_pages * 4096), 4096))
                arr_type = PSAPI_WORKING_SET_EX_INFORMATION * len(addrs)
                arr = arr_type()
                for i, page_addr in enumerate(addrs):
                    arr[i].VirtualAddress = page_addr
                ok = query_working_set_ex(handle, arr, ctypes.sizeof(arr))
                if not ok:
                    totals["query_errors"] += len(addrs)
                    continue
                for item in arr:
                    totals["queried_pages"] += 1
                    flags = int(item.VirtualAttributes)
                    if not (flags & 1):
                        continue
                    totals["valid_pages"] += 1
                    resident_bytes += 4096
                    if flags & (1 << 15):
                        sharable_resident += 4096
                    if ((flags >> 1) & 0x7) > 1:
                        shared_resident += 4096
            if type_name == "private":
                totals["resident_private_bytes"] += resident_bytes
            elif type_name == "mapped":
                totals["resident_mapped_bytes"] += resident_bytes
            elif type_name == "image":
                totals["resident_image_bytes"] += resident_bytes
            else:
                totals["resident_other_bytes"] += resident_bytes
            if type_name in ("mapped", "image"):
                totals["resident_shared_file_backed_bytes"] += shared_resident
                totals["resident_sharable_file_backed_bytes"] += sharable_resident
                totals["resident_nonshared_file_backed_bytes"] += resident_bytes - shared_resident
            if matched:
                target_totals["matched_resident_bytes"] += resident_bytes
            if len(region_rows) < 512:
                region_rows.append({"base_hex": hex(base), "size_bytes": size, "type": type_name, "resident_bytes": resident_bytes, "path": mapped_name, "target_matched": matched})
        else:
            partial_reason = "max_regions reached"
        file_committed = totals["mapped_committed_bytes"] + totals["image_committed_bytes"]
        file_resident = totals["resident_mapped_bytes"] + totals["resident_image_bytes"]
        totals.update({
            "file_backed_committed_bytes": file_committed,
            "file_backed_resident_estimate_bytes": file_resident,
            "private_nonresident_commit_bytes": max(0, totals["private_committed_bytes"] - totals["resident_private_bytes"]),
            "file_backed_nonresident_commit_bytes": max(0, file_committed - file_resident),
        })
        return {
            **implementation_contract(),
            "schema": "qwen4boom.windows-memory-attribution-scan.v1",
            "status": "PARTIAL_SCAN_" + partial_reason if partial_reason else "COMPLETE_SCAN_WINDOWS_PROTOTYPE_NOT_STRICT_GATE",
            "pid": pid,
            "process_memory_counters": memory_counters,
            "totals": totals,
            "target": {"filters": target_paths or [], **target_totals},
            "regions_sample_first_512": region_rows,
        }
    finally:
        kernel32.CloseHandle(handle)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-path", action="append", default=[])
    ap.add_argument("--max-regions", type=int, default=8192)
    ap.add_argument("--max-committed-pages", type=int, default=8_000_000)
    args = ap.parse_args()
    result = scan_process_memory(args.pid, target_paths=args.target_path, max_regions=args.max_regions, max_committed_pages=args.max_committed_pages)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "output": str(out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
