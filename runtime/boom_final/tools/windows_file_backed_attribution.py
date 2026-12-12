#!/usr/bin/env python3
"""Implementable but unvalidated Windows file-backed working-set prototype.

This module is intentionally not executed in Linux CI. It uses documented Windows
APIs and exposes the same attribution boundary as the Linux control: MEM_PRIVATE
bytes are private process memory, MEM_MAPPED/MEM_IMAGE resident bytes are
file-backed candidate bytes, and unmapped system cache bytes are not per-process
attributable. Share-count decoding of QueryWorkingSetEx is marked uncertain and
must be validated on Windows before use as a strict gate.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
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


def implementation_contract() -> dict:
    return {
        "status": "WINDOWS_PROTOTYPE_SYNTHETIC_AND_SINGLE_LIVE_LLAMA_VALIDATED_NOT_STRICT_GATE",
        "supported_api_inputs": [
            "VirtualQuery/MEMORY_BASIC_INFORMATION Type separates MEM_PRIVATE from MEM_MAPPED/MEM_IMAGE",
            "kernel32 K32QueryWorkingSetEx/PSAPI_WORKING_SET_EX_INFORMATION detects resident valid pages in the process working set",
            "K32GetMappedFileNameW can associate MEM_MAPPED regions with a file object when access and naming permit",
        ],
        "attribution_boundary": "resident MEM_PRIVATE is private process memory; resident MEM_MAPPED/MEM_IMAGE is file-backed candidate memory; nonresident system cache remains global/non-attributable",
        "uncertainties_requiring_windows_validation": [
            "share-count semantics of PSAPI_WORKING_SET_EX_INFORMATION remain unused/unproven; resident-valid attribution was validated on one target Windows machine",
            "GetMappedFileNameW device-path normalization was validated for one ordinary E: path but not all failure modes/filesystems",
            "large pages, AWE/locked pages, image section sharing, memory-mapped pagefile-backed sections, and non-4096-byte page assumptions",
        ],
    }


def dos_device_map() -> dict:
    """Map NT device prefixes such as \\Device\\HarddiskVolume2 to drive prefixes."""
    if sys.platform != "win32":
        return {}
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    out = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        drive = f"{letter}:"
        buf = ctypes.create_unicode_buffer(1024)
        n = kernel32.QueryDosDeviceW(drive, buf, len(buf))
        if n:
            out[buf.value.rstrip("\x00")] = drive
    return out


def normalize_mapped_path(path: str, devices: dict | None = None) -> str:
    devices = devices or dos_device_map()
    for dev, drive in sorted(devices.items(), key=lambda kv: -len(kv[0])):
        if path.startswith(dev):
            return drive + path[len(dev):]
    return path


def mapped_file_name(kernel32, handle, address: int) -> str:
    buf = ctypes.create_unicode_buffer(32768)
    n = kernel32.K32GetMappedFileNameW(handle, ctypes.c_void_p(address), buf, len(buf))
    if not n:
        return ""
    return buf.value


def scan_process_memory(pid: int, *, max_regions: int = 4096, target_path: str = "") -> dict:
    if sys.platform != "win32":
        raise WindowsAttributionError("Windows attribution prototype is implementable but cannot execute on this platform")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        raise WindowsAttributionError(f"OpenProcess failed: {ctypes.get_last_error()}")
    try:
        totals = {
            "private_committed_bytes": 0,
            "mapped_committed_bytes": 0,
            "image_committed_bytes": 0,
            "resident_mapped_or_image_bytes": 0,
            "resident_private_bytes": 0,
            "query_errors": 0,
            "target_resident_mapped_or_image_bytes": 0,
            "target_committed_mapped_or_image_bytes": 0,
            "target_mapping_regions": 0,
            "target_path": target_path,
        }
        devices = dos_device_map()
        target_norm = target_path.lower().replace("/", "\\") if target_path else ""
        address = 0
        regions = 0
        mbi = MEMORY_BASIC_INFORMATION()
        page_size = 4096
        while regions < max_regions:
            got = kernel32.VirtualQueryEx(handle, ctypes.c_void_p(address), ctypes.byref(mbi), ctypes.sizeof(mbi))
            if not got:
                break
            if mbi.State == MEM_COMMIT:
                if mbi.Type == MEM_PRIVATE:
                    totals["private_committed_bytes"] += int(mbi.RegionSize)
                elif mbi.Type == MEM_MAPPED:
                    totals["mapped_committed_bytes"] += int(mbi.RegionSize)
                elif mbi.Type == MEM_IMAGE:
                    totals["image_committed_bytes"] += int(mbi.RegionSize)
                is_target = False
                if target_path and mbi.Type in (MEM_MAPPED, MEM_IMAGE):
                    name = normalize_mapped_path(mapped_file_name(kernel32, handle, int(mbi.BaseAddress or 0)), devices).lower().replace("/", "\\")
                    is_target = bool(name and (name == target_norm or name.endswith(target_norm.lower()) or target_norm.lower().endswith(name)))
                    if is_target:
                        totals["target_mapping_regions"] += 1
                        totals["target_committed_mapped_or_image_bytes"] += int(mbi.RegionSize)
                for page in range(int(mbi.BaseAddress or 0), int(mbi.BaseAddress or 0) + int(mbi.RegionSize), page_size):
                    ws = PSAPI_WORKING_SET_EX_INFORMATION(VirtualAddress=page)
                    ok = kernel32.K32QueryWorkingSetEx(handle, ctypes.byref(ws), ctypes.sizeof(ws))
                    if not ok:
                        totals["query_errors"] += 1
                        continue
                    valid = bool(ws.VirtualAttributes & 1)
                    if valid:
                        if mbi.Type == MEM_PRIVATE:
                            totals["resident_private_bytes"] += page_size
                        elif mbi.Type in (MEM_MAPPED, MEM_IMAGE):
                            totals["resident_mapped_or_image_bytes"] += page_size
                            if is_target:
                                totals["target_resident_mapped_or_image_bytes"] += page_size
            address = int(mbi.BaseAddress or 0) + int(mbi.RegionSize)
            regions += 1
            if address <= 0:
                break
        totals.update(implementation_contract())
        return totals
    finally:
        kernel32.CloseHandle(handle)


def query_working_set_pages(kernel32, handle, initial_pages: int = 8192) -> set[int]:
    """Return resident virtual page numbers using the batch working-set API."""
    capacity = max(1024, int(initial_pages))
    for _ in range(8):
        arr = (ctypes.c_size_t * (capacity + 1))()
        nbytes = ctypes.sizeof(arr)
        if kernel32.K32QueryWorkingSet(handle, arr, nbytes):
            count = int(arr[0])
            return {int(arr[i + 1]) >> 12 for i in range(min(count, capacity))}
        capacity *= 2
    raise WindowsAttributionError("K32QueryWorkingSet failed after growing the output buffer")


def scan_process_memory_fast(pid: int, *, max_regions: int = 20000, target_path: str = "") -> dict:
    """Scan committed region types once and intersect mapped target ranges with the batch working set."""
    if sys.platform != "win32":
        raise WindowsAttributionError("Windows attribution prototype is implementable but cannot execute on this platform")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        raise WindowsAttributionError(f"OpenProcess failed: {ctypes.get_last_error()}")
    try:
        totals = {
            "private_committed_bytes": 0,
            "mapped_committed_bytes": 0,
            "image_committed_bytes": 0,
            "target_committed_mapped_or_image_bytes": 0,
            "target_mapping_regions": 0,
            "target_path": target_path,
        }
        devices = dos_device_map()
        target_norm = target_path.lower().replace("/", "\\") if target_path else ""
        ranges = []
        address = 0
        regions = 0
        mbi = MEMORY_BASIC_INFORMATION()
        while regions < max_regions:
            got = kernel32.VirtualQueryEx(handle, ctypes.c_void_p(address), ctypes.byref(mbi), ctypes.sizeof(mbi))
            if not got:
                break
            if mbi.State == MEM_COMMIT:
                if mbi.Type == MEM_PRIVATE:
                    totals["private_committed_bytes"] += int(mbi.RegionSize)
                elif mbi.Type == MEM_MAPPED:
                    totals["mapped_committed_bytes"] += int(mbi.RegionSize)
                elif mbi.Type == MEM_IMAGE:
                    totals["image_committed_bytes"] += int(mbi.RegionSize)
                if target_path and mbi.Type in (MEM_MAPPED, MEM_IMAGE):
                    name = normalize_mapped_path(mapped_file_name(kernel32, handle, int(mbi.BaseAddress or 0)), devices).lower().replace("/", "\\")
                    if name and (name == target_norm or name.endswith(target_norm) or target_norm.endswith(name)):
                        start = int(mbi.BaseAddress or 0); end = start + int(mbi.RegionSize)
                        ranges.append((start, end))
                        totals["target_mapping_regions"] += 1
                        totals["target_committed_mapped_or_image_bytes"] += int(mbi.RegionSize)
            address = int(mbi.BaseAddress or 0) + int(mbi.RegionSize)
            regions += 1
            if address <= 0:
                break
        pages = query_working_set_pages(kernel32, handle)
        # Re-scan region types once, then classify each resident page by binary search.
        import bisect
        committed = []
        address = 0; regions = 0
        while regions < max_regions:
            got = kernel32.VirtualQueryEx(handle, ctypes.c_void_p(address), ctypes.byref(mbi), ctypes.sizeof(mbi))
            if not got:
                break
            if mbi.State == MEM_COMMIT:
                start = int(mbi.BaseAddress or 0); end = start + int(mbi.RegionSize)
                is_target = any(start < re and end > rs for rs, re in ranges)
                committed.append((start, end, int(mbi.Type), is_target))
            address = int(mbi.BaseAddress or 0) + int(mbi.RegionSize)
            regions += 1
            if address <= 0:
                break
        starts = [x[0] for x in committed]
        resident_private = 0
        resident_mapped_or_image = 0
        target_resident = 0
        resident_unclassified = 0
        for pg in sorted(pages):
            addr = pg * 4096
            i = bisect.bisect_right(starts, addr) - 1
            if i >= 0 and committed[i][0] <= addr < committed[i][1]:
                typ = committed[i][2]
                if typ == MEM_PRIVATE:
                    resident_private += 4096
                elif typ in (MEM_MAPPED, MEM_IMAGE):
                    resident_mapped_or_image += 4096
                    if committed[i][3]:
                        target_resident += 4096
            else:
                resident_unclassified += 4096
        totals.update({
            "working_set_page_count": len(pages),
            "resident_private_bytes": resident_private,
            "resident_mapped_or_image_bytes": resident_mapped_or_image,
            "resident_unclassified_bytes": resident_unclassified,
            "target_resident_mapped_or_image_bytes": target_resident,
        })
        totals.update(implementation_contract())
        return totals
    finally:
        kernel32.CloseHandle(handle)
