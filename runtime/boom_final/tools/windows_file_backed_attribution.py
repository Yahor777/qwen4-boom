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
        "status": "UNVALIDATED_WINDOWS_PROTOTYPE_NOT_EXECUTED_ON_WINDOWS",
        "supported_api_inputs": [
            "VirtualQuery/MEMORY_BASIC_INFORMATION Type separates MEM_PRIVATE from MEM_MAPPED/MEM_IMAGE",
            "kernel32 K32QueryWorkingSetEx/PSAPI_WORKING_SET_EX_INFORMATION detects resident valid pages in the process working set",
            "K32GetMappedFileNameW can associate MEM_MAPPED regions with a file object when access and naming permit",
        ],
        "attribution_boundary": "resident MEM_PRIVATE is private process memory; resident MEM_MAPPED/MEM_IMAGE is file-backed candidate memory; nonresident system cache remains global/non-attributable",
        "uncertainties_requiring_windows_validation": [
            "exact bit layout and share-count semantics of PSAPI_WORKING_SET_EX_INFORMATION on the target Windows version",
            "GetMappedFileNameW device-path normalization and access failure modes",
            "large pages, AWE/locked pages, image section sharing and memory-mapped pagefile-backed sections",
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
