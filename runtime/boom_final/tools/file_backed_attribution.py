#!/usr/bin/env python3
"""Linux smaps/pagemap file-backed memory attribution controls.

The key attribution distinction is not merely private vs shared RSS. A
MAP_PRIVATE dirty copy is counted in Private_Dirty and Anonymous even though the
mapping has a file pathname; those bytes are private anonymous memory, not
resident file-backed model pages. Conversely, non-anonymous resident bytes under
file mappings are process-attributable file-backed pages, while cache pages not
mapped into the process remain kernel/global page cache and are not attributed here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Iterable


class AttributionError(RuntimeError):
    pass


_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+([0-9a-f]+)\s+(\S+)\s+(\d+)\s*(.*)$")
_FIELD = re.compile(r"^([A-Za-z0-9_]+):\s+(\d+)\s+kB$")


@dataclass
class SmapsEntry:
    start: int
    end: int
    perms: str
    offset: int
    path: str
    fields: dict[str, int] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return self.end - self.start

    @property
    def file_backed(self) -> bool:
        return bool(self.path) and not self.path.startswith("[")

    def kb(self, name: str) -> int:
        return self.fields.get(name, 0) * 1024


@dataclass
class AttributionSummary:
    entries: list[SmapsEntry]
    target_path: str = ""

    def selected(self) -> list[SmapsEntry]:
        if not self.target_path:
            return list(self.entries)
        target = os.path.realpath(self.target_path)
        return [e for e in self.entries if e.file_backed and os.path.realpath(e.path) == target]

    def total(self, name: str, entries: Iterable[SmapsEntry] | None = None) -> int:
        return sum(e.kb(name) for e in (self.selected() if entries is None else entries))

    def as_dict(self) -> dict:
        sel = self.selected()
        all_entries = self.entries
        anonymous_mappings = [e for e in all_entries if not e.file_backed]
        rss = sum(e.kb("Rss") for e in sel)
        anon = sum(e.kb("Anonymous") for e in sel)
        return {
            "target_path": self.target_path,
            "mapping_count": len(sel),
            "virtual_bytes": sum(e.size for e in sel),
            "rss_bytes": rss,
            "pss_bytes": sum(e.kb("Pss") for e in sel),
            "shared_clean_bytes": sum(e.kb("Shared_Clean") for e in sel),
            "shared_dirty_bytes": sum(e.kb("Shared_Dirty") for e in sel),
            "private_clean_bytes": sum(e.kb("Private_Clean") for e in sel),
            "private_dirty_bytes": sum(e.kb("Private_Dirty") for e in sel),
            "anonymous_bytes_inside_file_mappings": anon,
            "estimated_resident_file_backed_bytes": max(0, rss - anon),
            "process_file_mapping_rss_bytes": sum(e.kb("Rss") for e in all_entries if e.file_backed),
            "process_nonfile_mapping_rss_bytes": sum(e.kb("Rss") for e in anonymous_mappings),
            "process_anonymous_field_bytes": sum(e.kb("Anonymous") for e in all_entries),
            "attribution_boundary": "rss minus the Anonymous field estimates resident file-backed pages for target mappings; Anonymous bytes under MAP_PRIVATE mappings are private copies, and unmapped page-cache pages are not per-process attributable",
        }


def parse_smaps_text(text: str, *, strict: bool = True) -> list[SmapsEntry]:
    entries: list[SmapsEntry] = []
    cur: SmapsEntry | None = None
    for lineno, line in enumerate(text.splitlines(), 1):
        m = _HEADER.match(line)
        if m:
            start = int(m.group(1), 16)
            end = int(m.group(2), 16)
            if end <= start:
                raise AttributionError(f"malformed smaps header at line {lineno}: end <= start")
            cur = SmapsEntry(start=start, end=end, perms=m.group(3), offset=int(m.group(4), 16), path=m.group(7).strip())
            entries.append(cur)
            continue
        fm = _FIELD.match(line)
        if fm:
            if cur is None:
                raise AttributionError(f"smaps field before first header at line {lineno}")
            name, value = fm.group(1), int(fm.group(2))
            if name in cur.fields:
                raise AttributionError(f"duplicate smaps field {name} at line {lineno}")
            cur.fields[name] = value
            continue
        if line.startswith("VmFlags:") or re.match(r"^[A-Za-z0-9_]+:\s+\d+$", line):
            continue
        if strict and line.strip():
            raise AttributionError(f"malformed smaps line {lineno}: {line[:80]}")
    for i, e in enumerate(entries):
        rss = e.fields.get("Rss")
        parts = sum(e.fields.get(x, 0) for x in ("Shared_Clean", "Shared_Dirty", "Private_Clean", "Private_Dirty"))
        if strict and rss is not None and rss != parts:
            raise AttributionError(f"smaps Rss invariant violation in mapping {i}: Rss={rss} kB parts={parts} kB")
    return entries


def parse_proc_smaps(pid: int | str = "self") -> list[SmapsEntry]:
    return parse_smaps_text(Path(f"/proc/{pid}/smaps").read_text())


def summarize_process(pid: int | str = "self", target_path: str = "") -> AttributionSummary:
    return AttributionSummary(parse_proc_smaps(pid), target_path)


def mapping_ranges(entries: list[SmapsEntry], target_path: str) -> list[tuple[int, int]]:
    target = os.path.realpath(target_path)
    return [(e.start, e.end) for e in entries if e.file_backed and os.path.realpath(e.path) == target]


def pagemap_resident_bytes(ranges: list[tuple[int, int]], *, page_size: int | None = None, pid: int | str = "self") -> int:
    """Count present pages in own process via /proc/pid/pagemap bit 63.

    PFN bits may be hidden without privilege, but the present bit is sufficient for
    this control. This counts resident page-table pages, including fault-around
    amplification, which is exactly what smaps Rss also counts.
    """
    if pid != "self" and str(pid) != str(os.getpid()):
        raise AttributionError("pagemap control is implemented only for the current process")
    page_size = page_size or os.sysconf("SC_PAGE_SIZE")
    total = 0
    try:
        fd = os.open(f"/proc/{pid}/pagemap", os.O_RDONLY)
    except OSError as exc:
        raise AttributionError(f"cannot open pagemap: {exc}") from exc
    try:
        for start, end in ranges:
            if start % page_size or end % page_size:
                raise AttributionError("mapping range is not page aligned")
            for addr in range(start, end, page_size):
                raw = os.pread(fd, 8, (addr // page_size) * 8)
                if len(raw) != 8:
                    raise AttributionError("short pagemap read")
                if int.from_bytes(raw, "little") & (1 << 63):
                    total += page_size
    finally:
        os.close(fd)
    return total


def target_summary_with_pagemap(target_path: str) -> dict:
    entries = parse_proc_smaps("self")
    summary = AttributionSummary(entries, target_path).as_dict()
    ranges = mapping_ranges(entries, target_path)
    summary["pagemap_present_bytes"] = pagemap_resident_bytes(ranges)
    summary["pagemap_minus_smaps_rss_bytes"] = summary["pagemap_present_bytes"] - summary["rss_bytes"]
    return summary
