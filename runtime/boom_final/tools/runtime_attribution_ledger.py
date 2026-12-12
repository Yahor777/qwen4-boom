#!/usr/bin/env python3
"""Combine resource-guard telemetry with a memory-attribution scan.

This ledger deliberately separates commit charge, process working set, private
resident memory, resident file-backed memory and non-attributable global page
cache. It does not infer Vulkan ownership from MEM_PRIVATE alone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


class LedgerError(RuntimeError):
    pass


def _load(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except Exception as exc:
        raise LedgerError(f"cannot load {path}: {exc}") from exc


def build_ledger(guard: dict, scan: dict) -> dict:
    peak = guard.get("peak") or {}
    totals = scan.get("totals") or {}
    counters = scan.get("process_memory_counters") or {}
    resident_private = int(totals.get("resident_private_bytes", 0))
    resident_file = int(totals.get("file_backed_resident_estimate_bytes", 0))
    resident_other = int(totals.get("resident_other_bytes", 0))
    resident_scanned = resident_private + resident_file + resident_other
    scan_ws = int(counters.get("working_set_bytes", 0))
    scan_private_usage = int(counters.get("private_usage_bytes", 0))
    committed_private = int(totals.get("private_committed_bytes", 0))
    committed_file = int(totals.get("file_backed_committed_bytes", 0))
    consistency = {
        "scan_working_set_minus_scanned_resident_bytes": scan_ws - resident_scanned if scan_ws else None,
        "scan_private_usage_minus_private_committed_bytes": scan_private_usage - committed_private if scan_private_usage else None,
    }
    consistency_ok = (
        scan["status"].startswith("COMPLETE_SCAN")
        and consistency["scan_working_set_minus_scanned_resident_bytes"] is not None
        and abs(consistency["scan_working_set_minus_scanned_resident_bytes"]) <= 16 * 1024 * 1024
        and consistency["scan_private_usage_minus_private_committed_bytes"] is not None
        and abs(consistency["scan_private_usage_minus_private_committed_bytes"]) <= 64 * 1024 * 1024
    )
    ledger = {
        "schema": "qwen4boom.runtime-attribution-ledger.v1",
        "status": "PASS_SCAN_INTERNAL_CONSISTENCY_NOT_STRICT_GATE" if consistency_ok else "INCONCLUSIVE_SCAN_CONSISTENCY_OR_WINDOWS_VALIDATION_MISSING",
        "guard_peak_context": {
            "rss_bytes": int(peak.get("rss_bytes", 0)),
            "private_bytes": int(peak.get("private_bytes", 0)),
            "warning": "guard peak is time-separated from scan unless probe was captured at the same controlled point; do not subtract peak and scan values as exact accounting",
        },
        "scan_point": {
            "working_set_bytes": scan_ws,
            "private_usage_bytes": scan_private_usage,
            "scanned_resident_total_bytes": resident_scanned,
            "resident_private_bytes": resident_private,
            "resident_file_backed_bytes": resident_file,
            "resident_other_bytes": resident_other,
            "private_committed_bytes": committed_private,
            "file_backed_committed_bytes": committed_file,
        },
        "separation": {
            "private_nonresident_commit_bytes": int(totals.get("private_nonresident_commit_bytes", 0)),
            "file_backed_nonresident_commit_bytes": int(totals.get("file_backed_nonresident_commit_bytes", 0)),
            "file_backed_resident_shared_bytes": int(totals.get("resident_shared_file_backed_bytes", 0)),
            "file_backed_resident_nonshared_bytes": int(totals.get("resident_nonshared_file_backed_bytes", 0)),
            "unmapped_system_cache_bytes": "not per-process attributable",
        },
        "vulkan_driver_boundary": {
            "private_commit_is_candidate_not_proof": True,
            "required_for_exact_vram": "backend/Vulkan memory-object instrumentation or validated vendor per-process device-memory telemetry",
            "must_not_do": "do not count MEM_PRIVATE as either RAM or VRAM solely because a Vulkan backend is active",
        },
        "strict_gate_rule": {
            "ram_candidate_bytes": resident_private + resident_file + resident_other,
            "ram_candidate_rule": "same-instant scanned process resident bytes are the process-attributable RAM candidate; shared file-backed pages still need ownership/Pss policy and unmapped page cache remains excluded unless globally attributed by policy",
            "not_final_gate": "requires validated Windows scan, synchronized capture, runtime token control, VRAM/backend object attribution, physical disk/core telemetry and 10-request/context quality evidence",
        },
        "consistency": consistency,
        "scan_status": scan.get("status"),
    }
    return ledger


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    result = build_ledger(_load(args.guard), _load(args.scan))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "output": str(out)}, sort_keys=True))
    return 0 if result["status"].startswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
