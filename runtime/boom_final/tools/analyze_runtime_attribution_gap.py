#!/usr/bin/env python3
"""Analyze the measured Windows/RX570 attribution gap without inventing scan data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--guard", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    summary = json.loads(Path(args.summary).read_text())
    guard = json.loads(Path(args.guard).read_text())
    peak = guard.get("peak", {})
    disk = guard.get("physical_disk_integrated_bytes_approx") or {}
    rss = int(peak.get("rss_bytes", 0))
    private = int(peak.get("private_bytes", 0))
    device = summary.get("positive_measured_evidence", {}).get("vulkan_memory_report_512mib_verbose", {})
    result = {
        "schema": "qwen4boom.runtime-attribution-gap-analysis.v1",
        "status": "INCONCLUSIVE_EXACT_ATTRIBUTION_SCAN_REQUIRED",
        "measured_guard_peak": {
            "rss_bytes": rss,
            "private_commit_bytes": private,
            "private_commit_minus_rss_bytes": private - rss,
            "physical_read_bytes_integral_approx": disk.get("read_bytes"),
            "process_read_bytes_last_live_sample": guard.get("process_io_delta_last_live_sample", {}).get("read_bytes", 0),
        },
        "measured_vulkan_context": {
            "device_model_bytes": device.get("device_model_bytes", 0),
            "device_context_bytes": device.get("device_context_bytes", 0),
            "device_total_bytes": device.get("device_total_bytes", 0),
            "device_free_bytes_after_load": device.get("device_free_bytes_after_load", 0),
            "host_model_bytes": device.get("host_model_bytes", 0),
        },
        "attribution_rules": {
            "private_commit": "commit charge, not resident RAM by itself; may include Vulkan user-mode driver allocations but cannot identify them by MEM_PRIVATE alone",
            "rss": "process working-set resident bytes, but does not separate private anonymous, file-backed mapped/image, or shared ownership",
            "system_cache": "global telemetry only; unmapped page cache is not per-process attributable",
            "device_report": "Vulkan device-memory report is backend context, not proof that private process commit is VRAM or RAM",
        },
        "required_next_measurement": {
            "synthetic_validation": "python runtime/boom_final/tools/windows_attribution_synthetic_validation.py --output <E:/synthetic/out.json>",
            "runtime_scan": "python runtime/boom_final/tools/windows_file_backed_attribution.py --pid <runtime-pid> --target-path <model.gguf> --output <scan.json>",
            "ledger": "python runtime/boom_final/tools/runtime_attribution_ledger.py --guard <guard.json> --scan <scan.json> --output <ledger.json>",
            "capture_requirement": "scan must be same-instant/controlled-point with runtime still alive; guard peak alone is not enough",
        },
        "not_final_gate": [
            "no synchronized Windows attribution scan exists in the input artifacts",
            "no Vulkan memory-object ownership mapping",
            "no shared-file ownership/Pss policy for strict RAM accounting",
            "no speed/SSD/context/concurrency/quality acceptance evidence",
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "output": str(out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
