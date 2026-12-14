#!/usr/bin/env python3
"""Strict interpretation of Windows private commit versus resident memory.

Consumes the coordinator's live llama attribution artifact and guard JSON. It does
not re-measure Windows and does not infer Vulkan ownership from MEM_PRIVATE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def scan_metrics(scan: dict) -> dict:
    a = scan["attribution"]
    rss = int(scan["rss_bytes"])
    resident_private = int(a["resident_private_bytes"])
    resident_file = int(a["resident_mapped_or_image_bytes"])
    resident_unclassified = int(a.get("resident_unclassified_bytes", 0))
    attributed = resident_private + resident_file + resident_unclassified
    private_commit = int(a["private_committed_bytes"])
    target_file = int(a.get("target_resident_mapped_or_image_bytes", 0))
    return {
        "name": scan["name"],
        "rss_bytes": rss,
        "vms_bytes": int(scan.get("vms_bytes", 0)),
        "private_commit_bytes": private_commit,
        "resident_private_bytes": resident_private,
        "resident_file_backed_mapped_or_image_bytes": resident_file,
        "resident_unclassified_bytes": resident_unclassified,
        "attributed_resident_sum_bytes": attributed,
        "rss_minus_attributed_sum_bytes": rss - attributed,
        "rss_minus_attributed_sum_pages": (rss - attributed) // 4096,
        "private_nonresident_commit_bytes": private_commit - resident_private,
        "target_model_file_committed_bytes": int(a.get("target_committed_mapped_or_image_bytes", 0)),
        "target_model_file_resident_bytes": target_file,
        "non_target_file_backed_resident_bytes": resident_file - target_file,
    }


def analyze(live: dict, guard: dict, diagnostic_scope: str = "tiny 4-token diagnostic") -> dict:
    scans = [scan_metrics(live["scan_after_load"]), scan_metrics(live["scan_after_request"])]
    after_load, after_request = scans
    deltas = {}
    for key in after_request:
        if key.endswith("_bytes") and key in after_load:
            deltas[key.replace("_bytes", "_delta_bytes")] = after_request[key] - after_load[key]
    guard_peak = guard.get("peak", {})
    cache = guard.get("system_cache_telemetry", {})
    consistency_pages = abs(after_request["rss_minus_attributed_sum_pages"])
    consistent = after_request["resident_unclassified_bytes"] == 0 and consistency_pages <= 64
    result = {
        "schema": "qwen4boom.private-commit-residency-analysis.v1",
        "status": "PASS_COMMIT_RESIDENCY_SEPARATION_DIAGNOSTIC_NOT_FINAL_GATE" if consistent else "INCONCLUSIVE_SCAN_CONSISTENCY",
        "scan_points": scans,
        "after_request_minus_after_load": deltas,
        "guard_peak_context": {
            "rss_bytes": int(guard_peak.get("rss_bytes", 0)),
            "private_commit_bytes": int(guard_peak.get("private_bytes", 0)),
            "private_commit_minus_peak_rss_bytes": int(guard_peak.get("private_bytes", 0)) - int(guard_peak.get("rss_bytes", 0)),
            "note": "guard peak is a peak over the run, while scan points are controlled live samples; do not subtract them as same-instant accounting",
        },
        "system_cache_context": {
            "initial_bytes": int(cache.get("initial_bytes", 0)),
            "last_live_sample_bytes": int(cache.get("last_live_sample_bytes", 0)),
            "last_minus_initial_bytes": int(cache.get("last_minus_initial_bytes", 0)),
            "interpretation": "global cache did not grow in this diagnostic, supporting direct-I/O no-cache-growth evidence; it is not exact per-process cache attribution",
        },
        "strict_interpretation": {
            "resident_private": "process-attributable resident RAM candidate",
            "resident_mapped_or_image": "process-resident file-backed pages; include in resident RAM accounting, with any shared-page policy stated separately",
            "private_commit": "commit charge/address-space backing, not resident RAM by itself",
            "private_nonresident_commit": "not countable as current resident RAM, but also not countable as VRAM because MEM_PRIVATE does not identify driver/device backing",
            "vram": "requires Vulkan object/backend or vendor-validated per-process device-memory attribution; the private nonresident delta is only a candidate interval upper bound, never proof",
            "job_object": "Windows Job memory limits constrain private commit, not resident RAM; a 2 GiB Job cap is not semantically identical to the final 2 GiB resident-RAM gate when Vulkan/driver commit is large",
        },
        "bounded_intervals_not_ownership": {
            "vram_or_driver_backed_private_candidate_min_bytes": 0,
            "vram_or_driver_backed_private_candidate_max_bytes": after_request["private_nonresident_commit_bytes"],
            "unmapped_model_page_cache_candidate_min_bytes": 0,
            "unmapped_model_page_cache_candidate_max_bytes": min(
                max(0, after_request["target_model_file_committed_bytes"] - after_request["target_model_file_resident_bytes"]),
                int(cache.get("last_live_sample_bytes", 0)),
            ),
            "unmapped_cache_bound_meaning": "coarse system-wide upper bound only; a global cache decrease does not prove zero model-cache growth because unrelated eviction/reuse can mask it",
        },
        "strict_gate_consequence": {
            "after_request_resident_ram_candidate_bytes": after_request["attributed_resident_sum_bytes"],
            "after_request_resident_ram_candidate_mib": after_request["attributed_resident_sum_bytes"] / (1024 * 1024),
            "within_2gib_resident_candidate_only": after_request["attributed_resident_sum_bytes"] < 2 * 1024**3,
            "not_final_acceptance_reason": f"{diagnostic_scope}, scan not a synchronized peak, shared-page policy/unmapped cache ownership unresolved, VRAM/SSD/core enforcement absent, long context/concurrency/quality unmeasured",
        },
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-attribution", required=True)
    ap.add_argument("--guard", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--diagnostic-scope", default="tiny 4-token diagnostic")
    args = ap.parse_args()
    result = analyze(_load(args.live_attribution), _load(args.guard), args.diagnostic_scope)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "output": str(out)}, sort_keys=True))
    return 0 if result["status"].startswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
