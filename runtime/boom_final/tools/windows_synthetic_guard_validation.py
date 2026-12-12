#!/usr/bin/env python3
"""Small synthetic Windows guard validation suite.

Runs only guard-owned Python child processes and synthetic files under the caller's
output directory. It never opens, signals or enumerates foreign processes for control;
process-existence checks are limited to the exact grandchild PID started by its own
synthetic child. This script is intentionally not a model launcher.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

TOOLS = Path(__file__).resolve().parent
GUARD = TOOLS / "windows_resource_guard.py"
MICROBENCH = TOOLS / "bounded_io_microbench.py"

MIB = 1024 * 1024


def run_guard(outdir: Path, label: str, cmd: list[str], *, job_mib: int = 0, wall_limit_s: float = 0, extra: list[str] | None = None, timeout=90) -> tuple[int, dict]:
    args = [
        sys.executable, str(GUARD),
        "--output-dir", str(outdir),
        "--label", label,
        "--estimated-rss-bytes", str(512 * MIB),
        "--estimated-disk-write-bytes", str(192 * MIB),
        "--min-system-available-bytes", str(5 * 1024 * MIB),
        "--min-disk-free-bytes", str(40 * 1024 * MIB),
        "--sample-ms", "20",
    ]
    if job_mib:
        args += ["--use-windows-job", "--windows-job-memory-bytes", str(job_mib * MIB)]
    if wall_limit_s:
        args += ["--wall-limit-s", str(wall_limit_s)]
    if extra:
        args += extra
    args += ["--"] + cmd
    cp = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
    path = outdir / f"{label}_guard.json"
    doc = json.loads(path.read_text()) if path.exists() else {"status": "MISSING_GUARD_JSON", "stdout": cp.stdout, "stderr": cp.stderr}
    return cp.returncode, doc


def write_memory_child(path: Path) -> None:
    path.write_text(r'''
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
target_mib = int(sys.argv[2])
chunk_mib = int(sys.argv[3])
blocks = []
state = {"allocated_mib": 0, "target_mib": target_mib, "completed": False}
try:
    while state["allocated_mib"] < target_mib:
        n = min(chunk_mib, target_mib - state["allocated_mib"])
        b = bytearray(n * 1024 * 1024)
        for i in range(0, len(b), 4096):
            b[i] = 1
        blocks.append(b)
        state["allocated_mib"] += n
        out.write_text(json.dumps(state))
    state["completed"] = True
    out.write_text(json.dumps(state))
except MemoryError:
    state["memory_error"] = True
    out.write_text(json.dumps(state))
    raise
''')


def write_tree_child(path: Path) -> None:
    path.write_text(r'''
import json, subprocess, sys, time
from pathlib import Path
pidfile = Path(sys.argv[1])
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
pidfile.write_text(json.dumps({"grandchild_pid": child.pid}))
time.sleep(120)
''')


def pid_exists(pid: int) -> bool:
    try:
        return psutil.pid_exists(int(pid))
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True, help="must be a caller-selected synthetic directory on the approved drive")
    ap.add_argument("--io-file-size-mib", type=int, default=64)
    ap.add_argument("--keep-files", action="store_true")
    args = ap.parse_args(argv)
    if sys.platform != "win32":
        raise SystemExit(json.dumps({"status": "BLOCKED_NOT_WINDOWS", "platform": sys.platform}, indent=2))

    outdir = Path(args.output_dir).resolve()
    if not outdir.drive.upper().startswith("E:"):
        raise SystemExit(json.dumps({"status": "BLOCKED_OUTPUT_NOT_ON_E", "output_dir": str(outdir)}, indent=2))
    outdir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "qwen4boom.windows-synthetic-guard-validation.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "INCONCLUSIVE",
        "output_dir": str(outdir),
        "scope": "synthetic guard-owned children/files only; no model weights; no foreign process control",
        "checks": {},
    }

    memchild = outdir / "memory_child.py"
    treechild = outdir / "tree_child.py"
    write_memory_child(memchild)
    write_tree_child(treechild)

    pass_progress = outdir / "job_pass_progress.json"
    rc, pass_doc = run_guard(outdir, "job_pass", [sys.executable, str(memchild), str(pass_progress), "64", "4"], job_mib=192)
    pass_state = json.loads(pass_progress.read_text()) if pass_progress.exists() else {}
    result["checks"]["job_high_limit_control"] = {
        "guard_rc": rc,
        "guard": pass_doc,
        "pass": rc == 0 and pass_doc.get("status") == "PASS_PROCESS_EXITED" and pass_state.get("completed") is True,
        "suspended_assignment": pass_doc.get("guard_enforcement", {}).get("suspended_before_job_assignment"),
    }

    fail_progress = outdir / "job_fail_progress.json"
    rc, fail_doc = run_guard(outdir, "job_fail", [sys.executable, str(memchild), str(fail_progress), "128", "4"], job_mib=64)
    fail_state = json.loads(fail_progress.read_text()) if fail_progress.exists() else {}
    fail_completed = fail_state.get("completed") is True
    result["checks"]["job_low_limit_hard_cap"] = {
        "guard_rc": rc,
        "guard": fail_doc,
        "child_state": fail_state,
        "pass": (not fail_completed) and fail_doc.get("status") in {"FAIL_CHILD_EXIT", "STOPPED_BY_GUARD"} and fail_state.get("allocated_mib", 999) < 128,
        "proof_boundary": "high/low Job Object limit contrast plus child allocation failure; not a kernel-memory exploit test",
    }

    io_out = outdir / "io_case"
    io_out.mkdir(exist_ok=True)
    rc, io_guard = run_guard(outdir, "io_guarded", [sys.executable, str(MICROBENCH), "--output-dir", str(io_out), "--file-size-mib", str(args.io_file_size_mib), "--stage-bytes", str(4 * MIB), "--slice-bytes", str(MIB)], job_mib=512, timeout=180)
    bench_path = io_out / "bounded_io_microbench.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else {}
    patterns = bench.get("patterns", {})
    stats = next(iter(patterns.values()), {}).get("stats", {}) if patterns else {}
    attributed = int(io_guard.get("process_io_delta_last_live_sample", {}).get("read_bytes", 0))
    result["checks"]["unbuffered_aligned_io"] = {
        "guard_rc": rc,
        "guard": io_guard,
        "microbench": bench,
        "process_read_bytes_attributed_by_guard": attributed,
        "pass": rc == 0 and bench.get("status") == "PASS" and bench.get("direct_io") is True and stats.get("fallback_events") == 0 and stats.get("buffered_read_bytes") == 0 and attributed > 0,
        "proof_boundary": "process I/O counter attribution only; physical SSD sectors and file-backed page-cache residency remain unproven",
    }

    attr_out = outdir / "windows_attribution_synthetic.json"
    attr_tool = TOOLS / "windows_attribution_synthetic_validation.py"
    attr_cp = subprocess.run([sys.executable, str(attr_tool), "--output", str(attr_out)], text=True, capture_output=True, timeout=90)
    attr_doc = json.loads(attr_out.read_text()) if attr_out.exists() else {"status": "MISSING_ATTRIBUTION_JSON", "stdout": attr_cp.stdout, "stderr": attr_cp.stderr}
    result["checks"]["memory_attribution_scan"] = {
        "rc": attr_cp.returncode,
        "validation": attr_doc,
        "pass": attr_cp.returncode == 0 and attr_doc.get("status") == "PASS_SYNTHETIC_WINDOWS_MEMORY_ATTRIBUTION",
        "proof_boundary": "synthetic MEM_PRIVATE versus MEM_MAPPED scan validation only; Vulkan ownership and runtime model attribution remain separate",
    }

    pidfile = outdir / "tree_grandchild.json"
    rc, tree_doc = run_guard(outdir, "tree_stop", [sys.executable, str(treechild), str(pidfile)], job_mib=256, wall_limit_s=1.0, timeout=30)
    time.sleep(0.3)
    grandchild = json.loads(pidfile.read_text()).get("grandchild_pid") if pidfile.exists() else None
    own_dead = grandchild is not None and not pid_exists(grandchild)
    result["checks"]["kill_only_own_process_tree"] = {
        "guard_rc": rc,
        "guard": tree_doc,
        "grandchild_pid_started_by_own_child": grandchild,
        "grandchild_gone_after_guard_stop": own_dead,
        "termination_method": tree_doc.get("guard_enforcement", {}).get("tree_termination_method"),
        "pass": tree_doc.get("status") == "STOPPED_BY_GUARD" and own_dead and tree_doc.get("guard_enforcement", {}).get("tree_termination_method") == "TerminateJobObject_only_processes_in_own_job",
        "proof_boundary": "guard uses TerminateJobObject when the job is assigned, so stop scope is the job/inherited child tree rather than foreign processes; only exact PID created by the synthetic child is checked",
    }

    passed = all(v.get("pass") for v in result["checks"].values())
    result["status"] = "PASS_SYNTHETIC_WINDOWS_GUARD" if passed else "FAIL_OR_INCONCLUSIVE_SYNTHETIC_WINDOWS_GUARD"
    result["remaining_unproven"] = [
        "runtime file-backed resident/page-cache attribution inside strict RAM budget at controlled model execution points",
        "physical SSD sector attribution and throttling",
        "physical-core topology proof rather than logical affinity",
        "VRAM/driver allocation attribution on RX570; MEM_PRIVATE is only a candidate category and cannot identify Vulkan ownership",
        "full-model mmap or inference remains prohibited until coordinator integration approval",
    ]
    final_path = outdir / "windows_synthetic_guard_validation.json"
    result["validation_json"] = str(final_path)
    final_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": result["status"], "output": str(final_path)}, indent=2))
    if not args.keep_files:
        for p in (memchild, treechild, pass_progress, fail_progress, pidfile):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
