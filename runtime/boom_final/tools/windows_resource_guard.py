#!/usr/bin/env python3
"""Resource-guarded launcher for the Qwen4-Boom runtime probe.

Windows uses a kernel Job Object for process-private RAM when available. VRAM, physical
SSD bytes and physical-core identity are telemetry/stop thresholds only: Windows does not
give this launcher a hard per-process device-memory or disk-sector enforcement mechanism.
The guard terminates only the child process tree that it started.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import psutil
except Exception as exc:
    raise SystemExit(f"psutil required: {exc}")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def proc_io(proc):
    try:
        return proc.io_counters()
    except Exception:
        return None


def memory_bytes(proc) -> tuple[int, int]:
    try:
        mi = proc.memory_info()
        return int(mi.rss), int(getattr(mi, "private", 0) or mi.rss)
    except Exception:
        return 0, 0


def terminate_tree(root_pid: int) -> None:
    try:
        root = psutil.Process(root_pid)
        children = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    for p in children + [root]:
        try:
            p.terminate()
        except Exception:
            pass
    deadline = time.time() + 3
    for p in children + [root]:
        while time.time() < deadline:
            if not psutil.pid_exists(p.pid):
                break
            time.sleep(0.02)
    for p in children + [root]:
        try:
            if psutil.pid_exists(p.pid):
                p.kill()
        except Exception:
            pass


class WinJob:
    """Small ctypes wrapper; inactive outside Windows."""

    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JobObjectExtendedLimitInformation = 9

    def __init__(self, process_memory_limit: int):
        self.handle = None
        self.supported = sys.platform == "win32"
        self.error = None
        if not self.supported or process_memory_limit <= 0:
            return
        try:
            class LARGE_INTEGER(ctypes.Structure):
                _fields_ = [("QuadPart", ctypes.c_longlong)]

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [(x, ctypes.c_ulonglong) for x in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

            class BASIC_LIMIT(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", LARGE_INTEGER),
                    ("PerJobUserTimeLimit", LARGE_INTEGER),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class EXTENDED_LIMIT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", BASIC_LIMIT),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            self._extended_type = EXTENDED_LIMIT
            k32 = ctypes.windll.kernel32
            self.handle = k32.CreateJobObjectW(None, None)
            if not self.handle:
                raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
            info = EXTENDED_LIMIT()
            info.BasicLimitInformation.LimitFlags = self.JOB_OBJECT_LIMIT_PROCESS_MEMORY | self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            info.ProcessMemoryLimit = process_memory_limit
            ok = k32.SetInformationJobObject(self.handle, self.JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info))
            if not ok:
                raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
            self._k32 = k32
        except Exception as exc:
            self.error = str(exc)
            self.handle = None

    def assign(self, pid: int) -> bool:
        if not self.handle:
            return False
        PROCESS_SET_QUOTA = 0x0100
        PROCESS_TERMINATE = 0x0001
        PROCESS_QUERY_INFORMATION = 0x0400
        access = PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_INFORMATION
        ph = self._k32.OpenProcess(access, False, pid)
        if not ph:
            self.error = "OpenProcess failed"
            return False
        try:
            ok = self._k32.AssignProcessToJobObject(self.handle, ph)
            if not ok:
                self.error = "AssignProcessToJobObject failed"
            return bool(ok)
        finally:
            self._k32.CloseHandle(ph)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--label", default="guarded")
    ap.add_argument("--estimated-rss-bytes", type=int, required=True, help="explicit worst-case memory estimate before launch")
    ap.add_argument("--estimated-disk-write-bytes", type=int, default=0, help="explicit worst-case child disk-write estimate")
    ap.add_argument("--max-rss-bytes", type=int, default=0)
    ap.add_argument("--max-private-bytes", type=int, default=0)
    ap.add_argument("--max-read-bps", type=float, default=0)
    ap.add_argument("--wall-limit-s", type=float, default=0)
    ap.add_argument("--min-system-available-bytes", type=int, default=0, help="stop the child if whole-system available memory falls to or below this threshold")
    ap.add_argument("--min-disk-free-bytes", type=int, default=0, help="stop the child if output-drive free space falls below this threshold")
    ap.add_argument("--affinity", default="", help="logical processor IDs, comma-separated; physical topology is not proven")
    ap.add_argument("--sample-ms", type=int, default=100)
    ap.add_argument("--use-windows-job", action="store_true")
    ap.add_argument("--keep-created-files", action="store_true")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="command after --")
    args = ap.parse_args()
    if not args.command or args.command[0] != "--":
        raise SystemExit("pass the child command after --")
    cmd = args.command[1:]
    if not cmd:
        raise SystemExit("empty child command")

    outdir = Path(args.output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    created_dir = outdir / f"{args.label}_{os.getpid()}_guard_tmp"
    created_dir.mkdir()

    free_disk = shutil.disk_usage(outdir).free
    mem_avail = psutil.virtual_memory().available
    preflight = {
        "estimated_rss_bytes": args.estimated_rss_bytes,
        "mem_available_bytes": int(mem_avail),
        "disk_free_bytes": int(free_disk),
        "estimated_disk_write_bytes": args.estimated_disk_write_bytes,
        "disk_required_bytes_with_10pct_reserve": int(args.estimated_disk_write_bytes * 1.1),
        "max_rss_bytes": args.max_rss_bytes,
        "max_private_bytes": args.max_private_bytes,
        "min_system_available_bytes": args.min_system_available_bytes,
        "min_disk_free_bytes": args.min_disk_free_bytes,
    }
    result = {
        "schema": "qwen4boom.windows-resource-guard.v1",
        "created_utc": now_iso(),
        "status": "INCONCLUSIVE",
        "label": args.label,
        "command": cmd,
        "platform": sys.platform,
        "preflight": preflight,
        "guard_enforcement": {
            "windows_job_process_memory": "requested" if args.use_windows_job else "disabled",
            "rss_polling_stop": args.max_rss_bytes > 0,
            "private_polling_stop": args.max_private_bytes > 0,
            "disk_read_rate_polling_stop": args.max_read_bps > 0,
        },
        "unsupported_or_unenforceable_limits": [
            "polling cannot prove memory safety by itself and has a race before job assignment",
            "VRAM has no portable hard per-process limit in this guard; telemetry only unless backend allocation fails",
            "physical SSD sectors are not per-process attributable from psutil; read bytes are process I/O counters",
            "CPU affinity uses logical processor IDs; physical-core topology must be verified separately",
        ],
    }
    if mem_avail < args.estimated_rss_bytes:
        result["status"] = "BLOCKED_PREFLIGHT_MEMORY"
    if args.estimated_rss_bytes <= 0:
        result["status"] = "BLOCKED_PREFLIGHT_ESTIMATE"
    if free_disk < int(args.estimated_disk_write_bytes * 1.1):
        result["status"] = "BLOCKED_PREFLIGHT_DISK"
    if args.min_system_available_bytes and mem_avail <= args.min_system_available_bytes:
        result["status"] = "BLOCKED_PREFLIGHT_SYSTEM_MEMORY"
    if args.min_disk_free_bytes and free_disk < args.min_disk_free_bytes:
        result["status"] = "BLOCKED_PREFLIGHT_DISK_FREE"
    if result["status"].startswith("BLOCKED"):
        (outdir / f"{args.label}_guard.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 2

    stdout_path = outdir / f"{args.label}_stdout.log"
    stderr_path = outdir / f"{args.label}_stderr.log"
    samples_path = outdir / f"{args.label}_samples.csv"
    job = WinJob(args.max_private_bytes or args.max_rss_bytes) if args.use_windows_job else None
    if job is not None:
        result["guard_enforcement"]["windows_job_process_memory"] = "created" if job.handle else f"unavailable: {job.error}"

    with stdout_path.open("w", errors="replace") as so, stderr_path.open("w", errors="replace") as se:
        child = subprocess.Popen(cmd, stdout=so, stderr=se, cwd=str(created_dir))
    result["pid"] = child.pid
    proc = psutil.Process(child.pid)
    if args.affinity.strip():
        cpus = [int(x) for x in args.affinity.split(",") if x.strip()]
        try:
            proc.cpu_affinity(cpus)
            result["affinity_logical_processors"] = cpus
        except Exception as exc:
            result["affinity_error"] = str(exc)
    if job is not None and job.handle:
        result["guard_enforcement"]["windows_job_process_memory"] = "assigned" if job.assign(child.pid) else f"assignment_failed: {job.error}"

    t0 = time.perf_counter()
    io0 = proc_io(proc)
    rows = []
    stop_reason = None
    peak = {"rss_bytes": 0, "private_bytes": 0, "read_bps": 0.0}
    last_io = io0
    last_t = t0
    while child.poll() is None:
        now = time.perf_counter()
        rss, private = memory_bytes(proc)
        io = proc_io(proc)
        read_bps = 0.0
        if io and last_io and now > last_t:
            read_bps = max(0.0, (int(io.read_bytes) - int(last_io.read_bytes)) / (now - last_t))
        peak["rss_bytes"] = max(peak["rss_bytes"], rss)
        peak["private_bytes"] = max(peak["private_bytes"], private)
        peak["read_bps"] = max(peak["read_bps"], read_bps)
        system_available = int(psutil.virtual_memory().available)
        disk_free = int(shutil.disk_usage(outdir).free)
        rows.append({"elapsed_s": now - t0, "rss_bytes": rss, "private_bytes": private, "read_bps": read_bps, "read_bytes": int(io.read_bytes) if io else 0, "system_available_bytes": system_available, "disk_free_bytes": disk_free})
        if args.max_rss_bytes and rss > args.max_rss_bytes:
            stop_reason = "rss_exceeded"
        elif args.max_private_bytes and private > args.max_private_bytes:
            stop_reason = "private_exceeded"
        elif args.max_read_bps and read_bps > args.max_read_bps:
            stop_reason = "read_rate_exceeded"
        elif args.wall_limit_s and now - t0 > args.wall_limit_s:
            stop_reason = "wall_limit_exceeded"
        elif args.min_system_available_bytes and system_available <= args.min_system_available_bytes:
            stop_reason = "system_available_below_threshold"
        elif args.min_disk_free_bytes and disk_free < args.min_disk_free_bytes:
            stop_reason = "disk_free_below_threshold"
        if stop_reason:
            terminate_tree(child.pid)
            break
        last_io, last_t = io, now
        time.sleep(max(0.02, args.sample_ms / 1000.0))

    rc = child.wait()
    wall = time.perf_counter() - t0
    with samples_path.open("w", newline="") as f:
        fields = ["elapsed_s", "rss_bytes", "private_bytes", "read_bps", "read_bytes", "system_available_bytes", "disk_free_bytes"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    io1 = rows[-1] if rows else {}
    result.update({
        "returncode": rc,
        "wall_seconds": wall,
        "peak": peak,
        "process_io_delta_last_live_sample": {"read_bytes": max(0, int(io1.get("read_bytes", 0)) - int(io0.read_bytes)) if io0 and io1 else 0},
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "samples": str(samples_path),
        "child_cwd_created_by_guard": str(created_dir),
    })
    if stop_reason:
        result["status"] = "STOPPED_BY_GUARD"
        result["stop_reason"] = stop_reason
    elif rc == 0:
        result["status"] = "PASS_PROCESS_EXITED"
    else:
        result["status"] = "FAIL_CHILD_EXIT"

    # Cleanup only the directory this guard created for the child, never foreign files.
    if not args.keep_created_files:
        try:
            shutil.rmtree(created_dir)
        except Exception as exc:
            result["cleanup_error"] = str(exc)
    out_path = outdir / f"{args.label}_guard.json"
    result["guard_json"] = str(out_path)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": result["status"], "rc": rc, "peak": peak, "output": str(out_path)}, indent=2))
    return 0 if result["status"] == "PASS_PROCESS_EXITED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
