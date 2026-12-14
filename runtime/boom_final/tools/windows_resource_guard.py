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
import math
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

if __package__:
    from .windows_file_backed_attribution import implementation_contract as windows_file_backed_contract
else:
    from windows_file_backed_attribution import implementation_contract as windows_file_backed_contract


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




def system_cache_bytes() -> int:
    """Return OS file-cache bytes as global telemetry, not per-process attribution."""
    try:
        if sys.platform == "win32":
            class PERFORMANCE_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t), ("CommitPeak", ctypes.c_size_t),
                    ("PhysicalTotal", ctypes.c_size_t), ("PhysicalAvailable", ctypes.c_size_t),
                    ("SystemCache", ctypes.c_size_t),
                    ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t), ("KernelNonpaged", ctypes.c_size_t),
                    ("PageSize", ctypes.c_size_t),
                    ("HandleCount", ctypes.c_uint32), ("ProcessCount", ctypes.c_uint32), ("ThreadCount", ctypes.c_uint32),
                ]
            info = PERFORMANCE_INFORMATION()
            info.cb = ctypes.sizeof(info)
            if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
                return 0
            return int(info.SystemCache) * int(info.PageSize)
        if sys.platform.startswith("linux"):
            vals = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].rstrip(":") in {"Cached", "Buffers"}:
                    vals[parts[0].rstrip(":")] = int(parts[1]) * 1024
            return int(vals.get("Cached", 0) + vals.get("Buffers", 0))
        vm = psutil.virtual_memory()
        return int(getattr(vm, "cached", 0) or 0)
    except Exception:
        return 0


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
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = ctypes.c_void_p
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            k32.SetInformationJobObject.restype = ctypes.c_int
            k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            k32.AssignProcessToJobObject.restype = ctypes.c_int
            k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            k32.TerminateJobObject.restype = ctypes.c_int
            k32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.CloseHandle.restype = ctypes.c_int
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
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

    def assign_handle(self, process_handle) -> bool:
        if not self.handle or not process_handle:
            return False
        ok = self._k32.AssignProcessToJobObject(self.handle, process_handle)
        if not ok:
            self.error = "AssignProcessToJobObject failed"
        return bool(ok)

    def terminate(self, exit_code: int = 1) -> bool:
        if not self.handle:
            return False
        ok = self._k32.TerminateJobObject(self.handle, exit_code)
        if not ok:
            self.error = "TerminateJobObject failed"
        return bool(ok)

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


class WinSuspendedProcess:
    """Create one Windows process suspended, assign it to a job, then resume it.

    This closes the launch race in which a child can allocate memory before Job Object
    assignment. It is intentionally small and used only for processes started by this
    guard. Stdout/stderr handles are inherited files owned by the guard.
    """

    CREATE_SUSPENDED = 0x00000004
    STARTF_USESTDHANDLES = 0x00000100
    STILL_ACTIVE = 259
    INFINITE = 0xFFFFFFFF

    def __init__(self, cmd, cwd, stdout_file, stderr_file):
        if sys.platform != "win32":
            raise OSError("WinSuspendedProcess is Windows-only")
        import msvcrt

        DWORD = ctypes.c_uint32
        HANDLE = ctypes.c_void_p
        WORD = ctypes.c_uint16

        class PROCESS_INFORMATION(ctypes.Structure):
            _fields_ = [("hProcess", HANDLE), ("hThread", HANDLE), ("dwProcessId", DWORD), ("dwThreadId", DWORD)]

        class STARTUPINFOW(ctypes.Structure):
            _fields_ = [
                ("cb", DWORD), ("lpReserved", ctypes.c_wchar_p), ("lpDesktop", ctypes.c_wchar_p), ("lpTitle", ctypes.c_wchar_p),
                ("dwX", DWORD), ("dwY", DWORD), ("dwXSize", DWORD), ("dwYSize", DWORD),
                ("dwXCountChars", DWORD), ("dwYCountChars", DWORD), ("dwFillAttribute", DWORD), ("dwFlags", DWORD),
                ("wShowWindow", WORD), ("cbReserved2", WORD), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", HANDLE), ("hStdOutput", HANDLE), ("hStdError", HANDLE),
            ]

        self._pi_type = PROCESS_INFORMATION
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetStdHandle.restype = HANDLE
        k32.GetStdHandle.argtypes = [DWORD]
        k32.CreateProcessW.restype = ctypes.c_int
        k32.CreateProcessW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, DWORD, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_void_p]
        k32.ResumeThread.restype = DWORD
        k32.ResumeThread.argtypes = [HANDLE]
        k32.TerminateProcess.restype = ctypes.c_int
        k32.TerminateProcess.argtypes = [HANDLE, ctypes.c_uint32]
        k32.GetExitCodeProcess.restype = ctypes.c_int
        k32.GetExitCodeProcess.argtypes = [HANDLE, ctypes.c_void_p]
        k32.WaitForSingleObject.restype = DWORD
        k32.WaitForSingleObject.argtypes = [HANDLE, DWORD]
        k32.CloseHandle.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [HANDLE]
        si = STARTUPINFOW()
        si.cb = ctypes.sizeof(si)
        si.dwFlags = self.STARTF_USESTDHANDLES
        os.set_inheritable(stdout_file.fileno(), True)
        os.set_inheritable(stderr_file.fileno(), True)
        si.hStdInput = k32.GetStdHandle(ctypes.c_uint32(-10).value)
        si.hStdOutput = msvcrt.get_osfhandle(stdout_file.fileno())
        si.hStdError = msvcrt.get_osfhandle(stderr_file.fileno())
        pi = PROCESS_INFORMATION()
        cmdline = subprocess.list2cmdline(cmd) if isinstance(cmd, (list, tuple)) else str(cmd)
        buf = ctypes.create_unicode_buffer(cmdline)
        ok = k32.CreateProcessW(None, buf, None, None, True, self.CREATE_SUSPENDED, None, str(cwd), ctypes.byref(si), ctypes.byref(pi))
        os.set_inheritable(stdout_file.fileno(), False)
        os.set_inheritable(stderr_file.fileno(), False)
        if not ok:
            raise OSError(ctypes.get_last_error(), "CreateProcessW(CREATE_SUSPENDED) failed")
        self._k32 = k32
        self._process_handle = pi.hProcess
        self._thread_handle = pi.hThread
        self.pid = int(pi.dwProcessId)
        self.returncode = None
        self._resumed = False
        self._closed = False

    def resume(self):
        if self._resumed:
            return
        rc = self._k32.ResumeThread(self._thread_handle)
        if rc == 0xFFFFFFFF:
            raise OSError(ctypes.get_last_error(), "ResumeThread failed")
        self._resumed = True

    def terminate(self):
        self._k32.TerminateProcess(self._process_handle, 1)

    def poll(self):
        code = ctypes.c_uint32(0)
        if not self._k32.GetExitCodeProcess(self._process_handle, ctypes.byref(code)):
            return self.returncode
        if int(code.value) == self.STILL_ACTIVE:
            return None
        self.returncode = int(code.value)
        return self.returncode

    def wait(self, timeout=None):
        wait_ms = self.INFINITE if timeout is None else int(timeout * 1000)
        self._k32.WaitForSingleObject(self._process_handle, wait_ms)
        return self.poll()

    def close_handles(self):
        if self._closed:
            return
        self._closed = True
        self._k32.CloseHandle(self._thread_handle)
        self._k32.CloseHandle(self._process_handle)

    def __del__(self):
        try:
            self.close_handles()
        except Exception:
            pass


class WinPdhDisk:
    """English PDH physical-disk rate counters; telemetry, not per-process attribution."""

    PDH_FMT_LARGE = 0x00000400

    def __init__(self, instance: str):
        self.instance = instance.strip()
        self.supported = sys.platform == "win32" and bool(self.instance)
        self.error = None
        self.query = None
        self.counters = {}
        self.pdh = None
        if not self.supported:
            return
        try:
            class PDH_FMT_COUNTERVALUE_UNION(ctypes.Union):
                _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double), ("largeValue", ctypes.c_longlong)]

            class PDH_FMT_COUNTERVALUE(ctypes.Structure):
                _fields_ = [("CStatus", ctypes.c_ulong), ("value", PDH_FMT_COUNTERVALUE_UNION)]
            self._value_type = PDH_FMT_COUNTERVALUE
            self.pdh = ctypes.windll.pdh
            for name in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData", "PdhGetFormattedCounterValue", "PdhCloseQuery"):
                getattr(self.pdh, name).restype = ctypes.c_ulong
            query = ctypes.c_void_p()
            status = self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(query))
            if status != 0:
                raise OSError(f"PdhOpenQueryW status 0x{status:08x}")
            self.query = query
            for key, counter_name in (("read", "Disk Read Bytes/sec"), ("write", "Disk Write Bytes/sec")):
                counter = ctypes.c_void_p()
                path = rf"\PhysicalDisk({self.instance})\{counter_name}"
                status = self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(counter))
                if status != 0:
                    raise OSError(f"PdhAddEnglishCounterW {path} status 0x{status:08x}")
                self.counters[key] = counter
            status = self.pdh.PdhCollectQueryData(self.query)
            if status:
                raise OSError(f"PDH initial collection failed: {status}")
        except Exception as exc:
            self.error = str(exc)
            self.close()
            self.supported = False

    def sample(self) -> dict:
        if not self.supported or not self.query:
            return {"read_bps": 0.0, "write_bps": 0.0, "total_bps": 0.0}
        status = self.pdh.PdhCollectQueryData(self.query)
        if status:
            raise OSError(f"PDH collection failed: {status}")
        out = {}
        for key, counter in self.counters.items():
            value = self._value_type()
            ctype = ctypes.c_ulong()
            status = self.pdh.PdhGetFormattedCounterValue(counter, self.PDH_FMT_LARGE, ctypes.byref(ctype), ctypes.byref(value))
            # VALID_DATA (0) and NEW_DATA (1) are both usable.
            if status or value.CStatus not in (0, 1) or value.value.largeValue < 0:
                raise OSError(f"invalid PDH {key}: status={status}, CStatus={value.CStatus}")
            out[key + "_bps"] = float(value.value.largeValue)
        out["total_bps"] = out.get("read_bps", 0.0) + out.get("write_bps", 0.0)
        return out

    def close(self) -> None:
        if self.query and self.pdh:
            try:
                self.pdh.PdhCloseQuery(self.query)
            except Exception:
                pass
            self.query = None


_GPU_COUNTER_CACHE = {"at": 0.0, "value": {"dedicated_bytes": 0, "shared_bytes": 0, "status": "not_sampled"}}


def gpu_memory_snapshot(max_age_s: float = 0.5) -> dict:
    """Best-effort Windows GPU memory telemetry, summed across adapter counter instances.

    This is system-wide telemetry, not per-process attribution. It uses the same public
    GPU performance counter family as the benchmark harness. The short cache avoids
    spending the whole guard sampling budget in PowerShell startup.
    """
    if sys.platform != "win32":
        return {"dedicated_bytes": 0, "shared_bytes": 0, "status": "unsupported_platform"}
    now = time.time()
    if now - _GPU_COUNTER_CACHE["at"] < max_age_s:
        return dict(_GPU_COUNTER_CACHE["value"])
    ps = (
        "$ErrorActionPreference='Stop';"
        "$d=(Get-Counter '\\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples | Measure-Object CookedValue -Sum | Select-Object -ExpandProperty Sum;"
        "$s=(Get-Counter '\\GPU Adapter Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples | Measure-Object CookedValue -Sum | Select-Object -ExpandProperty Sum;"
        "if ($null -eq $d) { $d=0 }; if ($null -eq $s) { $s=0 };"
        "Write-Output (([int64]$d).ToString()+','+([int64]$s).ToString())"
    )
    try:
        out = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", ps], stderr=subprocess.DEVNULL, timeout=4).decode("utf-8", "replace").strip()
        first, second = out.splitlines()[-1].split(",", 1)
        value = {"dedicated_bytes": int(first), "shared_bytes": int(second), "status": "active_system_wide_gpu_counters"}
    except Exception as exc:
        value = {"dedicated_bytes": 0, "shared_bytes": 0, "status": f"unavailable: {exc}"}
    _GPU_COUNTER_CACHE["at"] = now
    _GPU_COUNTER_CACHE["value"] = value
    return dict(value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--label", default="guarded")
    ap.add_argument("--estimated-rss-bytes", type=int, required=True, help="explicit worst-case memory estimate before launch")
    ap.add_argument("--estimated-disk-write-bytes", type=int, default=0, help="explicit worst-case child disk-write estimate")
    ap.add_argument("--max-rss-bytes", type=int, default=0)
    ap.add_argument("--max-private-bytes", type=int, default=0)
    ap.add_argument("--max-read-bps", type=float, default=0)
    ap.add_argument("--max-physical-disk-bps", type=float, default=0, help="stop if combined physical disk read+write rate exceeds this; system-wide disk telemetry, not per-process attribution")
    ap.add_argument("--physical-disk-instance", default="", help="Windows PhysicalDisk instance such as '2 E:'; empty disables PDH telemetry")
    ap.add_argument("--wall-limit-s", type=float, default=0)
    ap.add_argument("--min-system-available-bytes", type=int, default=0, help="stop the child if whole-system available memory falls to or below this threshold")
    ap.add_argument("--min-disk-free-bytes", type=int, default=0, help="stop the child if output-drive free space falls below this threshold")
    ap.add_argument("--max-gpu-dedicated-usage-bytes", type=int, default=0, help="stop if system-wide GPU dedicated usage exceeds this; safety telemetry, not exact per-process attribution")
    ap.add_argument("--gpu-sample-ms", type=int, default=500, help="minimum interval between expensive Windows GPU counter reads")
    ap.add_argument("--affinity", default="", help="logical processor IDs, comma-separated; physical topology is not proven")
    ap.add_argument("--sample-ms", type=int, default=100)
    ap.add_argument("--use-windows-job", action="store_true")
    ap.add_argument("--windows-job-memory-bytes", type=int, default=0, help="hard per-process Job Object memory limit, independent of polling stop thresholds")
    ap.add_argument("--no-windows-suspended-launch", action="store_true", help="diagnostic fallback only; Job Object proof requires the default suspended-before-assignment launch")
    ap.add_argument("--keep-created-files", action="store_true")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="command after --")
    args = ap.parse_args()
    for key in ("max_read_bps", "max_physical_disk_bps", "wall_limit_s"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0:
            ap.error(f"{key} must be finite and nonnegative")
    if args.sample_ms <= 0:
        ap.error("sample-ms must be positive")
    cpus = []
    if args.affinity.strip():
        try:
            cpus = [int(x) for x in args.affinity.split(",")]
        except ValueError:
            ap.error("affinity must be comma-separated logical CPU IDs")
        if min(cpus) < 0:
            ap.error("logical CPU IDs must be nonnegative")
    for key in ("estimated_rss_bytes", "estimated_disk_write_bytes", "max_rss_bytes",
                "max_private_bytes", "min_system_available_bytes", "min_disk_free_bytes",
                "windows_job_memory_bytes", "max_gpu_dedicated_usage_bytes", "gpu_sample_ms"):
        if getattr(args, key) < 0:
            ap.error(f"{key} must be nonnegative")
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
        "max_physical_disk_bps": args.max_physical_disk_bps,
        "physical_disk_instance": args.physical_disk_instance,
        "min_system_available_bytes": args.min_system_available_bytes,
        "min_disk_free_bytes": args.min_disk_free_bytes,
        "max_gpu_dedicated_usage_bytes": args.max_gpu_dedicated_usage_bytes,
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
            "physical_disk_rate_polling_stop": args.max_physical_disk_bps > 0,
            "gpu_dedicated_usage_polling_stop": args.max_gpu_dedicated_usage_bytes > 0,
        },
        "file_backed_attribution_interface": {
            "status": "INTERFACE_CONNECTED_NOT_COLLECTED_BY_GUARD",
            "linux_control": "runtime/boom_final/tools/file_backed_attribution.py plus measure_file_backed_attribution.py",
            "windows_contract": windows_file_backed_contract(),
            "semantics_preservation": "guard system_cache_bytes remains global telemetry; this interface is metadata only and does not alter enforcement, sampling, thresholds, or pass/fail semantics",
        },
        "unsupported_or_unenforceable_limits": [
            "polling cannot prove memory safety by itself; the job assignment race is closed only when the default suspended-before-assignment path is used and validated",
            "VRAM/GPU memory has no portable hard per-process limit in this guard; optional system-wide PDH stop telemetry is not exact model attribution",
            "physical SSD sectors are not per-process attributable; PDH telemetry is system-wide per disk and integrated approximately from rate samples; psutil read bytes are process I/O counters",
            "system cache bytes are global upper-bound telemetry, not exact per-process file-backed/page-cache attribution",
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
    job_memory_limit = args.windows_job_memory_bytes or args.max_private_bytes or args.max_rss_bytes
    physdisk = WinPdhDisk(args.physical_disk_instance)
    result["physical_disk"] = {"instance": args.physical_disk_instance, "status": "active_english_pdh" if physdisk.supported else f"unavailable: {physdisk.error or 'not requested'}", "attribution": "system-wide physical disk, not per-process"}
    if args.max_physical_disk_bps and not physdisk.supported:
        result["status"] = "BLOCKED_PHYSICAL_DISK_UNAVAILABLE"
        (outdir / f"{args.label}_guard.json").write_text(json.dumps(result, indent=2) + "\n")
        created_dir.rmdir()
        print(result["status"], file=sys.stderr)
        return 2
    gpu0 = {"status": "not_requested"}
    if args.max_gpu_dedicated_usage_bytes:
        gpu0 = gpu_memory_snapshot(max(0.05, args.gpu_sample_ms / 1000.0))
        result["gpu_memory"] = {"status": gpu0["status"], "attribution": "system-wide GPU memory, not per-process", "initial": gpu0}
        if not gpu0["status"].startswith("active"):
            result["status"] = "BLOCKED_GPU_COUNTER_UNAVAILABLE"
            (outdir / f"{args.label}_guard.json").write_text(json.dumps(result, indent=2) + "\n")
            created_dir.rmdir()
            print(result["status"], file=sys.stderr)
            return 2
        if gpu0["dedicated_bytes"] > args.max_gpu_dedicated_usage_bytes:
            result["status"] = "BLOCKED_PREFLIGHT_GPU_MEMORY"
            (outdir / f"{args.label}_guard.json").write_text(json.dumps(result, indent=2) + "\n")
            created_dir.rmdir()
            print(result["status"], file=sys.stderr)
            return 2
    else:
        result["gpu_memory"] = {"status": "not_requested", "attribution": "system-wide GPU memory, not per-process"}
    job = WinJob(job_memory_limit) if args.use_windows_job else None
    result["guard_enforcement"]["windows_job_memory_limit_bytes"] = job_memory_limit
    if job is not None:
        result["guard_enforcement"]["windows_job_process_memory"] = "created" if job.handle else f"unavailable: {job.error}"
    if args.use_windows_job and (job is None or not job.handle):
        result["status"] = "BLOCKED_WINDOWS_JOB_UNAVAILABLE"
        out_path = outdir / f"{args.label}_guard.json"
        result["guard_json"] = str(out_path)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"status": result["status"], "output": str(out_path)}, indent=2))
        return 2

    use_suspended = sys.platform == "win32" and args.use_windows_job and not args.no_windows_suspended_launch
    result["guard_enforcement"]["suspended_before_job_assignment"] = "not_applicable"
    with stdout_path.open("w", errors="replace") as so, stderr_path.open("w", errors="replace") as se:
        if use_suspended:
            child = WinSuspendedProcess(cmd, str(created_dir), so, se)
            result["guard_enforcement"]["suspended_before_job_assignment"] = "created_suspended"
        else:
            child = subprocess.Popen(cmd, stdout=so, stderr=se, cwd=str(created_dir))
            if args.use_windows_job:
                result["guard_enforcement"]["suspended_before_job_assignment"] = "disabled_or_non_windows_launch_race_not_closed"
    result["pid"] = child.pid
    proc = psutil.Process(child.pid)
    if cpus:
        try:
            proc.cpu_affinity(cpus)
            actual = proc.cpu_affinity()
            if set(actual) != set(cpus):
                raise RuntimeError(f"requested {cpus}, observed {actual}")
            result["affinity_logical_processors"] = actual
        except Exception as exc:
            result["affinity_error"] = str(exc)
            if use_suspended:
                child.terminate()
            else:
                terminate_tree(child.pid)
            child.wait()
            if hasattr(child, "close_handles"):
                child.close_handles()
            physdisk.close()
            result["status"] = "FAIL_CPU_AFFINITY"
            (outdir / f"{args.label}_guard.json").write_text(json.dumps(result, indent=2) + "\n")
            if not args.keep_created_files:
                shutil.rmtree(created_dir)
            return 3
    if job is not None and job.handle:
        assigned = job.assign_handle(child._process_handle) if hasattr(child, "_process_handle") else job.assign(child.pid)
        result["guard_enforcement"]["windows_job_process_memory"] = "assigned" if assigned else f"assignment_failed: {job.error}"
        if use_suspended:
            if not assigned:
                terminate_tree(child.pid)
                if hasattr(child, "close_handles"):
                    child.close_handles()
                result["status"] = "FAIL_JOB_ASSIGNMENT_CHILD_TERMINATED_BEFORE_RESUME"
                out_path = outdir / f"{args.label}_guard.json"
                result["guard_json"] = str(out_path)
                out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
                print(json.dumps({"status": result["status"], "output": str(out_path)}, indent=2))
                return 3
            try:
                child.resume()
                result["guard_enforcement"]["suspended_before_job_assignment"] = "assigned_then_resumed_no_pre_assignment_execution"
            except Exception as exc:
                terminate_tree(child.pid)
                result["status"] = f"FAIL_RESUME_AFTER_JOB_ASSIGNMENT: {exc}"

    t0 = time.perf_counter()
    io0 = proc_io(proc)
    cache0 = system_cache_bytes()
    rows = []
    gpu = gpu0 if args.max_gpu_dedicated_usage_bytes else {"dedicated_bytes": 0, "shared_bytes": 0, "status": "not_requested"}
    stop_reason = None
    peak = {"rss_bytes": 0, "private_bytes": 0, "read_bps": 0.0, "physical_read_bps": 0.0, "physical_write_bps": 0.0, "physical_total_bps": 0.0, "gpu_dedicated_bytes": 0, "gpu_shared_bytes": 0}
    physical_integrated = {"read_bytes": 0.0, "write_bytes": 0.0, "total_bytes": 0.0}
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
        try:
            phys = physdisk.sample()
        except OSError as exc:
            result["physical_disk"].update(status="invalid_sample", error=str(exc))
            physdisk.close()
            if args.max_physical_disk_bps:
                stop_reason = "physical_disk_counter_failed"
            phys = dict(read_bps=0.0, write_bps=0.0, total_bps=0.0)
        dt = max(0.0, now - last_t)
        physical_integrated["read_bytes"] += phys["read_bps"] * dt
        physical_integrated["write_bytes"] += phys["write_bps"] * dt
        physical_integrated["total_bytes"] += phys["total_bps"] * dt
        peak["physical_read_bps"] = max(peak["physical_read_bps"], phys["read_bps"])
        peak["physical_write_bps"] = max(peak["physical_write_bps"], phys["write_bps"])
        peak["physical_total_bps"] = max(peak["physical_total_bps"], phys["total_bps"])
        if args.max_gpu_dedicated_usage_bytes:
            gpu = gpu_memory_snapshot(max(0.05, args.gpu_sample_ms / 1000.0))
            if not gpu["status"].startswith("active"):
                stop_reason = "gpu_counter_failed"
                gpu = dict(gpu0, dedicated_bytes=0, shared_bytes=0)
            peak["gpu_dedicated_bytes"] = max(peak["gpu_dedicated_bytes"], gpu["dedicated_bytes"])
            peak["gpu_shared_bytes"] = max(peak["gpu_shared_bytes"], gpu["shared_bytes"])
        else:
            gpu = {"dedicated_bytes": 0, "shared_bytes": 0, "status": "not_requested"}
        system_available = int(psutil.virtual_memory().available)
        disk_free = int(shutil.disk_usage(outdir).free)
        rows.append({"elapsed_s": now - t0, "rss_bytes": rss, "private_bytes": private, "read_bps": read_bps, "read_bytes": int(io.read_bytes) if io else 0, "system_available_bytes": system_available, "disk_free_bytes": disk_free, "system_cache_bytes": system_cache_bytes(), "gpu_dedicated_bytes": gpu["dedicated_bytes"], "gpu_shared_bytes": gpu["shared_bytes"], "physical_read_bps": phys["read_bps"], "physical_write_bps": phys["write_bps"], "physical_total_bps": phys["total_bps"], "physical_read_bytes_integral": physical_integrated["read_bytes"], "physical_write_bytes_integral": physical_integrated["write_bytes"], "physical_total_bytes_integral": physical_integrated["total_bytes"]})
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
        elif args.max_gpu_dedicated_usage_bytes and gpu["dedicated_bytes"] > args.max_gpu_dedicated_usage_bytes:
            stop_reason = "gpu_dedicated_usage_exceeded"
        elif args.max_physical_disk_bps and phys["total_bps"] > args.max_physical_disk_bps:
            stop_reason = "physical_disk_rate_exceeded"
        if stop_reason:
            job_assigned = bool(job is not None and job.handle and result["guard_enforcement"].get("windows_job_process_memory") == "assigned")
            if job_assigned and job.terminate():
                result["guard_enforcement"]["tree_termination_method"] = "TerminateJobObject_only_processes_in_own_job"
            else:
                terminate_tree(child.pid)
                result["guard_enforcement"]["tree_termination_method"] = "psutil_descendant_tree_fallback_no_job_or_job_termination_failed"
            break
        last_io, last_t = io, now
        time.sleep(max(0.02, args.sample_ms / 1000.0))

    rc = child.wait()
    if hasattr(child, "close_handles"):
        child.close_handles()
    wall = time.perf_counter() - t0
    with samples_path.open("w", newline="") as f:
        fields = ["elapsed_s", "rss_bytes", "private_bytes", "read_bps", "read_bytes", "system_available_bytes", "disk_free_bytes", "system_cache_bytes", "gpu_dedicated_bytes", "gpu_shared_bytes", "physical_read_bps", "physical_write_bps", "physical_total_bps", "physical_read_bytes_integral", "physical_write_bytes_integral", "physical_total_bytes_integral"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    io1 = rows[-1] if rows else {}
    result.update({
        "returncode": rc,
        "wall_seconds": wall,
        "peak": peak,
        "process_io_delta_last_live_sample": {"read_bytes": max(0, int(io1.get("read_bytes", 0)) - int(io0.read_bytes)) if io0 and io1 else 0},
        "system_cache_telemetry": {"method": "global OS file-cache bytes sampled in parallel; useful as an upper-bound/no-change signal but not exact per-process attribution", "initial_bytes": int(cache0), "last_live_sample_bytes": int(io1.get("system_cache_bytes", 0)) if io1 else 0, "last_minus_initial_bytes": (int(io1.get("system_cache_bytes", 0)) - int(cache0)) if io1 else 0},
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "samples": str(samples_path),
        "child_cwd_created_by_guard": str(created_dir),
        "gpu_memory_final_sample": gpu,
        "physical_disk_integrated_bytes_approx": {k: int(v) for k, v in physical_integrated.items()},
    })
    if result["physical_disk"]["status"] != "active_english_pdh":
        result["physical_disk_integrated_bytes_approx"] = None
    if stop_reason:
        result["status"] = "STOPPED_BY_GUARD"
        result["stop_reason"] = stop_reason
    elif not rows and args.max_physical_disk_bps:
        result["status"] = "FAIL_NO_PHYSICAL_DISK_SAMPLES"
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
    physdisk.close()
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": result["status"], "rc": rc, "peak": peak, "output": str(out_path)}, indent=2))
    return 0 if result["status"] == "PASS_PROCESS_EXITED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
