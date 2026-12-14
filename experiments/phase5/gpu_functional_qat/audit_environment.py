#!/usr/bin/env python3
import json, os, platform, shutil, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase5/gpu_functional_qat/GPU_ENVIRONMENT.json"

def run(cmd):
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=20)
        return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as exc:
        return {"error": repr(exc)}

def main():
    out = {
        "timestamp_unix": time.time(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nvidia_smi": run(["nvidia-smi"]),
        "nvidia_smi_processes": run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]),
        "git": run(["git", "-C", str(ROOT), "status", "--short", "--branch"]),
        "disk": shutil.disk_usage(ROOT)._asdict(),
        "memory_bytes": {},
        "torch": {},
    }
    try:
        with open("/proc/meminfo") as f:
            out["memory_bytes"] = {x.split(":")[0]: int(x.split()[1]) * 1024 for x in f if x.split(":")}
    except Exception as exc:
        out["memory_bytes_error"] = repr(exc)
    try:
        import torch
        out["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
        }
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            out["torch"].update({
                "device_name": torch.cuda.get_device_name(0),
                "free_vram_bytes": int(free),
                "total_vram_bytes": int(total),
                "capability": torch.cuda.get_device_capability(0),
            })
    except Exception as exc:
        out["torch"] = {"error": repr(exc)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(OUT)

if __name__ == "__main__":
    main()
