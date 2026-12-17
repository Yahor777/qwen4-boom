"""Read-only local Qwen4-Boom audit. No model loads, deletion, or network."""
import json
from pathlib import Path
import shutil
import statistics

ROOT = Path("E:/")
MODELS = ROOT / "qwen4-boom-models"
RESULTS = ROOT / "qwen4-boom-final" / "results"
GIB = 1024**3

def main():
    disk = shutil.disk_usage(ROOT)
    print(f"E: free {disk.free/GIB:.2f} GiB")
    seen = set()
    total = 0
    for p in sorted(MODELS.rglob("*")):
        if not p.is_file():
            continue
        s = p.stat()
        if s.st_size < 100_000_000:
            continue
        identity = (s.st_dev, s.st_ino) if s.st_ino else str(p)
        unique = identity not in seen
        seen.add(identity)
        total += s.st_size if unique else 0
        print(f"{s.st_size:14,d} B  {p.name} {'[hardlink duplicate]' if not unique else ''}")
    print(f"Unique large-file logical bytes: {total:,}")
    print("\nExisting benchmarks (read-only; not new runs):")
    for p in sorted(RESULTS.glob("*bench256.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8-sig"))
            s = d["summary"]
            peak = d.get("process_peak_observed", {})
            cmd = d.get("server_cmd", [])
            def option(k):
                return cmd[cmd.index(k)+1] if k in cmd and cmd.index(k)+1<len(cmd) else None
            v = peak.get("gpu_dedicated_bytes")
            r = peak.get("rss_bytes")
            rates = [x["accepted_output_tokens_per_second_after_ttft"] for x in d.get("measurements",[]) if x.get("completion_tokens",0)>=256 and "accepted_output_tokens_per_second_after_ttft" in x]
            print(json.dumps({"file":p.name,"status":d.get("status"),"model":Path(d["model"]).name,"binary":cmd[0] if cmd else None,"ngl":option("-ngl"),"vision": "--mmproj" in cmd,"context":d.get("context"),"parallel":d.get("parallel"),"affinity":d.get("affinity_logical_processors"),"valid":s.get("valid_256plus"),"decode_mean":s.get("decode_after_ttft_tps_mean"),"decode_median":statistics.median(rates) if rates else None,"end_to_end_mean":s.get("end_to_end_tps_mean"),"rss_gib":round(r/GIB,3) if r is not None else None,"private_gib":round(peak["private_bytes"]/GIB,3) if "private_bytes" in peak else None,"dedicated_gib":round(v/GIB,3) if v is not None else None,"rss_over_cap":r>2*GIB if r is not None else None,"dedicated_over_cap":v>3*GIB if v is not None else None,"physical_device_read_mb_per_completion_token":round(s["physical_disk_read_bytes_total_delta"]/sum(x.get("completion_tokens",0) for x in d["measurements"])/1e6,3) if s.get("physical_disk_read_bytes_total_delta") is not None and sum(x.get("completion_tokens",0) for x in d.get("measurements",[])) else None},ensure_ascii=False))
        except (OSError,ValueError,KeyError,TypeError) as e:
            print(f"SKIP {p.name}: {e}")
    print("No joint PASS inferred. Device reads include other processes; RSS does not account for all system cache; sampled peak is not enforcement. Compare only matching binaries, vision config, affinity, and workloads.")

if __name__ == "__main__":
    main()
