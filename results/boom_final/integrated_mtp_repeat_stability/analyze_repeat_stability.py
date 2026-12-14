#!/usr/bin/env python3
"""Summarize paired integrated-MTP repeat-stability probes."""
import argparse, hashlib, json, statistics
from pathlib import Path

METRICS = [
    "accepted_decode_tps_server",
    "accepted_end_to_end_tps",
    "read_bytes_per_accepted_output",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def arm_rows(doc, label):
    return doc["summary_by_arm"][label]


def stats(xs):
    return {
        "mean": statistics.mean(xs),
        "stdev": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "min": min(xs),
        "max": max(xs),
        "values": xs,
    }


def summarize_pair(base, cache, tag="nostats"):
    nospec_path = base / f"cache{cache}_v13_{tag}_r3_nospec" / "streaming_external_mtp_probe.json"
    mtp_path = base / f"cache{cache}_v13_{tag}_r3_nmax1" / "streaming_external_mtp_probe.json"
    nospec = load(nospec_path)
    mtp = load(mtp_path)
    nr = arm_rows(nospec, "nospec")
    mr = arm_rows(mtp, "nmax1")
    out = {
        "raw": {
            "nospec_path": str(nospec_path),
            "nospec_sha256": sha256(nospec_path),
            "nmax1_path": str(mtp_path),
            "nmax1_sha256": sha256(mtp_path),
        },
        "model": nospec["model"],
        "server_binary": nospec["arms"][0]["server_cmd"][0],
        "exact_tokens_content_all_rows": all(
            a.get("tokens_sha256") == b.get("tokens_sha256") and a.get("content_sha256") == b.get("content_sha256")
            for a, b in zip(nospec["arms"][0]["rows"], mtp["arms"][0]["rows"])
        ),
        "memory": {
            "nospec_max_process_vram_mib": max((x.get("process_memory_mib") or 0) for x in nospec["arms"][0]["gpu_samples"]),
            "nmax1_max_process_vram_mib": max((x.get("process_memory_mib") or 0) for x in mtp["arms"][0]["gpu_samples"]),
            "nospec_vmhwm_final_bytes": nospec["arms"][0]["memory_final"].get("VmHWM"),
            "nmax1_vmhwm_final_bytes": mtp["arms"][0]["memory_final"].get("VmHWM"),
        },
        "metrics": {},
    }
    out["memory"]["vram_delta_mib"] = out["memory"]["nmax1_max_process_vram_mib"] - out["memory"]["nospec_max_process_vram_mib"]
    out["memory"]["vmhwm_delta_bytes"] = out["memory"]["nmax1_vmhwm_final_bytes"] - out["memory"]["nospec_vmhwm_final_bytes"]
    nkey = {(r["case"], r["repeat"]): r for r in nr}
    mkey = {(r["case"], r["repeat"]): r for r in mr}
    keys = [k for k in sorted(nkey) if k in mkey]
    out["paired_keys"] = [{"case": c, "repeat": r} for c, r in keys]
    for metric in METRICS:
        nv = [nkey[k][metric] for k in keys]
        mv = [mkey[k][metric] for k in keys]
        ratios = [b / a for a, b in zip(nv, mv)]
        by_case = {}
        for case in sorted({k[0] for k in keys}):
            case_ratios = [ratio for (c, _), ratio in zip(keys, ratios) if c == case]
            by_case[case] = stats(case_ratios)
        out["metrics"][metric] = {
            "nospec": stats(nv),
            "nmax1": stats(mv),
            "paired_ratio": stats(ratios),
            "paired_ratio_by_case": by_case,
        }
    return out


def summarize_single(base, name, label="nospec"):
    path = base / name / "streaming_external_mtp_probe.json"
    doc = load(path)
    rows = arm_rows(doc, label)
    arm = doc["arms"][0]
    out = {
        "raw_path": str(path),
        "raw_sha256": sha256(path),
        "model": doc["model"],
        "max_process_vram_mib": max((x.get("process_memory_mib") or 0) for x in arm["gpu_samples"]),
        "vmhwm_final_bytes": arm["memory_final"].get("VmHWM"),
        "metrics": {},
    }
    for metric in METRICS:
        out["metrics"][metric] = stats([r[metric] for r in rows])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/boom_final/integrated_mtp_repeat_stability/raw")
    ap.add_argument("--out", default="results/boom_final/integrated_mtp_repeat_stability/INTEGRATED_MTP_REPEAT_STABILITY.json")
    args = ap.parse_args()
    base = Path(args.base)
    doc = {
        "schema": "qwen4boom.integrated-mtp-repeat-stability.v1",
        "status": "CACHE4096_UNPACED_TEXT_REPEAT_POSITIVE_BUT_PACED1400_NEGATIVE__CACHE3584_NEUTRAL__MTP_NOT_OWNER_RECOMMENDED",
        "methodology": {
            "shape": "Linux/T4 Vulkan v13, integrated denseC MTP model, c1024, strict taskset 2 CPUs, b2/ub2, parallel-read, no-warmup, math+code, 48 accepted output tokens per row, 3 repeats per case; cache4096 has unpaced and 1.4GB/s-paced paired arms",
            "pairing": "nospec and nmax1/pmin0.5 run in separate cold server processes but identical ordered prompt/repeat sequence; analyzer pairs rows by case+repeat keys; arms are not interleaved or randomized",
            "low_perturbation": "stream stats disabled because v13 does not implement LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH; this avoids byte-by-byte expert upload hashing contamination",
            "exactness": "token/content hashes compared row-by-row",
            "boundary": "unpaced Linux/T4 diagnostic, not RX570/Windows proof; rows form one ordered math/code trajectory inside each server process and share cache, so they mix cold/warmed behavior and are not independent stationary repeats; process read bytes are full prompt+decode direct-I/O process accounting, not decode-only or strict physical sector proof",
        },
        "cache3584": summarize_pair(base, 3584),
        "cache4096": summarize_pair(base, 4096),
        "cache4096_paced1400": summarize_pair(base, 4096, "paced1400"),
        "densec_nonextn_cache4096_nospec_control": summarize_single(base, "densec_nonextn_cache4096_v13_nostats_r3_nospec"),
        "densec_nonextn_cache4096_paced1400_nospec_control": summarize_single(base, "densec_nonextn_cache4096_v13_paced1400_r3_nospec"),
        "vision_memory": {},
        "interpretation": [
            "At cache3584, paired decode ratio is statistically noise around unity while bytes per accepted token are consistently higher under MTP; do not recommend MTP there as a speed lever.",
            "At cache4096 unpaced, all six paired decode ratios exceed 1 and mean +12.7%; this is reproducible within the ordered warmed-cache text-only T4 boundary, despite bytes per accepted token remaining +3.9%. It is not general causal proof because math/code responses differ and arms are not randomized/interleaved.",
            "At cache4096 paced to 1.4GB/s, the win reverses: paired decode ratio mean 0.942 and end-to-end ratio 0.914, because MTP still increases bytes per accepted token. Therefore MTP is not owner-recommendable under the bandwidth cap and should be optional diagnostic-only.",
            "MTP is therefore cache-size/headroom/bandwidth conditional and is not a byte-reduction mechanism.",
            "Integrated nospec and denseC-noNextn nospec have identical process-read byte sequences and exact row token/content hashes in both unpaced and paced controls; speed differences between those nospec controls are within high run noise. Stripping noNextn reduces package size but does not itself remove the cache4096 vision VRAM problem.",
        ],
    }
    vision_specs = {
        "densec_nonextn_cache4096_q8mmproj_nospec": (
            "densec_nonextn_cache4096_vision_memory.json",
            "cache4096 with GPU q8 mmproj remains above the 6GiB gate even for noNextn/nospec; cache4096 vision is not solved by stripping NextN",
        ),
        "densec_nonextn_cache4096_q3mmproj_nospec": (
            "densec_nonextn_cache4096_mmprojq3_vision_memory.json",
            "cache4096 with diagnostic GPU q3-requant mmproj is still slightly above the 6GiB gate; do not treat q3 mmproj as solving cache4096 vision",
        ),
        "densec_nonextn_cache3584_q8mmproj_nospec": (
            "densec_nonextn_cache3584_vision_memory.json",
            "cache3584 with GPU q8 mmproj fits the 6GiB gate in the simple vision probe and is the practical complete-candidate memory point",
        ),
    }
    for name, (filename, interpretation) in vision_specs.items():
        vision_path = base / filename
        if vision_path.exists():
            vision = load(vision_path)
            doc["vision_memory"][name] = {
                "raw_path": str(vision_path),
                "raw_sha256": sha256(vision_path),
                "status": vision["status"],
                "content": vision["content"],
                "max_process_vram_mib": vision["max_process_vram_mib"],
                "headroom_to_6144_mib": vision["headroom_to_6144_mib"],
                "interpretation": interpretation,
            }
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({"out": args.out, "sha256": sha256(args.out), "status": doc["status"]}))


if __name__ == "__main__":
    main()
