#!/usr/bin/env python3
"""Summarize accepted-output speed/bytes/acceptance from streaming_external_mtp_probe JSON."""
import json, statistics, sys

def summarize(path):
    d = json.load(open(path))
    out = {"exact_tokens_vs_nospec": d.get("exact_tokens_vs_nospec"), "arms": {}}
    for arm in d["arms"]:
        rows = []
        for r in arm["rows"]:
            t = r.get("timings") or {}
            n = t.get("predicted_n") or len(r.get("tokens") or [])
            rows.append({
                "case": r["case"], "repeat": r["repeat"], "accepted_output_tokens": n,
                "accepted_decode_tps": t.get("predicted_per_second"),
                "end_to_end_tps": n / r["wall_seconds"] if n else None,
                "process_read_mb": r.get("process_read_bytes_delta", 0) / 1e6,
                "read_mb_per_output": r.get("process_read_bytes_delta", 0) / n / 1e6 if n else None,
                "draft_tokens": t.get("draft_n"), "accepted_draft_tokens": t.get("draft_n_accepted"),
                "target_decode_batches": r.get("metrics_delta", {}).get("llamacpp:n_decode_total"),
            })
        warm = [x for x in rows if x["repeat"] > 0] or rows
        drafts = sum(x["draft_tokens"] or 0 for x in warm)
        acc = sum(x["accepted_draft_tokens"] or 0 for x in warm)
        batches = sum(x["target_decode_batches"] or 0 for x in warm)
        out["arms"][arm["label"]] = {
            "rows": rows,
            "warm_mean_accepted_decode_tps": statistics.mean(x["accepted_decode_tps"] for x in warm),
            "warm_mean_end_to_end_tps": statistics.mean(x["end_to_end_tps"] for x in warm),
            "warm_mean_read_mb_per_output": statistics.mean(x["read_mb_per_output"] for x in warm),
            "warm_draft_acceptance": acc / drafts if drafts else None,
            "warm_acceptance_length_including_target": (acc + sum(1 for x in warm if x["draft_tokens"])) / batches if drafts and batches else None,
            "memory_final": arm.get("memory_final"),
            "max_process_vram_mib": max((g.get("process_memory_mib") or 0) for g in arm.get("gpu_samples", [])),
            "server_cmd": arm.get("server_cmd"),
        }
    return out

if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2))
