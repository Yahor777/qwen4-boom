"""Offline consistency checks. Optionally verify the actual GGUFs in a directory."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_package(directory):
    manifest = load("BEST_RUNNABLE_MANIFEST.json")
    ledger = load("ledger.json")
    with (ROOT / "tensors.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 1239, "tensor count")
    total = 0
    for entry, file in zip(manifest["files"], ledger["files"], strict=True):
        name = entry["file"]
        require(all(entry[k] == file[k] for k in ("file", "bytes", "sha256")), name)
        tensors = [row for row in rows if row["file"] == name]
        require(len(tensors) == file["tensors"], name)
        end = file["header_including_pad"]
        for t in tensors:
            require(end + int(t["gap_before"]) == int(t["offset"]), t["name"])
            size = int(t["bytes"])
            require(size == int(t["code_or_raw_bytes"]) + int(t["scale_aux_bytes"]), t["name"])
            end = int(t["offset"]) + size
        require(end + file["trailing"] == entry["bytes"], name)
        total += entry["bytes"]
        if directory:
            path = directory / name
            require(path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"], name)
    require(total == manifest["package_bytes"] == ledger["total_bytes"] <= 20_000_000_000, "bytes")
    require(sum(int(t["logical_bytes_per_text_token"]) for t in rows) == ledger["logical_step"], "scan")


def check_evidence():
    joint = load("JOINT_ACCEPTANCE.json")
    for name, key in [(joint["results"], "results_sha256"), ("bench.py", "bench_sha256"),
                      ("BEST_RUNNABLE_MANIFEST.json", "manifest_sha256")]:
        require(digest(ROOT / name) == joint[key], name)
    run = load(joint["results"])
    require(run["cmd"] == joint["cmd"] and run["peak_sampled"] == joint["peak_sampled"], "configuration")
    log = Path(joint["results"]).with_suffix(".log").name
    require(load("logs.json")[log]["sha256"] == joint["log_sha256"], "server log")
    require(run["affinity"] == joint["affinity"] and run["total_s"] == joint["wall_s"], "job")
    require([r["accepted_per_s"] for r in run["requests"]] == joint["single_tps"], "single rates")
    require({r["expected"] for r in run["vision"]} == {"red", "blue", "green"}, "vision inputs")
    require(all(r["answer"] == r["expected"] for r in run["vision"]), "vision answers")
    concurrent = run["concurrent"]
    requests = concurrent["requests"]
    require([r["accepted_per_s"] for r in requests] == joint["concurrent_tps"], "client rates")
    require(len(requests) == len({r["expected"] for r in requests}) == 10, "marker count")
    require(len(run["requests"]) == 3, "single request count")
    for r in run["requests"] + requests:
        count = len(r["ids"])
        require(count == r["timing"]["predicted_n"], "token count")
        require(math.isclose(count / r["seconds"], r["accepted_per_s"]), "rate")
    for r in requests:
        require(r["text"].strip().startswith(r["expected"]), "wrong answer")
        require(all(v["expected"] not in r["text"] for v in requests if v != r), "mixed markers")
    require(math.isclose(sum(len(r["ids"]) for r in requests) / concurrent["seconds"],
                         concurrent["aggregate"]), "aggregate")
    trace = load("trace93.json")
    require(trace["n_positions"] == 93 and trace["cold_unique_keys"] == 35220, "trace identity")
    require(trace["cold_first_read_bytes"] == 35220 * 4608, "cold reads")
    expected_misses = {2785280: 476160, 11141120: 476160, 57000000: 35492, 59768832: 35262}
    require([r["requested_cap_bytes"] for r in trace["runs"]] == list(expected_misses), "cache caps")
    for replay in trace["runs"]:
        cap = replay["requested_cap_bytes"]
        require(replay["slots"] == cap // 4352 and replay["cap_payload"] == replay["slots"] * 4352, "slots")
        misses = sum(s["demands"] - s["hits"] for s in replay["seq"])
        require(misses == expected_misses[cap] and replay["proc_read_total"] == misses * 4608, "misses")
        reads = sum(s["proc_io"][0] for s in replay["seq"])
        require(reads == replay["proc_read_total"] == sum(s["requested_read"] for s in replay["seq"]), "IO")
        require(reads / 93 == replay["proc_read_per_position"], "positions")
    scores = load("scores.json")
    inputs = load("captures.json")["inputs"]
    training = load("training.json")
    require(set(scores) == {"tf", "hy", *training["runs"]}, "missing variant")
    require(all(r["bytes"] == 278528 for r in training["runs"].values()), "unequal dictionary")
    for name, result in scores.items():
        require(result["docs"].keys() == scores["tf"]["docs"].keys(), name)
        for doc, row in result["docs"].items():
            ref = scores["tf"]["docs"][doc]
            if name in ("tf", "hy"):
                capture = inputs[f"{name}/{doc}"]
                require(capture["tokens"] == row["token_sha256"], doc)
                require(capture["logits"] == row["logits_sha256"], doc)
            require(row["token_sha256"] == ref["token_sha256"] and row["rows"] == ref["rows"], doc)
        require(sum(row["rows"] for row in result["docs"].values()) == 440, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    check_package(args.weights)
    check_evidence()
    print("Consistent evidence. GGUF verification", "complete" if args.weights else "skipped")
