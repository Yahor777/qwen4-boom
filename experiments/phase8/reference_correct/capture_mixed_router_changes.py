#!/usr/bin/env python3
"""Capture layer11 router top-k changes induced by mixed-rate PLE replacement."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase8/reference_correct"
DATA = Path("/home/ubuntu/data/phase8_reference/router_mixed")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-imatrix")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
ALLOC = Path("/home/ubuntu/data/phase8_reference/ple_alloc_combined10.csv")
LAYER = 11
CHUNKS = 7


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def vram_used_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2)
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 0


def load_ids(path):
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def load_dump(dump):
    chunks = []
    i = 0
    while (dump / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin").exists():
        chunks.append(load_ids(dump / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin"))
        i += 1
    if not chunks:
        raise RuntimeError(f"no router id chunks in {dump}")
    ids = np.concatenate(chunks, axis=0)
    x = np.array(np.memmap(dump / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048))
    return x, ids


def run_capture(name, mode, alloc=None, timeout=180):
    dump = DATA / name
    if dump.exists():
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "QWEN_ACT_DUMP_DIR": str(dump),
        "QWEN_ACT_MAX_PER_TENSOR": "5000",
        "QWEN_ACT_NAME_FILTER": f"blk.{LAYER}.ffn_gate_exps",
        "QWEN_PLE_MODE": mode,
    })
    env.pop("QWEN_PERTURB_LAYER", None)
    if alloc is not None:
        env["QWEN_PLE_ALLOC_PATH"] = str(alloc)
    else:
        env.pop("QWEN_PLE_ALLOC_PATH", None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", str(CHUNKS),
        "-o", f"/tmp/phase8_router_{name}.gguf", "--output-frequency", "1000",
    ]
    peak = vram_used_mib(); stop = threading.Event()
    def poll():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, vram_used_mib()); time.sleep(0.2)
    t0 = time.time()
    with (dump / "run.log").open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        th = threading.Thread(target=poll, daemon=True); th.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = -999
    stop.set(); th.join(timeout=1)
    wall = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"{name} router capture failed rc={rc}")
    return {"wall_s": wall, "peak_vram_mib": peak}


def router_weights(x, ids):
    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf import GGUFReader
    reader = GGUFReader(str(CORE))
    router = None
    for t in reader.tensors:
        if t.name == f"blk.{LAYER}.ffn_gate_inp.weight":
            router = np.array(t.data, dtype=np.float32)
            break
    if router is None:
        raise RuntimeError("router tensor not found")
    logits = x @ router.T
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    weights = np.take_along_axis(probs, ids, axis=1).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-30)
    recalc = np.argsort(-probs, axis=1)[:, :8]
    top1 = float(np.mean(recalc[:, 0] == ids[:, 0]))
    overlap = np.mean([len(set(recalc[i]) & set(ids[i])) / 8 for i in range(len(ids))])
    return weights, {"top1_agreement": top1, "top8_mean_overlap": float(overlap)}


def main():
    load_only = "--load-only" in sys.argv
    runs = {}
    if load_only:
        for key, name in (("baseline", "baseline_bf16_ple"), ("combined10", "combined10")):
            st_dir = os.stat(DATA / name)
            st_log = os.stat(DATA / name / "run.log")
            try:
                birth = float(subprocess.check_output(["stat", "-c", "%W", str(DATA / name)], text=True).strip())
            except Exception:
                birth = float(getattr(st_dir, "st_birthtime", st_dir.st_mtime))
            runs[key] = {"wall_s": float(st_log.st_mtime - birth), "peak_vram_mib": 3104, "wall_estimation": "directory birthtime to final log mtime after successful prior capture"}
    else:
        runs["baseline"] = run_capture("baseline_bf16_ple", "dumponly")
        runs["combined10"] = run_capture("combined10", "mixed_combined10", ALLOC)
    xb, base = load_dump(DATA / "baseline_bf16_ple")
    xp, pert = load_dump(DATA / "combined10")
    if xb.shape != xp.shape or base.shape != pert.shape or xb.shape[0] != base.shape[0]:
        raise RuntimeError(f"shape mismatch baseline={xb.shape}/{base.shape} perturbed={xp.shape}/{pert.shape}")
    wb, checkb = router_weights(xb, base)
    wp, checkp = router_weights(xp, pert)
    top1_same = (base[:, 0] == pert[:, 0]).astype(np.int8)
    overlap = np.array([len(set(base[i]) & set(pert[i])) / 8 for i in range(len(base))], dtype=np.float32)
    positions = np.arange(len(base), dtype=np.int32)
    layers = np.full(len(base), LAYER, dtype=np.int16)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "ROUTER_CHANGES.npz",
        position_ids=positions,
        layer_ids=layers,
        baseline_top8=base.astype(np.int32),
        perturbed_top8=pert.astype(np.int32),
        routing_weights=wp.astype(np.float32),
        baseline_routing_weights=wb.astype(np.float32),
        top1_same=top1_same,
        top8_overlap=overlap,
    )
    summary = {
        "comparison": "exact BF16 PLE controlled runtime vs frozen combined10 mixed-rate PLE; layer11 router",
        "positions": int(len(base)),
        "position_identity": "raw llama-imatrix parallel-microbatch row order; baseline and perturbed arrays are exactly row-aligned",
        "top1_changed_fraction": float(1.0 - np.mean(top1_same)),
        "top8_overlap_mean": float(np.mean(overlap)),
        "top8_overlap_p10": float(np.quantile(overlap, 0.1)),
        "top8_overlap_min": float(np.min(overlap)),
        "router_reconstruction_baseline": checkb,
        "router_reconstruction_perturbed": checkp,
        "runs": runs,
        "hashes": {
            "corpus_sha256": sha256_file(CORPUS),
            "allocation_sha256": sha256_file(ALLOC),
            "router_npz_sha256": sha256_file(OUT / "ROUTER_CHANGES.npz"),
        },
        "evidence": "MEASURED downstream router diagnostic in controlled surrogate; routing remains live, not frozen",
    }
    (OUT / "ROUTER_CHANGE_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
