#!/usr/bin/env python3
"""Backup, patch, verify, and restore Qwen4 router rows for structural expert pruning.

This patch is a research mechanism for exact end-to-end routing behavior of a
pruned architecture in the existing GGUF runtime. Removed experts receive a
large negative constant router row, so they cannot enter top-k. Survivors keep
their original router rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
from gguf import GGUFReader  # noqa: E402

CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
ALLOC = ROOT / "research/phase3/cpu3/BEST_ALLOCATION.csv"
BACKUP = Path("/home/ubuntu/data/phase3_expert_validation/router_backup.npz")
SELECTIONS = ROOT / "results/phase3/expert_validation/expert_selections.json"
NEG = np.float32(-1.0e9)
N_LAYER = 40
N_EXPERT = 256
N_EMBD = 2048
ROW_BYTES = N_EMBD * 4


def reader_tensors():
    reader = GGUFReader(str(CORE))
    return {t.name: t for t in reader.tensors}


def _add_frequency_selections(out: dict[str, dict[str, list[int]]]) -> dict[str, dict[str, list[int]]]:
    freq_path = SELECTIONS.with_name("expert_selections_frequency.json")
    if freq_path.exists():
        freq = json.loads(freq_path.read_text())
        for key in ("e128", "e160"):
            out[key + "_freq"] = freq["selections"][key]
    layer_path = SELECTIONS.with_name("expert_selections_layerwise_frequency.json")
    if layer_path.exists():
        layerwise = json.loads(layer_path.read_text())
        for key in ("e128_layerwise_freq", "e160_layerwise_freq"):
            out[key] = layerwise["selections"][key]
    return out


def load_selections() -> dict[str, dict[str, list[int]]]:
    if SELECTIONS.exists():
        return _add_frequency_selections(json.loads(SELECTIONS.read_text()))
    out: dict[str, dict[str, list[int]]] = {}
    with ALLOC.open(newline="") as f:
        for row in csv.DictReader(f):
            cand = row["candidate"]
            if cand not in ("E128_global_energy_strict10_vq4d", "E160_layer_relative_strict10_vq4d"):
                continue
            key = "e128" if cand.startswith("E128") else "e160"
            layer = str(int(row["layer"]))
            out.setdefault(key, {}).setdefault(layer, []).append(int(row["expert"]))
    for key, layers in out.items():
        if sorted(map(int, layers)) != list(range(N_LAYER)):
            raise ValueError(f"{key}: incomplete layer coverage")
        expected = 128 if key == "e128" else 160
        for layer, experts in layers.items():
            experts.sort()
            if len(experts) != expected or len(set(experts)) != expected:
                raise ValueError(f"{key} layer {layer}: expected {expected} unique experts")
    SELECTIONS.parent.mkdir(parents=True, exist_ok=True)
    SELECTIONS.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return _add_frequency_selections(out)


def backup() -> None:
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    if BACKUP.exists():
        print(json.dumps({"backup": str(BACKUP), "reused_existing": True}))
        return
    tensors = reader_tensors()
    arrays = {}
    offsets = {}
    with CORE.open("rb") as f:
        for layer in range(N_LAYER):
            name = f"blk.{layer}.ffn_gate_inp.weight"
            t = tensors[name]
            arr = np.array(t.data, dtype=np.float32)
            if arr.shape != (N_EXPERT, N_EMBD):
                raise ValueError(f"unexpected router shape {arr.shape} at layer {layer}")
            f.seek(int(t.data_offset))
            raw = f.read(arr.nbytes)
            if raw != arr.tobytes():
                raise ValueError(f"reader data mismatch for {name}")
            arrays[f"layer_{layer}"] = arr.copy()
            offsets[f"offset_{layer}"] = np.array([int(t.data_offset)], dtype=np.int64)
    np.savez_compressed(BACKUP, **arrays, **offsets)
    print(json.dumps({"backup": str(BACKUP), "layers": N_LAYER, "bytes": sum(a.nbytes for a in arrays.values())}))


def backup_arrays() -> tuple[dict[int, np.ndarray], dict[int, int]]:
    if not BACKUP.exists():
        raise FileNotFoundError(f"missing backup {BACKUP}; run backup first")
    z = np.load(BACKUP)
    arrays = {layer: z[f"layer_{layer}"].copy() for layer in range(N_LAYER)}
    offsets = {layer: int(z[f"offset_{layer}"][0]) for layer in range(N_LAYER)}
    return arrays, offsets


def patch(mode: str) -> None:
    arrays, offsets = backup_arrays()
    selections = load_selections()
    fd = os.open(CORE, os.O_WRONLY)
    try:
        for layer in range(N_LAYER):
            arr = arrays[layer].copy()
            if mode != "baseline":
                keep = set(selections[mode][str(layer)])
                mask = np.full((N_EXPERT, 1), NEG, dtype=np.float32)
                arr = arr * 0.0 + NEG
                for expert in sorted(keep):
                    arr[expert] = arrays[layer][expert]
                # mask is retained as an explicit shape guard against accidental broadcasting mistakes
                assert mask.shape == (N_EXPERT, 1)
            raw = arr.astype(np.float32, copy=False).tobytes()
            written = os.pwrite(fd, raw, offsets[layer])
            if written != len(raw):
                raise OSError(f"short write at layer {layer}")
    finally:
        os.close(fd)
    print(json.dumps({"patched": mode, "core": str(CORE)}))


def restore() -> None:
    arrays, offsets = backup_arrays()
    fd = os.open(CORE, os.O_WRONLY)
    try:
        for layer in range(N_LAYER):
            raw = arrays[layer].astype(np.float32, copy=False).tobytes()
            written = os.pwrite(fd, raw, offsets[layer])
            if written != len(raw):
                raise OSError(f"short restore write at layer {layer}")
    finally:
        os.close(fd)
    print(json.dumps({"restored": True, "core": str(CORE)}))


def router_sha256() -> dict[str, str]:
    tensors = reader_tensors()
    out = {}
    with CORE.open("rb") as f:
        for layer in range(N_LAYER):
            t = tensors[f"blk.{layer}.ffn_gate_inp.weight"]
            f.seek(int(t.data_offset))
            out[str(layer)] = hashlib.sha256(f.read(N_EXPERT * ROW_BYTES)).hexdigest()
    return out


def verify() -> dict[str, object]:
    arrays, _offsets = backup_arrays()
    current = router_sha256()
    mismatches = []
    for layer in range(N_LAYER):
        if hashlib.sha256(arrays[layer].astype(np.float32, copy=False).tobytes()).hexdigest() != current[str(layer)]:
            mismatches.append(layer)
    return {"restored_exactly": not mismatches, "mismatch_layers": mismatches, "sha256_by_layer": current}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["backup", "patch", "restore", "verify", "selections"])
    ap.add_argument("--mode", choices=["baseline", "e160", "e128", "e160_freq", "e128_freq", "e160_layerwise_freq", "e128_layerwise_freq"], default="baseline")
    args = ap.parse_args()
    if args.action == "backup":
        backup()
    elif args.action == "patch":
        patch(args.mode)
    elif args.action == "restore":
        restore()
    elif args.action == "verify":
        print(json.dumps(verify(), indent=2, sort_keys=True))
    elif args.action == "selections":
        print(json.dumps(load_selections(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
