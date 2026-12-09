#!/usr/bin/env python3
"""Build the compact committed source row/token set from Phase5/6/7 source artifacts.

This one-time extraction needs the large local teacher cache.  Normal runtime-handoff
reproduction does not rerun it: HANDOFF_SOURCE_ROWS.npz is committed and export_runtime_handoff.py
consumes that compact artifact directly.
"""
from __future__ import annotations

import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime_reference import HEADS, VALID_ROW_END, WIDTH, bf16_u16  # noqa: E402

OUT = ROOT / "results" / "phase8" / "ple_deployment"
P7 = ROOT / "results" / "phase7" / "ple_variable_rate"
TEACHER = ROOT / "data" / "phase5" / "ple_compensation" / "teacher_activations_s256_all.npz"


def savez_deterministic(path: Path, **arrays: np.ndarray) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(arrays):
            bio = BytesIO()
            np.save(bio, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, bio.getvalue(), compresslevel=6)


def teacher_row_values(z: np.lib.npyio.NpzFile) -> dict[int, np.ndarray]:
    out = {}
    for key in sorted(k for k in z.files if k.endswith("_rows")):
        pfx = key[:-5]
        rows = z[key].reshape(-1)
        emb = z[f"{pfx}_ple_embedding"].reshape(-1, HEADS, WIDTH).reshape(-1, WIDTH)
        for rid, val in zip(rows, emb):
            out.setdefault(int(rid), val.astype(np.float32))
    return out


def main() -> None:
    stats = np.load(P7 / "ROW_STATS.npz")
    stat_ids = stats["row_id"].astype(np.int64)
    stat_counts = stats["calibration_count"].astype(np.uint32)
    observed = stat_counts > 0

    zr = np.load(ROOT / "data" / "phase6_random_rows.npz")
    random_ids_all = zr["ids"].astype(np.int64)
    random_u16_all = zr["u16"].astype(np.uint16)
    random_pick = np.concatenate([np.arange(16) + h * 1024 for h in range(HEADS)])
    selected_ids = list(random_ids_all[random_pick])
    selected_u16 = {int(r): u.copy() for r, u in zip(random_ids_all[random_pick], random_u16_all[random_pick])}

    tz = np.load(TEACHER)
    values = teacher_row_values(tz)
    for h in range(HEADS):
        mask = (stats["head"] == h) & observed
        ids_h = stat_ids[mask]
        counts_h = stat_counts[mask]
        top = ids_h[np.lexsort((ids_h, -counts_h))[:8]]
        for rid0 in top:
            rid = int(rid0)
            if rid not in selected_u16 and rid in values:
                selected_ids.append(rid)
                selected_u16[rid] = bf16_u16(values[rid])
    val_only = (stats["in_validation_sample"] == 1) & (stat_counts == 0)
    for rid0 in stat_ids[val_only][:32]:
        rid = int(rid0)
        if rid not in selected_u16 and rid in values:
            selected_ids.append(rid)
            selected_u16[rid] = bf16_u16(values[rid])

    bz = np.load(OUT / "BOUNDARY_ROWS.npz")
    padding_ids = np.zeros(0, dtype=np.int64)
    padding_u16 = np.zeros((0, WIDTH), dtype=np.uint16)
    for rid0, u in zip(bz["row_id"].astype(np.int64), bz["row_bf16_u16"].astype(np.uint16)):
        rid = int(rid0)
        if rid < VALID_ROW_END and rid not in selected_u16:
            selected_ids.append(rid)
            selected_u16[rid] = u.copy()
        elif rid >= VALID_ROW_END:
            padding_ids = np.append(padding_ids, rid)
            padding_u16 = np.concatenate([padding_u16, u[None, :]], axis=0)

    dedup = []
    seen = set()
    for rid0 in selected_ids:
        rid = int(rid0)
        if rid not in seen and rid in selected_u16:
            seen.add(rid)
            dedup.append(rid)
    ids = np.array(dedup, dtype=np.int64)
    u16 = np.stack([selected_u16[int(r)] for r in ids]).astype(np.uint16)

    nseq = 2
    savez_deterministic(
        OUT / "HANDOFF_SOURCE_ROWS.npz",
        row_id=ids,
        row_bf16_u16=u16,
        padding_row_id=padding_ids,
        padding_row_bf16_u16=padding_u16,
        lookup_tokens=tz["s0_tokens"][:64].astype(np.int64),
        lookup_expected_rows=tz["s0_rows"][:64].astype(np.int64),
        token_row_ids=tz["s0_rows"][:nseq].astype(np.int64),
        token_input_bf16_u16=bf16_u16(tz["s0_ple_embedding"][:nseq].reshape(nseq, HEADS, WIDTH).astype(np.float32)),
    )


if __name__ == "__main__":
    main()
