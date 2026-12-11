#!/usr/bin/env python3
"""Calibration-frequency exact-row exception audit on top of the compact CPS3 fallback."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from phase13_common import OUT, ROOT, json_dump, load_all, write_csv
from cp_trellis import convert_bf16_cp_payload_to_log8, decode_cp_rows_native, load_hyb_lut
from learned_decoder_screen import RowDenoiser, apply_denoiser
from run_cp_pareto import evaluate_functional, exact_forward_cache

# Fixed audit budget scenarios; they are not validation-fitted thresholds.
# Selection uses calibration access counts only. Production uses the all-observed
# endpoint because its byte cost is small, not because validation chose a threshold.
EXCEPTION_COUNTS = (1000, 5000, 20000, None)  # None means every calibration-observed row
EXCEPTION_HEADER_BYTES = 4096
EXCEPTION_RECORD_BYTES = 4 + 256  # uint32 canonical row id + exact BF16 row payload
BASE_COMPLETE_PROJECTION = 9883495008
BASE_MARGIN = 116504992


def load_production_denoiser(path) -> RowDenoiser:
    z = np.load(path)
    model = RowDenoiser().float()
    sd = {k.replace("__", "."): torch.from_numpy(z[k].astype(np.float32)) for k in z.files}
    model.load_state_dict(sd)
    return model.eval()


def main() -> None:
    torch.set_grad_enabled(False)
    rows, seqs, weights, _grams = load_all()
    _centers, lut = load_hyb_lut()
    exact_cache = exact_forward_cache(seqs, weights)

    payload0 = convert_bf16_cp_payload_to_log8(np.load(OUT / "cp1p0_bf16_payload.npy"), 1.0)
    scale_indices = np.load(OUT / "cp1p0_s3_scale_indices.npz")
    scale_table = scale_indices["centers_u8"].astype(np.uint8)
    indices = scale_indices["indices_u8"].astype(np.int64)
    payload = payload0.copy()
    payload[:, -1] = scale_table[indices]
    base = decode_cp_rows_native(payload, lut, 1.0, "log8", ROOT)
    model = load_production_denoiser(OUT / "cp1p0_s3_mlp_denoiser_weights.npz")
    base = apply_denoiser(model, base, rows["heads"].astype(np.int64))

    base_fm = evaluate_functional(base, rows, seqs, weights, exact_cache)

    order = np.argsort(-rows["cal_counts"], kind="stable")
    order = order[rows["cal_counts"][order] > 0]
    total_cal = int(rows["cal_counts"].sum())
    total_val = int(rows["val_counts"].sum())
    records = []
    t0 = time.perf_counter()
    for n in EXCEPTION_COUNTS:
        take = len(order) if n is None else min(n, len(order))
        selected = order[:take]
        dec = base.copy()
        dec[selected] = rows["values"][selected]
        fm = evaluate_functional(dec, rows, seqs, weights, exact_cache)
        exception_bytes = EXCEPTION_HEADER_BYTES + EXCEPTION_RECORD_BYTES * take
        rec = {
            "candidate": f"cps3_functional_plus_exact_exceptions{take}",
            "exception_rows": take,
            "selection": ("all calibration-observed canonical row ids" if n is None else "top calibration-frequency canonical row ids; ties deterministic by sorted row table order") + "; validation counts not used",
            "exception_format_bytes": exception_bytes,
            "exception_format_accounting": "4096-byte header + per-row uint32 canonical row id + 256-byte exact BF16 row; fallback table still present, so exceptions are additive bytes",
            "calibration_access_coverage": float(rows["cal_counts"][selected].sum() / total_cal),
            "validation_access_coverage_diagnostic": float(rows["val_counts"][selected].sum() / total_val),
            "complete_projection_with_phase13_coordinated_nonple_bytes": BASE_COMPLETE_PROJECTION + exception_bytes,
            "margin_to_10gb_with_phase13_coordinated_nonple": BASE_MARGIN - exception_bytes,
            **fm,
            "evidence": "MEASURED bounded exact-operator validation; exception selection calibration-only; downstream KLD/PPL NOT_MEASURED",
        }
        records.append(rec)
        print(json.dumps({"event": "exception_variant", "rows": take, "out": fm["validation_output_mean"], "unseen": fm["validation_majority_unseen_output_mean"], "coverage": rec["validation_access_coverage_diagnostic"]}, sort_keys=True))

    write_csv(OUT / "EXCEPTION_MEMORY_PARETO.csv", records)
    json_dump(OUT / "EXCEPTION_MEMORY_AUDIT.json", {
        "base_candidate": "cp1p0_s3_mlp_denoiser",
        "base_validation_output_mean": float(base_fm["validation_output_mean"]),
        "base_margin": BASE_MARGIN,
        "exception_counts_protocol": list(EXCEPTION_COUNTS),
        "selection_rule": "calibration frequency only; validation access coverage and validation quality are diagnostics, not fitting inputs",
        "exception_record_bytes": EXCEPTION_RECORD_BYTES,
        "exception_header_bytes": EXCEPTION_HEADER_BYTES,
        "train_wall_time_s": time.perf_counter() - t0,
        "records": records,
    })
    print(json.dumps({"event": "exception_memory_screen_complete", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
