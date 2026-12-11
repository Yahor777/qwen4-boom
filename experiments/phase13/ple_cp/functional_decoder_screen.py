#!/usr/bin/env python3
"""Calibration-only exact-operator functional training screen for the CPMLP denoiser."""
from __future__ import annotations

import hashlib
import json
import shutil
import time

import numpy as np
import torch

from phase13_common import OUT, ROOT, json_dump, load_all, write_csv
from cp_trellis import convert_bf16_cp_payload_to_log8, decode_cp_rows_native, load_hyb_lut
from learned_decoder_screen import RowDenoiser, apply_denoiser, export_model_npz, row_holdout_metrics
from run_cp_pareto import evaluate_functional, exact_forward_cache
from phase9_common import decomposed_ple_forward


def calibration_sequence_data(rows: dict, seqs: list[dict]) -> tuple[np.ndarray, list[dict]]:
    ids = rows["ids"]
    unique = []
    raw = []
    for s in seqs:
        if s["split"] != "calibration":
            continue
        rowidx = np.searchsorted(ids, s["rows"].reshape(-1)).reshape(s["rows"].shape)
        if not np.array_equal(ids[rowidx], s["rows"]):
            raise ValueError("sequence row id missing from bounded row table")
        unique.append(rowidx.reshape(-1))
        raw.append({"index": s["index"], "rowidx": rowidx, "hidden": s["hidden"]})
    unique_rows = np.unique(np.concatenate(unique))
    pos = np.searchsorted(unique_rows, np.concatenate(unique))
    if not np.array_equal(unique_rows[pos], np.concatenate(unique)):
        raise AssertionError("unique row mapping failed")
    offset = 0
    for item in raw:
        n = item["rowidx"].size
        item["localidx"] = pos[offset:offset + n].reshape(item["rowidx"].shape)
        offset += n
    return unique_rows, raw


def load_denoiser_npz(path) -> RowDenoiser:
    z = np.load(path)
    model = RowDenoiser().float()
    sd = {k.replace("__", "."): torch.from_numpy(z[k].astype(np.float32)) for k in z.files}
    model.load_state_dict(sd)
    return model.eval()


def train_functional_denoiser(base_dec: np.ndarray, rows: dict, seqs: list[dict], weights: dict, exact_cache: dict, epochs: int = 40, init_model: RowDenoiser | None = None, lr: float = 3e-3) -> tuple[RowDenoiser, dict]:
    """Train fixed architecture on calibration sequences only with normalized exact-output error."""
    torch.manual_seed(20261211)
    torch.set_num_threads(8)
    unique_rows, items = calibration_sequence_data(rows, seqs)
    heads = torch.from_numpy(rows["heads"][unique_rows].astype(np.int64))
    qrows = torch.from_numpy(base_dec[unique_rows].astype(np.float32))
    prep = []
    for item in items:
        prep.append({
            "localidx": torch.from_numpy(item["localidx"].astype(np.int64)),
            "hidden": torch.from_numpy(item["hidden"].astype(np.float32)),
            "target": exact_cache[item["index"]]["out"].detach().float(),
        })
    model = RowDenoiser().float() if init_model is None else init_model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    t0 = time.perf_counter()
    final_loss = None
    for ep in range(epochs):
        order = torch.randperm(len(prep))
        for oi in order:
            item = prep[int(oi)]
            dec = model(qrows, heads)
            emb = dec[item["localidx"]].reshape(len(item["localidx"]), -1)
            q = decomposed_ple_forward(emb, item["hidden"], weights)
            target = item["target"]
            num = ((q["out"] - target) ** 2).sum(dim=1)
            den = (target * target).sum(dim=1).clamp_min(1e-12)
            loss = (num / den).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            final_loss = float(loss.detach())
    return model.eval(), {
        "epochs": epochs,
        "updates": epochs * len(prep),
        "train_wall_time_s": time.perf_counter() - t0,
        "final_calibration_normalized_output_mse": final_loss,
        "train_unique_rows": int(len(unique_rows)),
        "train_sequences": len(prep),
        "objective": "mean per-position squared relative exact PLE output error on calibration sequences only",
    }


def main() -> None:
    rows, seqs, weights, _grams = load_all()
    _centers, lut = load_hyb_lut()
    exact_cache = exact_forward_cache(seqs, weights)
    payload0 = convert_bf16_cp_payload_to_log8(np.load(OUT / "cp1p0_bf16_payload.npy"), 1.0)
    qvals = payload0[:, -1].astype(np.int64)
    # Reuse the frozen calibration-only scale centers; no validation information enters here.
    scale_indices = np.load(OUT / "cp1p0_s3_scale_indices.npz")
    centers = scale_indices["centers_u8"].astype(np.uint8)
    if centers.size != 8:
        raise ValueError("cp1p0_s3_scale_indices.npz must contain exactly 8 uint8 centers")
    indices = np.argmin(np.abs(qvals[:, None] - centers.astype(np.int64)[None, :]), axis=1)
    payload = payload0.copy()
    payload[:, -1] = centers[indices]
    base_dec = decode_cp_rows_native(payload, lut, 1.0, "log8", ROOT)

    variants = []
    torch.set_grad_enabled(True)
    zero_model, zero_info = train_functional_denoiser(base_dec, rows, seqs, weights, exact_cache)
    init_path = OUT / "cp1p0_s3_coordinate_mlp_denoiser_weights.npz"
    if not init_path.exists():
        init_path = OUT / "cp1p0_s3_mlp_denoiser_weights.npz"
    init = load_denoiser_npz(init_path)
    warm_model, warm_info = train_functional_denoiser(base_dec, rows, seqs, weights, exact_cache, init_model=init, lr=1e-3)
    torch.set_grad_enabled(False)
    variants.append(("cp1p0_s3_functional_mlp_denoiser", zero_model, zero_info, OUT / "cp1p0_s3_functional_mlp_denoiser_weights.npz"))
    variants.append(("cp1p0_s3_coordinate_warm_functional_mlp_denoiser", warm_model, warm_info, OUT / "cp1p0_s3_coordinate_warm_functional_mlp_denoiser_weights.npz"))

    records = []
    for name, model, train_info, export_path in variants:
        dec = apply_denoiser(model, base_dec, rows["heads"].astype(np.int64))
        export_model_npz(model, export_path)
        raw = b"".join(v.detach().cpu().numpy().astype("<f4").tobytes() for v in model.state_dict().values())
        fm = evaluate_functional(dec, rows, seqs, weights, exact_cache)
        hm = row_holdout_metrics(rows["values"], dec, rows)
        rec = {
            "candidate": name,
            "base": "frozen CP1 code + calibration-only integer scale centers [29,32,33,34,35,36,39,44]",
            **train_info,
            **hm,
            **fm,
            "state_dict_concat_sha256_diagnostic": hashlib.sha256(raw).hexdigest(),
            "evidence": "MEASURED bounded exact-operator validation after calibration-only functional training; validation/test not used in training; downstream KLD/PPL NOT_MEASURED",
        }
        records.append(rec)
        print(json.dumps({"event": "functional_decoder_variant", "candidate": name, "out": fm["validation_output_mean"], "unseen": fm["validation_majority_unseen_output_mean"], "row": hm["row_rel_l2_mean"], "train_s": train_info["train_wall_time_s"]}, sort_keys=True))
    # The production compact denoiser path is the coordinate-warm functional
    # variant. Preserve the coordinate-only initialization as a small ablation
    # artifact before replacing it; release byte accounting includes only one
    # decoder, never both.
    prod = OUT / "cp1p0_s3_mlp_denoiser_weights.npz"
    coord = OUT / "cp1p0_s3_coordinate_mlp_denoiser_weights.npz"

    def npz_state_hash(path) -> str:
        z = np.load(path)
        return hashlib.sha256(b"".join(z[k].astype("<f4").tobytes() for k in z.files)).hexdigest()

    scale_audit = json.loads((OUT / "SCALE3_ADAPTATION_AUDIT.json").read_text())
    coordinate_state_hash = scale_audit["state_dict_concat_sha256_diagnostic"]
    if npz_state_hash(prod) == coordinate_state_hash:
        # First transition from the coordinate-only stage: preserve its exact input.
        shutil.copyfile(prod, coord)
    elif not coord.exists() or npz_state_hash(coord) != coordinate_state_hash:
        raise RuntimeError("coordinate-only backup is missing/stale; rerun scale3_adaptation.py before functional_decoder_screen.py")
    shutil.copyfile(OUT / "cp1p0_s3_coordinate_warm_functional_mlp_denoiser_weights.npz", prod)

    write_csv(OUT / "FUNCTIONAL_DECODER_SCREEN.csv", records)
    json_dump(OUT / "FUNCTIONAL_DECODER_AUDIT.json", {"variants": records})
    print(json.dumps({"event": "functional_decoder_screen_complete", "variants": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
