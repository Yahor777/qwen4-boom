#!/usr/bin/env python3
"""Pack the selected adaptive candidate into a deterministic bounded sparse PLE-RC1 artifact."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase11_common import HEADS, OUT, P10_OUT, json_dump, load_all, savez_deterministic, sha256_file, sha256_npz_content  # noqa: E402
from ple_rc1_format import CONFIG_BY_NAME, bf16_bits, decode_row, pack_row_payload, read_sparse_container, write_sparse_container  # noqa: E402
from build_adaptive_candidates import build_assignments  # noqa: E402

SELECTED_CANDIDATE = "uniform_pvq17"


def state_payloads(rows: dict, assignments: list[str]) -> tuple[list[bytes], list[np.ndarray], list[np.ndarray]]:
    z10 = np.load(P10_OUT / "METRIC_VECTOR_CODEC_STATE.npz")
    zex = np.load(OUT / "EXTRA_PVQ_CODEC_STATE.npz")
    states = {}
    for cfg in set(assignments):
        z = zex if (OUT / "EXTRA_PVQ_CODEC_STATE.npz").exists() and f"{cfg}_assignment" in zex.files else z10
        if not (np.array_equal(z["row_id"], rows["ids"]) and np.array_equal(z["head"], rows["heads"])):
            raise ValueError(f"row ordering mismatch for {cfg}")
        states[cfg] = {
            "assignment": z[f"{cfg}_assignment"],
            "scale_index": z[f"{cfg}_scale_index"],
            "shape_codebooks": z[f"{cfg}_shape_codebooks"],
            "scale_codebooks": z[f"{cfg}_scale_codebooks"],
        }
    payloads = []
    shape_bits = []
    scale_bits = []
    for h in range(HEADS):
        cfg = assignments[h]
        cfg_id, _info = CONFIG_BY_NAME[cfg]
        z = states[cfg]
        shape_bits.append(bf16_bits(z["shape_codebooks"][h]))
        scale_bits.append(bf16_bits(z["scale_codebooks"][h]))
    for i, h in enumerate(rows["heads"].astype(int)):
        cfg = assignments[h]
        cfg_id, _info = CONFIG_BY_NAME[cfg]
        z = states[cfg]
        payloads.append(pack_row_payload(z["assignment"][i], int(z["scale_index"][i]), cfg_id))
    return payloads, shape_bits, scale_bits


def main() -> None:
    t0 = time.time()
    rows, _seqs, _w, _grams = load_all()
    import json
    summary = json.loads((OUT / "HEAD_CAUSAL_SUMMARY.json").read_text())
    assignments = build_assignments(summary["calibration_head_importance_ranking"])
    assignment = assignments[SELECTED_CANDIDATE]
    config_ids = [CONFIG_BY_NAME[c][0] for c in assignment]
    payloads, shape_bits, scale_bits = state_payloads(rows, assignment)
    source_hashes = {
        "phase10_metric_vector_codec_state": sha256_npz_content(P10_OUT / "METRIC_VECTOR_CODEC_STATE.npz"),
        "phase11_extra_pvq_codec_state": sha256_npz_content(OUT / "EXTRA_PVQ_CODEC_STATE.npz"),
        "phase11_head_causal_summary": sha256_file(OUT / "HEAD_CAUSAL_SUMMARY.json"),
    }
    out = OUT / "PLE_RC1_BOUNDED_SPARSE.bin"
    manifest = write_sparse_container(out, rows["ids"], payloads, config_ids, shape_bits, scale_bits, source_hashes)
    sha = sha256_file(out)
    json_dump(OUT / "PLE_RC1_BOUNDED_SPARSE.sha256.json", {"file": out.name, "bytes": out.stat().st_size, "sha256": sha})
    cb_arrays = {}
    for h in range(HEADS):
        cb_arrays[f"head{h}_shape_bf16_bits"] = shape_bits[h]
        cb_arrays[f"head{h}_scale_bf16_bits"] = scale_bits[h]
    savez_deterministic(OUT / "PLE_RC1_CODEBOOKS_BF16.npz", **cb_arrays)

    # Exact test vectors: first 4 calibration and first 4 validation-unseen row-head entries per head.
    container = read_sparse_container(out)
    samples = []
    for h in range(HEADS):
        hm = np.nonzero(rows["heads"] == h)[0]
        cal = hm[rows["cal_counts"][hm] > 0][:4]
        unseen = hm[(rows["val_counts"][hm] > 0) & (rows["cal_counts"][hm] == 0)][:4]
        samples.extend(cal.tolist() + unseen.tolist())
    samples = np.array(samples, dtype=np.int64)
    max_payload = max(len(p) for p in payloads)
    packed = np.zeros((len(samples), max_payload), dtype=np.uint8)
    lens = np.zeros(len(samples), dtype=np.uint8)
    decoded = np.zeros((len(samples), 128), dtype=np.uint16)
    mismatch = 0
    for j, i in enumerate(samples):
        rid = int(rows["ids"][i])
        payload = payloads[int(i)]
        packed[j, :len(payload)] = np.frombuffer(payload, dtype=np.uint8)
        lens[j] = len(payload)
        dec = decode_row(container, rid)
        decoded[j] = bf16_bits(dec)
    # Verify every bounded row against a container decode. Reference decoding recomputes
    # the same BF16 payload semantics directly from the source codec state; validate_phase11_results.py
    # additionally performs an independently implemented test-vector decode.
    from build_adaptive_candidates import decode_state_config, compose
    qcfgs = {}
    for cfg in set(assignment):
        state_path = OUT / "EXTRA_PVQ_CODEC_STATE.npz" if cfg in {"pvq_b4_k256_exact_fullgram", "pvq_b8_k16_exact_fullgram"} else P10_OUT / "METRIC_VECTOR_CODEC_STATE.npz"
        qcfgs[cfg] = decode_state_config(state_path, rows, cfg)
    qref = compose(rows, qcfgs, assignment)
    for i, rid in enumerate(rows["ids"].astype(int)):
        dec = decode_row(container, rid)
        mismatch += int(not np.array_equal(bf16_bits(dec.astype(np.float32)), bf16_bits(qref[i].astype(np.float32))))
    if mismatch:
        raise AssertionError(f"container sparse decode mismatches: {mismatch}")

    savez_deterministic(
        OUT / "PLE_RC1_TEST_VECTORS.npz",
        format_version=np.array([1], dtype=np.uint32),
        selected_candidate=np.array([SELECTED_CANDIDATE]),
        sample_position_in_unique_table=samples.astype(np.uint32),
        row_id=rows["ids"][samples].astype(np.uint32),
        head=rows["heads"][samples].astype(np.uint8),
        payload_len=lens,
        payload_bytes_padded=packed,
        decoded_bf16_bits=decoded,
        container_sha256=np.array([sha]),
    )
    json_dump(OUT / "PLE_RC1_PACK_AUDIT.json", {
        "selected_candidate": SELECTED_CANDIDATE,
        "assignment": assignment,
        "config_ids": config_ids,
        "bounded_rows": len(payloads),
        "container_bytes": out.stat().st_size,
        "container_sha256": sha,
        "container_decode_mismatches": mismatch,
        "manifest_file_size": manifest["file_size"],
        "wall_time_s": time.time() - t0,
    })
    print({"event": "phase11_pack_bounded", "rows": len(payloads), "bytes": out.stat().st_size, "sha256": sha, "mismatch": mismatch, "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
