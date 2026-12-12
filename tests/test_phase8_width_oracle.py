from __future__ import annotations

import sys
from pathlib import Path

import csv

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))

from run_phase8_width_oracle import TOKENWISE_FIELDS, document_splits, int4_width_bytes, output_spectrum_and_basis, projection_errors  # noqa: E402


def test_int4_width_accounting_matches_user_references():
    assert int4_width_bytes(112) == 353152
    assert int4_width_bytes(128) == 402432
    assert int4_width_bytes(112) * 40 * 256 == 3616276480
    assert int4_width_bytes(128) * 40 * 256 == 4120903680


def test_implicit_output_spectrum_matches_direct_svd():
    rng = np.random.default_rng(11)
    h = torch.tensor(rng.normal(size=(37, 24)), dtype=torch.float32)
    down = rng.normal(size=(19, 24)).astype(np.float32)
    eigvals, basis, _gram, _jitter = output_spectrum_and_basis(h, down, 12)
    y = h.numpy().astype(np.float64) @ down.astype(np.float64).T
    direct = np.linalg.svd(y, compute_uv=False)
    nonzero = eigvals[: min(19, 37)]
    np.testing.assert_allclose(np.sqrt(nonzero), direct[: len(nonzero)], rtol=2e-8, atol=2e-8)
    assert eigvals[min(19, 37) :].sum() / eigvals.sum() < 1e-12
    assert basis.shape == (19, 12)


def test_projection_error_matches_eckart_young_tail_on_training_data():
    rng = np.random.default_rng(12)
    h = torch.tensor(rng.normal(size=(41, 20)), dtype=torch.float32)
    down = rng.normal(size=(17, 20)).astype(np.float32)
    eigvals, basis, _gram, _jitter = output_spectrum_and_basis(h, down, 12)
    errors = projection_errors(h, down, basis, [5, 12])
    total = eigvals.sum()
    for r in [5, 12]:
        expected = float(np.sqrt(eigvals[r:].sum() / total))
        assert abs(errors[r][0] - expected) < 1e-8


def test_document_splits_keep_whole_documents_disjoint():
    doc_ids = [0] * 10 + [1] * 10 + [2] * 10
    domains = ["english"] * 30
    assignment, rows_by_split, _details, excluded, metadata = document_splits(doc_ids, domains, len(doc_ids), chunk_size=10)
    split_by_doc = {d: assignment[d] for d in set(doc_ids)}
    seen = set()
    for rows in rows_by_split.values():
        as_set = set(rows)
        assert not (seen & as_set)
        seen |= as_set
    assert len({split_by_doc[d] for d in split_by_doc}) == 3
    assert excluded == [0, 10, 20]
    assert metadata["method"] == "contamination_safe_whole_chunks"
    assert np.isfinite(metadata["split_search_cost"])


def test_document_splits_exclude_documents_crossing_chunks():
    doc_ids = [0] * 9 + [1] * 2 + [1] * 9 + [2] * 10 + [3] * 10
    domains = ["english"] * len(doc_ids)
    assignment, rows_by_split, _details, _excluded, metadata = document_splits(doc_ids, domains, len(doc_ids), chunk_size=10)
    assert assignment[1] == "excluded_cross_chunk_document"
    assert all(doc_ids[row] != 1 for rows in rows_by_split.values() for row in rows)
    assert metadata["cross_chunk_documents_excluded"] == 1


def test_projection_with_empty_basis_is_nan_not_zero_error():
    h = torch.ones((2, 4), dtype=torch.float32)
    down = np.ones((3, 4), dtype=np.float32)
    basis = np.zeros((3, 0), dtype=np.float64)
    errors = projection_errors(h, down, basis, [1])
    assert np.isnan(errors[1][0])


def test_document_splits_fail_closed_for_single_chunk_captures():
    doc_ids = [0] * 10
    domains = ["english"] * 10
    try:
        document_splits(doc_ids, domains, len(doc_ids), chunk_size=10)
    except RuntimeError as e:
        assert "at least three retained chunks" in str(e)
    else:
        raise AssertionError("single-chunk capture must fail closed")


def test_tokenwise_writer_can_emit_header_for_empty_exports(tmp_path):
    path = tmp_path / "TOKENWISE_ERRORS.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TOKENWISE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows([])
    assert path.read_text().splitlines()[0].startswith("sequence_id,position,token_row")
