#!/usr/bin/env python3
"""Phase 8 width-adaptive MoE functional rank oracle.

The oracle is a necessary lower-bound diagnostic only.  It is not a deployable
model and does not use validation/test data for selection or fitting.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))

from phase6_core import load_layer_activation, routing_probs  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32  # noqa: E402

REPO_ID = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
RANKS = [64, 96, 112, 128, 144, 192, 256, 384]
LAYERS = [0, 10, 20, 39]
TOKENWISE_FIELDS = [
    "sequence_id", "position", "token_row", "document_id", "domain", "split",
    "layer", "expert", "frequency_class", "method", "reference_norm",
    "residual_norm", "routing_weight", "error",
]
EVIDENCE_ORACLE = "ANALYTICAL_ORACLE_LOWER_BOUND_NOT_DEPLOYABLE"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def exact_document_map(rows: int, corpus_path: Path, tokenizer_path: Path, labels_path: Path):
    """Map token-row indices to source lines using tokenizer byte offsets."""
    text = corpus_path.read_text(errors="ignore")
    labels = labels_path.read_text().splitlines()
    lines = text.splitlines(keepends=True)
    if len(labels) != len(lines):
        raise RuntimeError(f"domain label count {len(labels)} does not match corpus line count {len(lines)}")
    tok = Tokenizer.from_file(str(tokenizer_path))
    enc = tok.encode(text, add_special_tokens=False)
    offsets = enc.offsets
    if len(offsets) < rows:
        raise RuntimeError(f"tokenizer produced {len(offsets)} tokens, less than activation rows {rows}")
    starts = []
    docs = []
    pos = 0
    for i, (line, domain) in enumerate(zip(lines, labels)):
        starts.append(pos)
        docs.append({"document_id": i, "start": pos, "end": pos + len(line), "domain": domain})
        pos += len(line)
    doc_ids = []
    for start, _end in offsets[:rows]:
        di = bisect.bisect_right(starts, start) - 1
        if di < 0:
            di = 0
        doc_ids.append(di)
    return doc_ids, [docs[d]["domain"] for d in doc_ids], docs, len(offsets), sha(text.encode()), sha(labels_path.read_bytes())


def document_splits(doc_ids: list[int], domains: list[str], rows: int, chunk_size: int = 512):
    """Build contamination-conservative splits from independently reset chunks.

    Rows from documents crossing a chunk boundary are excluded, because assigning
    chunks as indivisible units would otherwise split one source document.  Whole
    chunks are then assigned to splits, so a calibration activation in a chunk
    cannot attend to validation/test text from an earlier document in that chunk.
    """
    split_names = ["calibration", "validation", "test"]
    counts = Counter(doc_ids)
    doc_domain = {}
    for d in counts:
        doc_domain[d] = domains[doc_ids.index(d)]
    doc_chunks: dict[int, set[int]] = defaultdict(set)
    for row, doc in enumerate(doc_ids):
        doc_chunks[doc].add(row // chunk_size)
    cross_chunk_docs = {d for d, chunks in doc_chunks.items() if len(chunks) > 1}

    candidate_rows = []
    excluded_chunk_starts = []
    excluded_cross_rows = 0
    for row, doc in enumerate(doc_ids):
        if doc in cross_chunk_docs:
            excluded_cross_rows += 1
        if row % chunk_size == 0:
            excluded_chunk_starts.append(row)
        elif doc not in cross_chunk_docs:
            candidate_rows.append((row, doc, row // chunk_size, doc_domain[doc]))
    if not candidate_rows:
        raise RuntimeError("no rows remain after contamination-safe document filtering")

    chunks = sorted({c for _r, _d, c, _dom in candidate_rows})
    doms = sorted(set(doc_domain.values()))
    ci = {c: i for i, c in enumerate(chunks)}
    di = {d: i for i, d in enumerate(doms)}
    row_counts = np.zeros((len(chunks), len(doms)), dtype=np.float64)
    doc_counts = np.zeros_like(row_counts)
    seen_doc_chunk = set()
    for _row, doc, chunk, dom in candidate_rows:
        row_counts[ci[chunk], di[dom]] += 1
        if (chunk, doc) not in seen_doc_chunk:
            doc_counts[ci[chunk], di[dom]] += 1
            seen_doc_chunk.add((chunk, doc))

    target = np.array([0.6, 0.2, 0.2], dtype=np.float64)
    row_total = max(float(row_counts.sum()), 1.0)
    domain_row_totals = row_counts.sum(axis=0)

    def assignment_cost(assign: np.ndarray) -> float:
        cost = 0.0
        global_rows = np.zeros(3)
        for c in range(len(chunks)):
            global_rows[int(assign[c])] += row_counts[c].sum()
        cost += 10.0 * float(np.sum(((global_rows / row_total) - target) ** 2 / target))
        for dm in range(len(doms)):
            if domain_row_totals[dm] <= 0:
                continue
            split_rows = np.zeros(3)
            split_docs = np.zeros(3)
            for c in range(len(chunks)):
                split_rows[int(assign[c])] += row_counts[c, dm]
                split_docs[int(assign[c])] += doc_counts[c, dm]
            cost += float(np.sum(((split_rows / domain_row_totals[dm]) - target) ** 2 / target))
            cost += 1000.0 * float(split_docs[1] == 0)
            cost += 1000.0 * float(split_docs[2] == 0)
        return float(cost)

    if len(chunks) <= 3:
        best_assign = np.arange(len(chunks)) % 3
    else:
        rng = np.random.default_rng(20261209)
        best_assign = None
        best_cost = float("inf")
        for _trial in range(30000):
            assign = rng.choice(3, size=len(chunks), p=target)
            if len(set(int(x) for x in assign)) < 3:
                continue
            cost = assignment_cost(assign)
            if cost < best_cost:
                best_cost = float(cost)
                best_assign = assign.copy()
    best_cost = assignment_cost(best_assign)
    chunk_split = {chunk: split_names[int(best_assign[ci[chunk]])] for chunk in chunks}

    assignment: dict[int, str] = {}
    for doc in counts:
        if doc in cross_chunk_docs:
            assignment[doc] = "excluded_cross_chunk_document"
        else:
            chunk = next(iter(doc_chunks[doc]))
            assignment[doc] = chunk_split.get(chunk, "excluded_no_retained_rows")

    rows_by_split = {k: [] for k in split_names}
    for row, doc, chunk, _dom in candidate_rows:
        rows_by_split[chunk_split[chunk]].append(row)
    empty_splits = [k for k, rows_for_split in rows_by_split.items() if not rows_for_split]
    if empty_splits:
        raise RuntimeError(
            "contamination-safe split requires at least three retained chunks with rows; "
            f"empty splits: {empty_splits}. Capture more independent chunks instead of reusing a short capture."
        )

    domain_details = {}
    for dom in sorted(set(doc_domain.values())):
        docs_for_domain = sorted((d, counts[d]) for d in counts if doc_domain[d] == dom)
        domain_details[dom] = {
            "document_count": len(docs_for_domain),
            "token_counts_by_split": {
                sp: sum(n for d, n in docs_for_domain if assignment[d] == sp)
                for sp in split_names
            },
            "documents": [{"document_id": d, "tokens": n, "split": assignment[d]} for d, n in docs_for_domain],
        }
    metadata = {
        "method": "contamination_safe_whole_chunks",
        "split_search_seed": 20261209,
        "split_search_cost": best_cost,
        "chunk_assignments": {str(k): v for k, v in sorted(chunk_split.items())},
        "cross_chunk_documents_excluded": len(cross_chunk_docs),
        "cross_chunk_rows_excluded": excluded_cross_rows,
        "retained_rows_after_exclusions": len(candidate_rows),
        "retained_documents": len({d for _r, d, _c, _dom in candidate_rows}),
    }
    return assignment, rows_by_split, domain_details, excluded_chunk_starts, metadata


def choose_experts(ids: torch.Tensor, cal_rows: list[int], row_domain: list[str]) -> tuple[list[int], dict[int, str], dict]:
    cal_index = torch.tensor(cal_rows, dtype=torch.long)
    flat = ids[cal_index].reshape(-1).tolist()
    counts = Counter(int(e) for e in flat)
    ranked = sorted(counts.items(), key=lambda z: (-z[1], z[0]))
    if len(ranked) < 4:
        raise RuntimeError("too few nonzero experts for high/medium/low screen")
    high = ranked[0][0]
    medium = ranked[len(ranked) // 2][0]
    low = ranked[min(len(ranked) - 1, int(len(ranked) * 0.9))][0]

    # Multilingual/math coverage diagnostic: most frequent calibration expert outside English/code/tool-only rows.
    coverage_domains = {"russian", "polish", "math"}
    cov_counts = Counter()
    for r in cal_rows:
        if row_domain[r] in coverage_domains:
            cov_counts.update(int(e) for e in ids[r].tolist())
    coverage = None
    for e, _n in sorted(cov_counts.items(), key=lambda z: (-z[1], z[0])):
        if e not in {high, medium, low}:
            coverage = e
            break
    if coverage is None:
        coverage = ranked[1][0] if ranked[1][0] not in {high, medium, low} else ranked[2][0]

    selected = []
    classes = {}
    for cls, e in [("high", high), ("medium", medium), ("low", low), ("multilingual_math", coverage)]:
        if e not in selected:
            selected.append(e)
            classes[e] = cls
    details = {
        "ranked_nonzero_experts": len(ranked),
        "counts": {str(e): counts[e] for e in selected},
        "frequency_rank": {str(e): [x[0] for x in ranked].index(e) for e in selected},
        "selection_note": "high=rank0, medium=median nonzero frequency rank, low=90% nonzero frequency rank, multilingual_math=highest calibration count on russian/polish/math rows not already selected",
    }
    return selected, classes, details


def load_bf16_expert(ck: HfStreamingCheckpoint, layer: int, expert: int):
    gu_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj", expert, 1, namespace=f"phase8_l{layer}_gu")
    dn_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.experts.down_proj", expert, 1, namespace=f"phase8_l{layer}_down")
    gu = tensor_bytes_to_float32(gu_bytes, "BF16").reshape(1024, 2048)
    dn = tensor_bytes_to_float32(dn_bytes, "BF16").reshape(2048, 512)
    return gu[:512].astype(np.float32), gu[512:].astype(np.float32), dn.astype(np.float32), sha(gu_bytes), sha(dn_bytes)


def slots_for_expert(ids: torch.Tensor, rows: list[int], expert: int) -> tuple[np.ndarray, np.ndarray]:
    out_rows = []
    slots = []
    eset = int(expert)
    for r in rows:
        hits = (ids[r] == eset).nonzero().reshape(-1).tolist()
        for c in hits:
            out_rows.append(r)
            slots.append(int(c))
    return np.asarray(out_rows, dtype=np.int64), np.asarray(slots, dtype=np.int64)


def expert_hidden(x: torch.Tensor, rows: np.ndarray, gate: np.ndarray, up: np.ndarray) -> torch.Tensor:
    if len(rows) == 0:
        return torch.empty(0, 512, dtype=torch.float32)
    xe = x[torch.tensor(rows, dtype=torch.long)]
    gt = torch.tensor(gate, dtype=torch.float32)
    ut = torch.tensor(up, dtype=torch.float32)
    return torch.nn.functional.silu(xe @ gt.T) * (xe @ ut.T)


def output_spectrum_and_basis(hcal: torch.Tensor, down: np.ndarray, max_rank: int):
    H = hcal.numpy().astype(np.float64)
    D = down.astype(np.float64)
    A = H.T @ H
    B = D.T @ D
    jitter = 0.0
    for trial in [0.0, 1e-10, 1e-8, 1e-6]:
        try:
            Bj = B + trial * np.eye(B.shape[0])
            L = np.linalg.cholesky(Bj)
            jitter = trial
            break
        except np.linalg.LinAlgError:
            continue
    else:
        raise np.linalg.LinAlgError("down Gram Cholesky failed")
    M = L.T @ A @ L
    M = (M + M.T) * 0.5
    eigvals, Z = np.linalg.eigh(M)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    Z = Z[:, order]
    k = min(max_rank, Z.shape[1])
    V = np.linalg.solve(L.T, Z[:, :k])
    U = D @ V
    # Numerical orthonormalization of output directions; keeps projection energy well-defined.
    q, _ = np.linalg.qr(U, mode="reduced")
    return eigvals, q[:, :k], A.astype(np.float32), jitter


def projection_errors(h: torch.Tensor, down: np.ndarray, basis: np.ndarray, ranks: list[int]):
    if len(h) == 0:
        return {r: (float("nan"), np.array([], dtype=np.float64), np.array([], dtype=np.float64)) for r in ranks}
    if basis.shape[1] == 0:
        empty = np.full(len(h), np.nan, dtype=np.float64)
        return {r: (float("nan"), empty.copy(), empty.copy()) for r in ranks}
    Y = (h @ torch.tensor(down, dtype=torch.float32).T).numpy().astype(np.float64)
    total_row = np.sum(Y * Y, axis=1)
    total = float(total_row.sum())
    scores = Y @ basis
    sq = scores * scores
    cum = np.cumsum(sq, axis=1)
    out = {}
    for r in ranks:
        k = min(r, basis.shape[1])
        captured_row = cum[:, k - 1] if k else np.zeros(len(Y))
        resid_row = np.maximum(total_row - captured_row, 0.0)
        rel = float(np.sqrt(max(total - float(captured_row.sum() if k else 0.0), 0.0) / max(total, 1e-300)))
        out[r] = (rel, np.sqrt(resid_row), np.sqrt(total_row))
    return out


def int4_width_bytes(width: int) -> int:
    packed = (3 * 2048 * width + 1) // 2
    scales = 4 * (2 * width + 2048)
    return packed + scales


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation-dump", default=str(ROOT / "data/phase8_activation_dump_full"))
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--domain-labels", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--hf-cache", default=str(ROOT / "data/phase5_hf_cache"))
    ap.add_argument("--output", default=str(ROOT / "results/phase8/width_adaptive"))
    args = ap.parse_args()

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    start = time.time()
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    dump = Path(args.activation_dump).expanduser()
    ck = HfStreamingCheckpoint(REPO_ID, REVISION, args.hf_cache)
    manifest = {}
    manifest_path = dump / "capture_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    if args.corpus is not None:
        corpus_path = Path(args.corpus).expanduser()
    elif (dump / "capture_corpus.txt").exists():
        corpus_path = dump / "capture_corpus.txt"
    elif manifest.get("corpus_path") and Path(manifest["corpus_path"]).expanduser().exists():
        corpus_path = Path(manifest["corpus_path"]).expanduser()
    else:
        corpus_path = ROOT / "experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt"

    if args.domain_labels is not None:
        labels_path = Path(args.domain_labels).expanduser()
    elif (dump / "capture_corpus.txt.domains").exists():
        labels_path = dump / "capture_corpus.txt.domains"
    elif manifest.get("domain_labels_path") and Path(manifest["domain_labels_path"]).expanduser().exists():
        labels_path = Path(manifest["domain_labels_path"]).expanduser()
    else:
        labels_path = ROOT / "experiments/phase6/entropy_expert_coding/mixed_activation_corpus.txt.domains"

    if args.tokenizer is not None:
        tokenizer_path = Path(args.tokenizer).expanduser()
    elif (dump / "capture_tokenizer.json").exists():
        tokenizer_path = dump / "capture_tokenizer.json"
    else:
        ck.fetch_small_file("tokenizer-compat/tokenizer.json")
        tokenizer_path = ck.cache_dir / "small/tokenizer-compat/tokenizer.json"

    corpus_sha256 = sha(corpus_path.read_bytes())
    labels_sha256 = sha(labels_path.read_bytes())
    if manifest.get("corpus_sha256") and manifest["corpus_sha256"] != corpus_sha256:
        raise RuntimeError(f"corpus hash mismatch for {dump}: capture used {manifest['corpus_sha256']}, selected {corpus_sha256}")
    if manifest.get("domain_labels_sha256") and manifest["domain_labels_sha256"] != labels_sha256:
        raise RuntimeError(f"domain label hash mismatch for {dump}: capture used {manifest['domain_labels_sha256']}, selected {labels_sha256}")

    rank_rows = []
    expert_summary_rows = []
    token_rows = []
    gram_blocks = []
    spectra_blocks = []
    meta_layers = []
    meta_experts = []
    meta_classes = []
    selection_details = {}
    weight_hashes = {}
    split_counts = {}
    domain_details_global = None
    split_metadata_global = None
    document_hash = None
    labels_hash = None
    hf_token_count = None
    excluded_chunk_starts = []

    for layer in LAYERS:
        print(f"layer {layer}: loading activations", flush=True)
        x, ids = load_layer_activation(dump, layer)
        rows_total = len(x)
        doc_ids, row_domain, docs, hf_token_count, document_hash, labels_hash = exact_document_map(rows_total, corpus_path, tokenizer_path, labels_path)
        assignment, split_rows, domain_details, excluded_chunk_starts, split_metadata = document_splits(doc_ids, row_domain, rows_total)
        domain_details_global = domain_details
        split_metadata_global = split_metadata
        selected, classes, sel_detail = choose_experts(ids, split_rows["calibration"], row_domain)
        selection_details[str(layer)] = sel_detail
        print(f"layer {layer}: selected {selected} classes {classes}", flush=True)

        router_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{layer}")
        router = torch.tensor(tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, 2048), dtype=torch.float32)
        probs = routing_probs(x, ids, router)
        router_sha = sha(router_bytes)
        x_hash = sha(x.numpy().astype(np.float32).tobytes())
        ids_hash = sha(ids.numpy().astype(np.int32).tobytes())

        split_counts[str(layer)] = {
            "rows_total": rows_total,
            "rows_by_split": {k: len(v) for k, v in split_rows.items()},
            "selected_experts": selected,
            "frequency_classes": {str(k): v for k, v in classes.items()},
            "router_sha256": router_sha,
            "x_sha256": x_hash,
            "ids_sha256": ids_hash,
        }

        for expert in selected:
            print(f"layer {layer} expert {expert}: covariance", flush=True)
            gate, up, down, gu_sha, dn_sha = load_bf16_expert(ck, layer, expert)
            weight_hashes[f"{layer}/{expert}"] = {"gate_up_sha256": gu_sha, "down_sha256": dn_sha}
            slots = {}
            hs = {}
            for sp in ["calibration", "validation", "test"]:
                rr, ss = slots_for_expert(ids, split_rows[sp], expert)
                slots[sp] = (rr, ss)
                hs[sp] = expert_hidden(x, rr, gate, up)
            ncal = len(slots["calibration"][0])
            if ncal < 8:
                eigvals = np.zeros(512, dtype=np.float64)
                basis = np.zeros((2048, 0), dtype=np.float64)
                gram = np.zeros((512, 512), dtype=np.float32)
                jitter = float("nan")
                proj = {sp: {r: (float("nan"), np.array([]), np.array([])) for r in RANKS} for sp in slots}
            else:
                eigvals, basis, gram, jitter = output_spectrum_and_basis(hs["calibration"], down, max(RANKS))
                proj = {sp: projection_errors(hs[sp], down, basis, RANKS) for sp in slots}

            gram_blocks.append(gram)
            spectra_blocks.append(eigvals.astype(np.float64))
            meta_layers.append(layer)
            meta_experts.append(expert)
            meta_classes.append(classes[expert])

            total_eig = float(eigvals.sum())
            nonzero = eigvals[eigvals > 0]
            stable_rank = float(total_eig / max(float(nonzero[0]) if len(nonzero) else 1.0, 1e-300))
            participation = float(total_eig * total_eig / max(float((eigvals * eigvals).sum()), 1e-300))
            hnp = hs["calibration"].numpy().astype(np.float64) if ncal else np.zeros((0, 512))
            act_rms = np.sqrt(np.mean(hnp * hnp, axis=0)) if ncal else np.zeros(512)
            contrib = (np.mean(hnp * hnp, axis=0) * np.sum(down.astype(np.float64) ** 2, axis=0)) if ncal else np.zeros(512)
            gg = gram.astype(np.float64)
            diag = np.maximum(np.diag(gg), 1e-300)
            if ncal:
                denom = np.sqrt(np.maximum(diag[:, None] * diag[None, :], 1e-240))
                corr = np.divide(gg, denom, out=np.zeros_like(gg), where=denom > 0)
                off = corr[np.triu_indices(512, 1)]
            else:
                off = np.array([0.0])
            expert_summary_rows.append({
                "layer": layer,
                "expert": expert,
                "frequency_class": classes[expert],
                "calibration_slots": ncal,
                "validation_slots": len(slots["validation"][0]),
                "test_slots": len(slots["test"][0]),
                "stable_rank": stable_rank,
                "participation_rank": participation,
                "mean_abs_offdiag_activation_corr": float(np.mean(np.abs(off))),
                "p90_abs_offdiag_activation_corr": float(np.quantile(np.abs(off), 0.9)),
                "max_abs_offdiag_activation_corr": float(np.max(np.abs(off))),
                "channel_contribution_cv": float(np.std(contrib) / max(np.mean(contrib), 1e-300)),
                "activation_rms_cv": float(np.std(act_rms) / max(np.mean(act_rms), 1e-300)),
                "cholesky_jitter": jitter,
                "gate_up_sha256": gu_sha,
                "down_sha256": dn_sha,
            })

            for r in RANKS:
                tail = float(np.sqrt(max(float(eigvals[r:].sum()), 0.0) / max(total_eig, 1e-300))) if ncal else float("nan")
                cal_proj, _, _ = proj["calibration"][r]
                val_proj, val_resid, val_ref = proj["validation"][r]
                test_proj, test_resid, test_ref = proj["test"][r]
                sufficient = bool(ncal > r and len(slots["validation"][0]) > r and len(slots["test"][0]) > r)
                doc_counts = {
                    sp: len({doc_ids[int(row)] for row in slots[sp][0]}) if len(slots[sp][0]) else 0
                    for sp in slots
                }
                doc_sufficient = bool(doc_counts["calibration"] > r and doc_counts["validation"] > r and doc_counts["test"] > r)
                rank_rows.append({
                    "layer": layer,
                    "expert": expert,
                    "frequency_class": classes[expert],
                    "rank": r,
                    "calibration_slots": ncal,
                    "validation_slots": len(slots["validation"][0]),
                    "test_slots": len(slots["test"][0]),
                    "calibration_documents": doc_counts["calibration"],
                    "validation_documents": doc_counts["validation"],
                    "test_documents": doc_counts["test"],
                    "document_count_exceeds_rank_all_splits": doc_sufficient,
                    "oracle_calibration_tail_error": tail,
                    "calibration_projection_error": cal_proj,
                    "validation_projection_error": val_proj,
                    "test_projection_error": test_proj,
                    "sample_count_exceeds_rank_all_splits": sufficient,
                    "sample_count_warning": "INSUFFICIENT_SAMPLE_COUNT_ARTIFACT_RISK" if not sufficient else ("INSUFFICIENT_DOCUMENT_COUNT_ARTIFACT_RISK" if not doc_sufficient else "OK"),
                    "evidence_type": EVIDENCE_ORACLE,
                    "hypothetical_int4_bytes_per_expert": int4_width_bytes(r),
                    "hypothetical_int4_projected_experts_bytes": int4_width_bytes(r) * 40 * 256,
                })

            # Keep position-aligned validation/test token errors for the deployment-relevant widths.
            # Experts without a fitted calibration basis have no meaningful projection residual.
            if ncal < 8:
                continue
            for r in [112, 128, 144]:
                for sp in ["validation", "test"]:
                    rr, ss = slots[sp]
                    rel, resid, ref = proj[sp][r]
                    if not len(rr):
                        continue
                    basis_cap = basis[:, : min(r, basis.shape[1])]
                    Y = (hs[sp] @ torch.tensor(down, dtype=torch.float32).T).numpy().astype(np.float64)
                    captured = (Y @ basis_cap)
                    resid_vectors = Y - captured @ basis_cap.T
                    for j, row in enumerate(rr):
                        token_rows.append({
                            "sequence_id": int(row // 512),
                            "position": int(row % 512),
                            "token_row": int(row),
                            "document_id": int(doc_ids[row]),
                            "domain": row_domain[row],
                            "split": sp,
                            "layer": layer,
                            "expert": expert,
                            "frequency_class": classes[expert],
                            "method": f"oracle_calibration_projection_r{r}",
                            "reference_norm": float(np.linalg.norm(Y[j])),
                            "residual_norm": float(np.linalg.norm(resid_vectors[j])),
                            "routing_weight": float(probs[row, ss[j]]),
                            "error": float(np.linalg.norm(resid_vectors[j]) / max(np.linalg.norm(Y[j]), 1e-300)),
                        })

    print("writing artifacts", flush=True)
    with (outdir / "RANK_ORACLE.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rank_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rank_rows)

    width_rows = []
    for row in rank_rows:
        width_rows.append({
            "layer": row["layer"],
            "expert": row["expert"],
            "frequency_class": row["frequency_class"],
            "width": row["rank"],
            "method": "functional_rank_oracle_lower_bound",
            "bytes_per_expert": row["hypothetical_int4_bytes_per_expert"],
            "projected_expert_bytes_40x256": row["hypothetical_int4_projected_experts_bytes"],
            "bpw_effective_if_int4": row["hypothetical_int4_bytes_per_expert"] * 8 / (3 * 2048 * 512),
            "validation_error": row["validation_projection_error"],
            "test_error": row["test_projection_error"],
            "p90": "",
            "sample_count": row["validation_slots"],
            "evidence_type": EVIDENCE_ORACLE,
            "deployable": "false",
        })
    with (outdir / "WIDTH_RATE_DISTORTION.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(width_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(width_rows)

    with (outdir / "TOKENWISE_ERRORS.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TOKENWISE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(token_rows)

    np.savez_compressed(
        outdir / "CHANNEL_GRAM.npz",
        grams=np.stack(gram_blocks).astype(np.float32),
        layer_ids=np.asarray(meta_layers, dtype=np.int32),
        expert_ids=np.asarray(meta_experts, dtype=np.int32),
        frequency_classes=np.asarray(meta_classes),
    )
    np.savez_compressed(
        outdir / "OUTPUT_SPECTRA.npz",
        eigenvalues=np.stack(spectra_blocks).astype(np.float64),
        singular_values=np.sqrt(np.maximum(np.stack(spectra_blocks), 0.0)).astype(np.float64),
        layer_ids=np.asarray(meta_layers, dtype=np.int32),
        expert_ids=np.asarray(meta_experts, dtype=np.int32),
        frequency_classes=np.asarray(meta_classes),
        ranks=np.asarray(RANKS, dtype=np.int32),
    )
    np.savez_compressed(
        outdir / "SELECTED_CHANNELS.npz",
        status=np.asarray(["not_run_oracle_stop"]),
        layer_ids=np.asarray(meta_layers, dtype=np.int32),
        expert_ids=np.asarray(meta_experts, dtype=np.int32),
        frequency_classes=np.asarray(meta_classes),
        channels=np.zeros((0,), dtype=np.int32),
    )

    physical = {
        "formula": "bytes_per_expert(width)=ceil_to_half_byte(3*2048*width/2)+4*(2*width+2048); packing padding included by integer half-byte rounding here only",
        "note": "These are hypothetical INT4 width references. Oracle rows are lower bounds and do not imply a deployable representation.",
        "widths": {str(r): {"bytes_per_expert": int4_width_bytes(r), "projected_expert_bytes_40x256": int4_width_bytes(r) * 40 * 256, "projected_gb_decimal": int4_width_bytes(r) * 40 * 256 / 1e9} for r in RANKS},
        "user_reference_check": {"width112_projected_gb": int4_width_bytes(112) * 40 * 256 / 1e9, "width128_projected_gb": int4_width_bytes(128) * 40 * 256 / 1e9},
        "metadata_not_included": ["container index", "expert/channel selection map if any", "alignment padding beyond packed nibble rounding", "runtime decoder tables", "non-expert model tensors"],
    }
    (outdir / "PHYSICAL_LAYOUT.json").write_text(json.dumps(physical, indent=2, sort_keys=True) + "\n")

    audit = {
        "git_head": git_head(),
        "script": str(Path(__file__).relative_to(ROOT)),
        "activation_dump": str(args.activation_dump),
        "corpus_path": str(corpus_path),
        "corpus_sha256": document_hash,
        "domain_labels_path": str(labels_path),
        "domain_labels_sha256": labels_hash,
        "tokenizer_path": str(tokenizer_path),
        "hf_token_count_full_corpus": hf_token_count,
        "document_split_method": "whole independently reset chunks assigned after excluding documents crossing chunk boundaries; token boundaries use exact tokenizer byte offsets; chunk-start rows excluded conservatively because llama.cpp may replace them with BOS",
        "excluded_chunk_start_rows": excluded_chunk_starts,
        "domain_details": domain_details_global,
        "split_metadata": split_metadata_global,
        "split_counts": split_counts,
        "selection_details": selection_details,
        "weight_hashes": weight_hashes,
        "calibration_use": "expert frequency selection, covariance/spectrum estimation, calibration projection directions",
        "validation_test_use": "evaluation only; no channel selection, no SVD direction fitting, no tuning",
        "activation_source_limitation": "routed hidden-state inputs are captured by the local llama.cpp GGUF research hook, while expert weights are pinned original BF16 HF slices; this is real routing data for the capture model but remains a surrogate for full BF16 end-to-end inference",
        "environment": {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(), "torch": torch.__version__, "numpy": np.__version__},
        "runtime_seconds": time.time() - start,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    (outdir / "DATA_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")

    with (outdir / "EXPERT_SUMMARY.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(expert_summary_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(expert_summary_rows)

    print("done", flush=True)


if __name__ == "__main__":
    main()
