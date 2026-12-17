#!/usr/bin/env python3
"""Small streamed-inference residency prototype.

This is not Qwen4 architecture execution and not model-quality evidence. It is a
synthetic end-to-end consumer of real packed tensor slices from the synthetic
qwen4exp GGUF plus owner's exact PLERC1 sparse format. It exercises the same hard
runtime problem: per-token random-access expert/PLE bytes enter fixed slots, are
evicted under pressure, and never require materializing the complete expert tensor
or compact PLE table in process memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from runtime.rc1.compact_codecs.ple_constants import ple_rows_for_tokens
from runtime.rc1.compact_codecs.ple_rc1_format import bf16_bits, decode_payload, head_for_row, load_head_codebooks, lookup_payload, pack_row_payload, read_sparse_container, write_sparse_container

from bounded_weight_provider import BoundedWeightProvider, BoundedIOError
from gguf_random_access import GGUFRandomAccess
from ple_lazy_index import LazyPLERC1Reader
from resident_slot_cache import PackedSlotCache

CANDIDATE_TOKENS = [1, 2, 3, 4]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def contexts_for_candidates(candidate_tokens=CANDIDATE_TOKENS):
    """All current/previous/pre-previous combinations needed by trigram PLE."""
    none = None
    for cur in candidate_tokens:
        for p1 in [none] + list(candidate_tokens):
            for p2 in [none] + list(candidate_tokens):
                if p1 is none and p2 is not none:
                    continue
                toks = []
                if p2 is not none:
                    toks.append(p2)
                if p1 is not none:
                    toks.append(p1)
                toks.append(cur)
                yield tuple(toks)


def build_context_sparse_ple(path, *, seed=1234, candidate_tokens=CANDIDATE_TOKENS):
    """Build a sparse PLERC1 artifact covering every possible restricted-vocab context."""
    rng = np.random.default_rng(seed)
    cfg_id = 1
    cfg_block = 8
    nb = 128 // cfg_block
    k = 256
    shape = []
    scale = []
    for _h in range(16):
        # Small finite BF16 values keep the synthetic numeric control inside F32 range;
        # the packed bits themselves remain exact owner-format payload inputs.
        shape.append(bf16_bits(rng.normal(0.0, 0.02, (nb, k, cfg_block)).astype(np.float32)))
        scale.append(bf16_bits(rng.uniform(0.25, 1.0, 256).astype(np.float32)))
    row_ids = []
    for toks in contexts_for_candidates(candidate_tokens):
        rows, _mixed = ple_rows_for_tokens(list(toks))
        row_ids.extend(int(x) for x in rows[-1])
    row_ids = np.array(sorted(set(row_ids)), dtype=np.uint32)
    payloads = []
    for _rid in row_ids:
        assignment = rng.integers(0, k, nb, dtype=np.uint8)
        payloads.append(pack_row_payload(assignment, int(rng.integers(0, 256)), cfg_id))
    manifest = write_sparse_container(Path(path), row_ids, payloads, [cfg_id] * 16, shape, scale, {"prototype_seed": seed})
    return manifest, row_ids


def ple_rows_for_suffix(seq):
    """Exact PLE rows for the last token, using only its causally relevant suffix."""
    suffix = list(seq[-3:])
    rows, _mixed = ple_rows_for_tokens(suffix)
    return rows[-1]


class ExpertLoader:
    def __init__(self, gguf: GGUFRandomAccess, tensor_name: str):
        self.gguf = gguf
        self.tensor_name = tensor_name
        self.info = gguf.tensor(tensor_name)

    def __call__(self, expert: int, slot: bytearray, length: int) -> None:
        if length != self.info.expert_bytes:
            raise BoundedIOError("expert slot size mismatch")
        self.gguf.read_expert_into(self.tensor_name, expert, slot)


def forward_pass(
    seq,
    *,
    gguf: GGUFRandomAccess,
    ple: LazyPLERC1Reader,
    expert_cache: PackedSlotCache,
    output_matrix: np.ndarray,
    tensor_name: str,
    expert_count: int,
) -> np.ndarray:
    """Run one deterministic synthetic hidden-state update for seq."""
    emb_info = gguf.tensor("token_embd.weight")
    hidden = np.zeros(emb_info.dims[0], dtype=np.float32)
    loader = ExpertLoader(gguf, tensor_name)
    for pos, token in enumerate(seq):
        token = int(token)
        emb = np.frombuffer(gguf.read_tensor_slice("token_embd.weight", token * emb_info.row_bytes, emb_info.row_bytes), dtype="<f4").copy()
        hidden = 0.75 * hidden + emb

        rows = ple_rows_for_suffix(seq[:pos + 1])
        ple_rows = ple.decode_rows(rows)
        ple_vec = ple_rows.astype(np.float32).mean(axis=0, dtype=np.float32)
        hidden[:ple_vec.size] += np.float32(0.01) * ple_vec

        expert = int((token + pos) % expert_count)
        key = (tensor_name, expert)
        with expert_cache.lease(key, gguf.tensor(tensor_name).expert_bytes, lambda slot, length, e=expert: loader(e, slot, length)) as lease:
            mat = np.frombuffer(lease.view, dtype="<f4").reshape(gguf.tensor(tensor_name).dims[1], gguf.tensor(tensor_name).dims[0])
            y = mat @ hidden
        hidden += np.float32(0.001) * y[:hidden.size]
    logits = output_matrix @ hidden
    return logits.astype(np.float32, copy=False)


def eager_forward_pass(seq, *, gguf: GGUFRandomAccess, ple_container: dict, output_matrix: np.ndarray, tensor_name: str, expert_count: int) -> np.ndarray:
    """Eager small-file control. It is correct only because this synthetic model is tiny."""
    emb_info = gguf.tensor("token_embd.weight")
    hidden = np.zeros(emb_info.dims[0], dtype=np.float32)
    info = gguf.tensor(tensor_name)
    expert_bytes = [gguf.read_tensor_slice(tensor_name, e * info.expert_bytes, info.expert_bytes) for e in range(expert_count)]
    for pos, token in enumerate(seq):
        token = int(token)
        emb = np.frombuffer(gguf.read_tensor_slice("token_embd.weight", token * emb_info.row_bytes, emb_info.row_bytes), dtype="<f4").copy()
        hidden = 0.75 * hidden + emb
        rows = ple_rows_for_suffix(seq[:pos + 1])
        vals = []
        for rid in rows:
            h, _local = head_for_row(int(rid))
            cfg_id = int(ple_container["manifest"]["head_config_ids"][h])
            shape, scale = load_head_codebooks(ple_container, h)
            vals.append(decode_payload(lookup_payload(ple_container, int(rid)), cfg_id, shape, scale))
        ple_vec = np.stack(vals).astype(np.float32).mean(axis=0, dtype=np.float32)
        hidden[:ple_vec.size] += np.float32(0.01) * ple_vec
        expert = int((token + pos) % expert_count)
        mat = np.frombuffer(expert_bytes[expert], dtype="<f4").reshape(info.dims[1], info.dims[0])
        y = mat @ hidden
        hidden += np.float32(0.001) * y[:hidden.size]
    logits = output_matrix @ hidden
    return logits.astype(np.float32, copy=False)


def choose_next(logits: np.ndarray) -> int:
    vals = logits[CANDIDATE_TOKENS]
    return int(CANDIDATE_TOKENS[int(np.argmax(vals))])


def stats_delta(before: dict, after: dict) -> dict:
    return {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in sorted(set(before) | set(after)) if isinstance(before.get(k, 0), int) or isinstance(after.get(k, 0), int)}


def run_pair(args) -> dict:
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    ple_path = work / "prototype-context.plerc1"
    ple_manifest, covered_rows = build_context_sparse_ple(ple_path, seed=args.seed)

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter()
    with GGUFRandomAccess(args.gguf, direct=not args.buffered, stage_bytes=args.stage_bytes) as gguf:
        tensor_name = args.expert_tensor
        info = gguf.tensor(tensor_name)
        if info.type_name != "F32":
            raise RuntimeError("prototype currently requires F32 synthetic expert bytes for exact numeric execution")
        output_info = gguf.tensor("output.weight")
        gguf_before_output_load = gguf.provider.stats_dict()
        output_matrix = np.frombuffer(gguf.read_tensor_slice("output.weight", 0, output_info.nbytes), dtype="<f4").reshape(output_info.dims[1], output_info.dims[0]).copy()
        gguf_after_output_load = gguf.provider.stats_dict()

        with LazyPLERC1Reader(ple_path, direct=not args.buffered, stage_bytes=args.stage_bytes, metadata_head_cap=args.ple_metadata_head_cap, directory_page_cap=2) as lazy_ple:
            ple_after_open = lazy_ple.stats_dict()["provider"]
            expert_cache = PackedSlotCache(slot_bytes=info.expert_bytes, slot_count=args.expert_slots)
            seq = list(args.prompt)
            lazy_logits = None
            for _ in range(args.steps):
                lazy_logits = forward_pass(seq, gguf=gguf, ple=lazy_ple, expert_cache=expert_cache, output_matrix=output_matrix, tensor_name=tensor_name, expert_count=info.expert_count)
                seq.append(choose_next(lazy_logits))
            lazy_final = forward_pass(seq, gguf=gguf, ple=lazy_ple, expert_cache=expert_cache, output_matrix=output_matrix, tensor_name=tensor_name, expert_count=info.expert_count)
            lazy_stats = {
                "expert_cache": expert_cache.stats_dict(),
                "ple": lazy_ple.stats_dict(),
                "gguf_provider": gguf.provider.stats_dict(),
                "phase_accounting": {
                    "gguf_output_matrix_load_delta": stats_delta(gguf_before_output_load, gguf_after_output_load),
                    "gguf_lazy_forward_delta_including_embedding_rows": stats_delta(gguf_after_output_load, gguf.provider.stats_dict()),
                    "ple_open_header_manifest": dict(ple_after_open),
                    "ple_lazy_forward_delta": stats_delta(ple_after_open, lazy_ple.stats_dict()["provider"]),
                },
            }

        ple_container = read_sparse_container(ple_path)
        seq_control = list(args.prompt)
        control_logits = None
        for _ in range(args.steps):
            control_logits = eager_forward_pass(seq_control, gguf=gguf, ple_container=ple_container, output_matrix=output_matrix, tensor_name=tensor_name, expert_count=info.expert_count)
            seq_control.append(choose_next(control_logits))
        control_final = eager_forward_pass(seq_control, gguf=gguf, ple_container=ple_container, output_matrix=output_matrix, tensor_name=tensor_name, expert_count=info.expert_count)

        exact_tokens = seq == seq_control
        exact_logits = bool(np.array_equal(lazy_final, control_final))
        wall = time.perf_counter() - t0
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        resident_bound = (
            expert_cache.capacity_bytes
            + lazy_ple.stats_dict()["index_reader_resident_bound_bytes"]
            + gguf.provider.stage_bytes
            + lazy_ple.provider.stage_bytes
            + output_matrix.nbytes
            + output_matrix.nbytes  # upper allowance for hidden/logits/interpreter-visible vector temporaries in this prototype
        )
        result = {
            "schema": "qwen4boom.streamed-inference-prototype.v1",
            "status": "PASS_SYNTHETIC_EXACT_CONTROL_NOT_MODEL_QUALITY_OR_SPEED",
            "wall_seconds": wall,
            "gguf": {
                "path": str(args.gguf),
                "sha256": sha256_file(args.gguf),
                "expert_tensor": tensor_name,
                "expert_dims": list(info.dims),
                "expert_bytes": info.expert_bytes,
                "metadata_bytes_read": gguf.metadata_bytes_read,
                "provider": lazy_stats["gguf_provider"],
            },
            "ple": {
                "path": str(ple_path),
                "sha256": sha256_file(ple_path),
                "rows_covered": int(len(covered_rows)),
                "file_bytes": ple_path.stat().st_size,
                "manifest_row_count": ple_manifest["row_count"],
                "owner_format": ple_manifest["format"],
                "metadata_and_directory_bytes_counted": True,
            },
            "control": {
                "prompt": list(args.prompt),
                "lazy_tokens": [int(x) for x in seq],
                "eager_tokens": [int(x) for x in seq_control],
                "exact_token_sequence": exact_tokens,
                "exact_final_logits_bitwise": exact_logits,
                "generated_steps": args.steps,
                "candidate_token_mask": CANDIDATE_TOKENS,
                "accepted_token_boundary": "all synthetic output positions are direct target outputs; no speculative/rejected draft tokens exist in this prototype",
            },
            "resident_bound_bytes_prototype_controlled_allocations": resident_bound,
            "rss_peak_bytes_linux_process": int(rss1) * 1024,
            "rss_peak_delta_bytes_linux_process": max(0, int(rss1 - rss0)) * 1024,
            "lazy_runtime_stats": lazy_stats,
            "load_vs_token_boundary": {
                "load_time": "GGUF directory/output matrix/PLERC1 header are read once; expert and PLE row payloads are not loaded wholesale",
                "per_token": "expert payload cache misses and PLE payload lookups occur inside the per-token forward pass",
                "not_full_model": "this is a synthetic end-to-end consumer, not qwen4exp graph execution or release speed evidence",
            },
        }
        if not exact_tokens or not exact_logits:
            result["status"] = "FAIL_EXACT_CONTROL"
        return result


class FailAfterReads:
    """Provider proxy for full-path failure injection."""

    def __init__(self, inner, fail_after: int):
        self.inner = inner
        self.fail_after = fail_after
        self.reads = 0
        for name in ("size", "alignment", "stage_bytes"):
            setattr(self, name, getattr(inner, name))

    def _tick(self):
        self.reads += 1
        if self.reads > self.fail_after:
            raise BoundedIOError("injected full-path provider failure")

    def read_at(self, offset, length):
        self._tick()
        return self.inner.read_at(offset, length)

    def read_at_into(self, offset, length, dst, dst_offset=0):
        self._tick()
        return self.inner.read_at_into(offset, length, dst, dst_offset)

    def stats_dict(self):
        return self.inner.stats_dict()

    def close(self):
        return self.inner.close()


def failure_injection_control(args, ple_path: Path) -> dict:
    with BoundedWeightProvider(args.gguf, stage_bytes=args.stage_bytes, direct=not args.buffered, fail_closed=True) as base:
        failing = FailAfterReads(base, fail_after=0)
        try:
            with GGUFRandomAccess(args.gguf, provider=failing) as gguf:
                gguf.read_tensor_slice("output.weight", 0, 4)
        except BoundedIOError as e:
            return {"status": "PASS_FAIL_CLOSED", "error": str(e), "reads_before_failure": failing.reads}
        except Exception as e:
            return {"status": "FAIL_WRONG_ERROR", "error": repr(e), "reads_before_failure": failing.reads}
    return {"status": "FAIL_NO_INJECTED_ERROR"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/tmp/boom-test-models/qwen4exp-moe.gguf")
    ap.add_argument("--expert-tensor", default="blk.0.ffn_gate_up_exps.weight")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--stage-bytes", type=int, default=65536)
    ap.add_argument("--expert-slots", type=int, default=1)
    ap.add_argument("--ple-metadata-head-cap", type=int, default=4)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--prompt", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--buffered", action="store_true", help="use buffered file IO as a diagnostic control; default direct/fail-closed")
    args = ap.parse_args(argv)

    result = run_pair(args)
    result["failure_injection"] = failure_injection_control(args, Path(args.work_dir) / "prototype-context.plerc1")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "exact_tokens": result["control"]["exact_token_sequence"], "output": str(out)}, sort_keys=True))
    return 0 if result["status"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
