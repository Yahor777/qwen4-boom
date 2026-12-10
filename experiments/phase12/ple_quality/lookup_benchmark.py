#!/usr/bin/env python3
"""Bounded CPU lookup/access benchmark for compressed and uncompressed PLE rows."""
from __future__ import annotations

import csv
import json
import mmap
import os
import struct
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import zstandard as zstd

from phase12_common import OUT, PLE_HEAD_VOCAB_SIZES, json_dump, load_all, write_csv
from ple_codecs import codec_specs, decode_rows, encode_rows
from phase12_common import generic_direct_layout
from lossless_compression_audit import HEADER, MAGIC, block_transform

BENCH_CODECS = ["pvq9_x9", "pvq13_l13", "pvq17_m17", "scalar_lloyd1_rms", "pvq33_h33", "scalar_lloyd2_rms", "scalar_lloyd3_rms", "scalar_lloyd4_rms", "gguf_q4_0", "gguf_iq4_nl", "gguf_q8_0", "bf16_exact"]


def align64(x: int) -> int:
    return (x + 63) & ~63


class BlockArchiveReader:
    def __init__(self, path: Path):
        self._file = path.open("rb")
        self.blob = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, rows, payload_len, block_size, codec_id, transform_id, dir_off, payload_off, file_size, manifest_len = HEADER.unpack_from(self.blob, 0)
        if magic != MAGIC or version != 1 or file_size != len(self.blob):
            raise ValueError("bad archive")
        self.rows = rows
        self.payload_len = payload_len
        self.block_size = block_size
        self.manifest = json.loads(self.blob[HEADER.size:HEADER.size + manifest_len].decode("ascii"))
        row_id_off = align64(HEADER.size + manifest_len)
        self.row_ids = np.frombuffer(self.blob[row_id_off:row_id_off + rows * 4], dtype="<u4").copy()
        head_off = align64(row_id_off + rows * 4)
        self.heads = np.frombuffer(self.blob[head_off:head_off + rows], dtype=np.uint8).copy()
        self.entries = [struct.unpack_from("<QQ", self.blob, dir_off + i * 16) for i in range((rows + block_size - 1) // block_size)]
        self.dctx = zstd.ZstdDecompressor()

    def decode_block(self, block: int) -> np.ndarray:
        start = block * self.block_size
        n = min(self.rows - start, self.block_size)
        off, ln = self.entries[block]
        rawt = self.dctx.decompress(self.blob[off:off + ln], max_output_size=n * self.payload_len)
        raw = block_transform(rawt, n, self.payload_len, self.heads[start:start + n], self.manifest["transform"], inverse=True)
        return np.frombuffer(raw, dtype=np.uint8).reshape(n, self.payload_len).copy()

    def row_payload(self, row_index: int, block_cache: dict | None = None) -> np.ndarray:
        block = row_index // self.block_size
        start = block * self.block_size
        if block_cache is not None:
            if block not in block_cache:
                block_cache[block] = self.decode_block(block)
            arr = block_cache[block]
        else:
            arr = self.decode_block(block)
        return arr[row_index - start]


def timed_lookups(fn, indices: np.ndarray, batch: int = 1024) -> dict:
    # warmup outside measured region is caller-controlled; measure in batches to reduce timer noise.
    times = []
    for start in range(0, len(indices), batch):
        part = indices[start:start + batch]
        t0 = time.perf_counter_ns()
        for x in part:
            fn(int(x))
        times.append((time.perf_counter_ns() - t0) / len(part))
    return {"ns_per_lookup_mean": float(np.mean(times)), "ns_per_lookup_p50": float(np.percentile(times, 50)), "ns_per_lookup_p90": float(np.percentile(times, 90))}


def fadvise_dontneed(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def main() -> None:
    rows_data, seqs, _weights, _grams = load_all()
    positions = np.arange(len(rows_data["ids"]), dtype=np.int64)
    pos_for_row = {int(r): i for i, r in enumerate(rows_data["ids"].tolist())}
    val_indices = []
    for s in seqs:
        if s["split"] == "validation":
            val_indices.extend([pos_for_row[int(r)] for r in s["rows"].reshape(-1).tolist()])
    val_indices = np.asarray(val_indices, dtype=np.int64)
    rng = np.random.default_rng(20261210)
    random_indices = rng.choice(len(rows_data["ids"]), size=min(8192, len(rows_data["ids"])), replace=False).astype(np.int64)
    random_ratio_rows = []
    random_ratio_path = OUT / "LOSSLESS_RANDOM_ROWS.csv"
    if random_ratio_path.exists():
        random_ratio_rows = list(csv.DictReader(random_ratio_path.open()))
    random_ratios = {(r["codec"], int(r["block_size_rows"])): float(r["compression_ratio_vs_raw_payload"]) for r in random_ratio_rows}
    out = []
    rawdir = OUT / "lookup_raw"
    rawdir.mkdir(parents=True, exist_ok=True)
    for codec in BENCH_CODECS:
        payload = encode_rows(codec, rows_data["values"], rows_data["heads"], positions)
        raw_path = rawdir / f"{codec}.rawrows"
        raw_path.write_bytes(payload.tobytes())
        payload_len = payload.shape[1]
        fadvise_dontneed(raw_path)
        mm = np.memmap(raw_path, dtype=np.uint8, mode="r").reshape(len(payload), payload_len)
        # First-touch random lookup is cold-ish for this bounded file after DONTNEED; no root page-cache reset claim.
        cold = timed_lookups(lambda i: mm[i].copy(), random_indices[:2048], batch=256)
        warm = timed_lookups(lambda i: mm[i].copy(), random_indices[:2048], batch=256)
        real = timed_lookups(lambda i: mm[i].copy(), val_indices[:8192], batch=1024)
        spec = codec_specs()[codec]
        full_layout = generic_direct_layout([spec["payload"]] * 16, [spec["metadata_per_head"]] * 16)
        base = {
            "codec": codec,
            "storage_method": "uncompressed_mmap_fixed_rows",
            "compressed_block_rows": 0,
            "physical_file_bytes_bounded": raw_path.stat().st_size,
            "total_physical_model_bytes_projection": full_layout["total_bytes"],
            "resident_ram_bytes_if_fully_preloaded_projection": full_layout["total_bytes"],
            "resident_ram_bytes_mmap_min": 0,
            "resident_ram_accounting_note": "mmap pages become resident only when touched; bounded benchmark does not prove full-table RSS",
            "index_overhead_bytes": 0,
            "random_coldish_ns_per_lookup": cold["ns_per_lookup_mean"],
            "random_warm_ns_per_lookup": warm["ns_per_lookup_mean"],
            "real_validation_ns_per_lookup": real["ns_per_lookup_mean"],
            "lookup_batch_mode": "single row",
            "decoded_memory_per_row_bytes": 256,
            "resident_vram_bytes_required": 0,
            "storage_io_note": "bounded CPU VM measurement after posix_fadvise DONTNEED; not root cold-cache and not NVMe production proof",
            "evidence": "MEASURED bounded CPU access; mmap residency reduces RAM/VRAM but is not compression and does not reduce total physical model size",
        }
        out.append(base)
        for block in [16, 64, 256]:
            ap = OUT / "lossless_archives" / f"{codec}.b{block}.raw.pllz"
            if not ap.exists():
                continue
            fadvise_dontneed(ap)
            reader = BlockArchiveReader(ap)
            # Keep the parsed index resident, then drop any payload pages that sharing
            # a filesystem page with the header/directory may have warmed.
            fadvise_dontneed(ap)
            compressed_payload_bytes = sum(e[1] for e in reader.entries)
            padded_compressed_payload_bytes = sum(align64(e[1]) for e in reader.entries)
            bounded_payload_ratio = compressed_payload_bytes / (len(payload) * payload_len)
            bounded_padded_payload_ratio = padded_compressed_payload_bytes / (len(payload) * payload_len)
            base_payload_ratio = random_ratios.get((codec, block), bounded_payload_ratio)
            ratio_source = "frozen_stratified_random_rows" if (codec, block) in random_ratios else "frequency_biased_bounded_rows_fallback"
            # The archive writer pads every compressed frame to 64 bytes. Scale the
            # representative per-block compressed size first, then apply the same padding.
            compressed_bytes_per_block_estimate = block * payload_len * base_payload_ratio
            padded_bytes_per_block_estimate = float(np.ceil(compressed_bytes_per_block_estimate / 64.0) * 64.0)
            payload_ratio = padded_bytes_per_block_estimate / (block * payload_len)
            compressed_padding_bytes = padded_compressed_payload_bytes - compressed_payload_bytes
            archive_index_overhead = ap.stat().st_size - padded_compressed_payload_bytes
            # Scaling uses the measured compressed-payload ratio plus exact scaling
            # of block-directory overhead. A full direct table is canonically ordered, so
            # unlike this bounded sparse archive it does not need per-row row-id/head arrays.
            # It remains an estimate because full-table zstd entropy need not equal the
            # bounded/random sample, not a substitute for a real file.
            block_count_full_table = sum((int(n) + block - 1) // block for n in PLE_HEAD_VOCAB_SIZES)
            compressed_total_estimate = int(round(
                full_layout["total_bytes"]
                - 160_003_086 * payload_len
                + 160_003_086 * payload_len * payload_ratio
                + block_count_full_table * 16
                + 4096
            ))
            coldz = timed_lookups(lambda i: reader.row_payload(i), random_indices[:2048], batch=256)
            warmz = timed_lookups(lambda i: reader.row_payload(i), random_indices[:2048], batch=256)
            # Batch grouped lookup emulates speculative 16-row token lookup: sort rows in a batch,
            # decompress each needed block once, then serve rows from the block cache.
            batch_times = []
            for start in range(0, min(8192, len(val_indices)), 256):
                inds = val_indices[start:start + 256]
                t0 = time.perf_counter_ns()
                cache = {}
                for x in sorted(set(int(v) for v in inds)):
                    reader.row_payload(x, cache)
                batch_times.append((time.perf_counter_ns() - t0) / len(inds))
            grouped = float(np.mean(batch_times))
            # Small hot-row cache stores quantized row payloads; decoded BF16 size is accounted separately.
            cache_capacity = 4096
            hot = OrderedDict()
            hits = 0
            t0 = time.perf_counter_ns()
            count = min(8192, len(val_indices))
            for xv in val_indices[:count]:
                x = int(xv)
                if x in hot:
                    hits += 1
                    hot.move_to_end(x)
                else:
                    hot[x] = reader.row_payload(x).copy()
                    if len(hot) > cache_capacity:
                        hot.popitem(last=False)
            hot_ns = (time.perf_counter_ns() - t0) / count
            out.append({
                "codec": codec,
                "storage_method": "block_zstd_random_access",
                "compressed_block_rows": block,
                "physical_file_bytes_bounded": ap.stat().st_size,
                "total_physical_model_bytes_projection": full_layout["total_bytes"],
                "compressed_total_physical_model_bytes_bounded_scaling_estimate": compressed_total_estimate,
                "compressed_payload_ratio_bounded": bounded_payload_ratio,
                "compressed_payload_ratio_bounded_including_frame_padding": bounded_padded_payload_ratio,
                "compressed_frame_padding_bytes_bounded": compressed_padding_bytes,
                "compressed_payload_ratio_used_for_projection": payload_ratio,
                "compressed_projection_ratio_source": ratio_source,
                "resident_ram_bytes_if_fully_preloaded_projection": compressed_total_estimate,
                "resident_ram_bytes_mmap_min": 0,
                "resident_ram_block_cache_max_bytes_payload_only": block * payload_len,
                "resident_ram_accounting_note": "compressed mmap pages plus decoded block/hot cache; bounded benchmark does not prove full-table RSS",
                "index_overhead_bytes": archive_index_overhead,
                "random_coldish_ns_per_lookup": coldz["ns_per_lookup_mean"],
                "random_warm_ns_per_lookup": warmz["ns_per_lookup_mean"],
                "real_validation_ns_per_lookup": hot_ns,
                "grouped_speculative_ns_per_lookup": grouped,
                "lookup_batch_mode": "single cold/warm; grouped 256-lookup batch; 4096-row hot cache for validation stream",
                "hot_cache_rows": cache_capacity,
                "hot_cache_hit_rate_validation_stream": hits / count,
                "hot_cache_max_bytes_payload_only": cache_capacity * payload_len,
                "decoded_memory_per_row_bytes": 256,
                "resident_vram_bytes_required": 0,
                "storage_io_note": "one random row requires decompressing its block; block payload read is smaller than a 4KiB page but page amplification depends on filesystem/layout",
                "evidence": "MEASURED bounded CPU Python/zstd access; memory columns are accounting, not integrated runtime RSS proof",
            })
        print(json.dumps({"event": "phase12_lookup_codec", "codec": codec}))
    write_csv(OUT / "LOOKUP_BENCHMARK.csv", out)
    json_dump(OUT / "LOOKUP_BENCHMARK_AUDIT.json", {
        "validation_lookup_count": int(len(val_indices)),
        "random_lookup_count": int(len(random_indices)),
        "boundary": "bounded unique rows on CPU VM; no GPU, no production kernel, no full table materialization",
    })
    print(json.dumps({"event": "phase12_lookup_done", "rows": len(out)}))


if __name__ == "__main__":
    main()
