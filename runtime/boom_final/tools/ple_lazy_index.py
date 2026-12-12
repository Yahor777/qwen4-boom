#!/usr/bin/env python3
"""Bounded random-access reader for the owner's exact PLE-RC1 containers.

This module reuses the exact PLERC1 payload/config/addressing code from
runtime/rc1/compact_codecs. Unlike the diagnostic readers there, it never calls
Path.read_bytes() or mmap for the container: header, directory pages, metadata and
payloads are read on demand through BoundedWeightProvider.
"""
from __future__ import annotations

import json
import struct
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.rc1.compact_codecs.ple_rc1_format import CONFIGS, HEADER_BYTES, MAGIC, VERSION, WIDTH, decode_payload, head_for_row

try:
    from .bounded_weight_provider import BoundedWeightProvider
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bounded_weight_provider import BoundedWeightProvider


class PLELazyIndexError(RuntimeError):
    pass


class LazyPLERC1Reader:
    """Random-access PLERC1 sparse/direct reader with bounded metadata caches."""

    HEADER_STRUCT = struct.Struct("<8sIIQQQQQQ")
    DIRECTORY_RECORD = struct.Struct("<IQBxxx")

    def __init__(
        self,
        path,
        *,
        provider: BoundedWeightProvider | None = None,
        stage_bytes: int = 1024 * 1024,
        direct: bool = True,
        metadata_head_cap: int = 4,
        directory_page_cap: int = 2,
    ):
        self.path = Path(path)
        self.provider = provider if provider is not None else BoundedWeightProvider(path, stage_bytes=stage_bytes, direct=direct, fail_closed=True)
        self.owns_provider = provider is None
        if metadata_head_cap < 1 or directory_page_cap < 1:
            raise PLELazyIndexError("cache capacities must be positive")
        self.metadata_head_cap = metadata_head_cap
        self.directory_page_cap = directory_page_cap
        self._head_cache = OrderedDict()
        self._dir_pages = OrderedDict()
        self.stats = {
            "header_bytes_read": 0,
            "manifest_bytes_read": 0,
            "codebook_bytes_read": 0,
            "directory_bytes_read": 0,
            "payload_bytes_read": 0,
            "row_lookups": 0,
            "payload_cache_hits": 0,
            "directory_page_hits": 0,
            "directory_page_misses": 0,
            "codebook_hits": 0,
            "codebook_misses": 0,
            "codebook_evictions": 0,
            "directory_page_evictions": 0,
        }
        self._parse_header()

    def close(self):
        if self.owns_provider:
            self.provider.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read(self, offset: int, length: int, kind: str) -> bytes:
        try:
            data = self.provider.read_at(offset, length)
        except Exception as e:
            raise PLELazyIndexError(f"PLERC1 {kind} read failed at offset {offset} length {length}: {e}") from e
        self.stats[f"{kind}_bytes_read"] += length
        return data

    def _parse_header(self):
        raw = self._read(0, HEADER_BYTES, "header")
        magic, version, header_bytes, valid_end, metadata_offset, directory_offset, payload_offset, file_size, manifest_len = self.HEADER_STRUCT.unpack_from(raw, 0)
        if magic != MAGIC or version != VERSION or header_bytes != HEADER_BYTES:
            raise PLELazyIndexError("invalid PLERC1 magic/version/header size")
        if file_size != self.provider.size:
            raise PLELazyIndexError(f"PLERC1 file size mismatch: header={file_size} actual={self.provider.size}")
        if manifest_len == 0 or manifest_len > HEADER_BYTES - 128:
            raise PLELazyIndexError("invalid PLERC1 manifest length")
        offsets = [metadata_offset, directory_offset, payload_offset, file_size]
        if any(x < 0 for x in offsets) or metadata_offset < HEADER_BYTES or not (metadata_offset <= payload_offset <= file_size):
            raise PLELazyIndexError("invalid PLERC1 section ordering/overflow")
        if directory_offset != 0 and not (metadata_offset <= directory_offset <= payload_offset):
            raise PLELazyIndexError("invalid PLERC1 directory section ordering/overflow")
        try:
            manifest = json.loads(raw[128:128 + manifest_len].decode("ascii"))
        except Exception as e:
            raise PLELazyIndexError(f"invalid PLERC1 manifest JSON: {e}") from e
        self.stats["manifest_bytes_read"] = manifest_len
        fmt = manifest.get("format")
        if fmt not in ("PLE_RC1_SPARSE_BOUNDED", "PLE_RC1_DIRECT"):
            raise PLELazyIndexError(f"unsupported PLERC1 format {fmt!r}")
        configs = manifest.get("head_config_ids")
        if not isinstance(configs, list) or len(configs) != 16 or any(int(x) not in CONFIGS for x in configs):
            raise PLELazyIndexError("invalid PLERC1 head_config_ids")
        required_layout_keys = ["metadata_offsets"] + (["payload_offsets"] if fmt == "PLE_RC1_DIRECT" else [])
        for key in required_layout_keys:
            vals = manifest.get(key)
            if not isinstance(vals, list) or len(vals) != 16 or any(int(x) < 0 for x in vals):
                raise PLELazyIndexError(f"invalid PLERC1 {key}")
        self.manifest = manifest
        self.format = fmt
        self.valid_end = int(valid_end)
        self.metadata_offset = int(metadata_offset)
        self.directory_offset = int(directory_offset)
        self.payload_offset = int(payload_offset)
        self.file_size = int(file_size)
        if self.format == "PLE_RC1_SPARSE_BOUNDED":
            row_count = int(manifest.get("row_count", -1))
            if self.directory_offset == 0 or row_count < 0 or self.directory_offset + row_count * 16 > self.payload_offset:
                raise PLELazyIndexError("sparse directory overflows payload section")
            self.row_count = row_count
        else:
            if self.directory_offset != 0:
                raise PLELazyIndexError("direct PLERC1 container must not have a sparse directory section")
            self.row_count = self.valid_end
            if int(manifest.get("rows_written", -1)) != self.valid_end and manifest.get("coverage") == "complete_direct_rows":
                raise PLELazyIndexError("complete direct container row count mismatch")

    def _head_codebooks(self, head: int):
        if head < 0 or head >= 16:
            raise PLELazyIndexError("head outside PLERC1 range")
        if head in self._head_cache:
            self.stats["codebook_hits"] += 1
            self._head_cache.move_to_end(head)
            return self._head_cache[head]
        self.stats["codebook_misses"] += 1
        cfg_id = int(self.manifest["head_config_ids"][head])
        cfg = CONFIGS[cfg_id]
        rel = int(self.manifest["metadata_offsets"][head])
        nb = WIDTH // cfg["block"]
        shape_count = nb * cfg["k"] * cfg["block"]
        total = 512 + shape_count * 2
        start = self.metadata_offset + rel
        metadata_end = self.directory_offset if self.format == "PLE_RC1_SPARSE_BOUNDED" else self.payload_offset
        if start < self.metadata_offset or start + total > metadata_end:
            raise PLELazyIndexError("codebook metadata range overflow")
        raw = self._read(start, total, "codebook")
        scale = np.frombuffer(raw[:512], dtype="<u2").copy()
        shape = np.frombuffer(raw[512:], dtype="<u2").copy().reshape(nb, cfg["k"], cfg["block"])
        value = (shape, scale)
        self._head_cache[head] = value
        if len(self._head_cache) > self.metadata_head_cap:
            self._head_cache.popitem(last=False)
            self.stats["codebook_evictions"] += 1
        return value

    def _directory_page(self, page: int) -> bytes:
        if page in self._dir_pages:
            self.stats["directory_page_hits"] += 1
            self._dir_pages.move_to_end(page)
            return self._dir_pages[page]
        self.stats["directory_page_misses"] += 1
        start = self.directory_offset + page * 4096
        length = min(4096, self.payload_offset - start)
        if length < 0:
            raise PLELazyIndexError("directory page outside section")
        data = self._read(start, length, "directory")
        self._dir_pages[page] = data
        if len(self._dir_pages) > self.directory_page_cap:
            self._dir_pages.popitem(last=False)
            self.stats["directory_page_evictions"] += 1
        return data

    def _directory_record(self, index: int) -> tuple[int, int, int]:
        if index < 0 or index >= self.row_count:
            raise PLELazyIndexError("directory index outside row count")
        byte_index = index * 16
        page = byte_index // 4096
        within = byte_index % 4096
        data = self._directory_page(page)
        if within + 16 > len(data):
            # records never straddle pages because 4096 is divisible by 16
            raise PLELazyIndexError("sparse directory record truncated")
        return self.DIRECTORY_RECORD.unpack_from(data, within)

    def _lookup_sparse(self, row_id: int) -> bytes:
        lo = 0
        hi = self.row_count
        while lo < hi:
            mid = (lo + hi) // 2
            rid, _off, _ln = self._directory_record(mid)
            if rid < row_id:
                lo = mid + 1
            else:
                hi = mid
        if lo >= self.row_count:
            raise KeyError(f"row_id {row_id} not present in sparse bounded artifact")
        rid, rel, ln = self._directory_record(lo)
        if rid != row_id:
            raise KeyError(f"row_id {row_id} not present in sparse bounded artifact")
        h, _local = head_for_row(row_id)
        expected = CONFIGS[int(self.manifest["head_config_ids"][h])]["payload"]
        if ln != expected:
            raise PLELazyIndexError(f"sparse row payload length {ln} != expected {expected}")
        start = self.payload_offset + rel
        if start < self.payload_offset or start + ln > self.file_size:
            raise PLELazyIndexError("sparse payload range overflow")
        return self._read(start, ln, "payload")

    def _lookup_direct(self, row_id: int) -> bytes:
        h, local = head_for_row(row_id)
        cfg = CONFIGS[int(self.manifest["head_config_ids"][h])]
        rel = int(self.manifest["payload_offsets"][h]) + local * cfg["payload"]
        start = self.payload_offset + rel
        if start < self.payload_offset or start + cfg["payload"] > self.file_size:
            raise PLELazyIndexError("direct payload range overflow")
        return self._read(start, cfg["payload"], "payload")

    def lookup_payload(self, row_id: int) -> bytes:
        row_id = int(row_id)
        if row_id < 0 or row_id >= self.valid_end:
            raise PLELazyIndexError("row_id outside valid PLERC1 range")
        self.stats["row_lookups"] += 1
        if self.format == "PLE_RC1_SPARSE_BOUNDED":
            return self._lookup_sparse(row_id)
        return self._lookup_direct(row_id)

    def decode_row(self, row_id: int) -> np.ndarray:
        h, _local = head_for_row(int(row_id))
        cfg_id = int(self.manifest["head_config_ids"][h])
        shape, scale = self._head_codebooks(h)
        return decode_payload(self.lookup_payload(row_id), cfg_id, shape, scale)

    def decode_rows(self, row_indices) -> np.ndarray:
        return np.stack([self.decode_row(int(r)) for r in np.asarray(row_indices).reshape(-1)])

    def stats_dict(self) -> dict:
        resident_bound = (
            self.metadata_head_cap * self._max_codebook_bytes()
            + self.directory_page_cap * 4096
            + HEADER_BYTES
        )
        return {
            **self.stats,
            "format": self.format,
            "row_count": self.row_count,
            "metadata_head_cap": self.metadata_head_cap,
            "directory_page_cap": self.directory_page_cap,
            "index_reader_resident_bound_bytes": resident_bound,
            "provider": self.provider.stats_dict(),
        }

    def _max_codebook_bytes(self) -> int:
        total = 0
        for cfg_id in self.manifest["head_config_ids"]:
            cfg = CONFIGS[int(cfg_id)]
            total = max(total, 512 + (WIDTH // cfg["block"]) * cfg["k"] * cfg["block"] * 2)
        return total
