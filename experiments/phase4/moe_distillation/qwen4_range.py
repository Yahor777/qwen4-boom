#!/usr/bin/env python3
"""HTTP range reader for pinned Qwen4 safetensors shards.

Only byte ranges required by an experiment are cached locally.  The cache stores
raw checkpoint bytes where practical, so cache accounting is physical rather
than an FP32-expanded estimate.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
RAW_URL = f"https://huggingface.co/{REPO}/raw/{REVISION}"
DTYPE_BYTES = {"BF16": 2, "F32": 4, "F16": 2, "I64": 8, "I32": 4, "U8": 1}


class CacheBudgetError(RuntimeError):
    pass


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def http_range(url: str, start: int, end: int, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "qwen4boom-phase4/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = response.read()
        status = getattr(response, "status", 200)
    expected = end - start + 1
    if status != 206 or len(data) != expected:
        raise RuntimeError(f"range read failed for {url}: status={status}, got={len(data)}, expected={expected}")
    return data


def http_get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4boom-phase4/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def bf16_bytes_to_float32(data: bytes) -> np.ndarray:
    if len(data) % 2:
        raise ValueError("BF16 byte payload has odd length")
    upper = np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16
    return upper.view(np.float32)


@dataclass(frozen=True)
class TensorMeta:
    name: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]


class HfRangeReader:
    def __init__(self, cache_dir: str | Path, budget_bytes: int = 2 * 1024**3, revision: str = REVISION):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.budget_bytes = int(budget_bytes)
        self.revision = revision
        self.base_url = f"https://huggingface.co/{REPO}/resolve/{revision}"
        self.raw_url = f"https://huggingface.co/{REPO}/raw/{revision}"
        self.index = self._cached_json_small("model.safetensors.index.json", f"{self.raw_url}/model.safetensors.index.json")
        self._headers: dict[str, dict] = {}

    def cache_bytes(self) -> int:
        if not self.cache_dir.exists():
            return 0
        return sum(p.stat().st_size for p in self.cache_dir.rglob("*") if p.is_file())

    def _check_budget(self, additional: int) -> None:
        total = self.cache_bytes() + int(additional)
        if total > self.budget_bytes:
            raise CacheBudgetError(f"cache budget exceeded: {total} > {self.budget_bytes} bytes")

    def _cached_json_small(self, name: str, url: str) -> dict:
        path = self.cache_dir / "small" / name
        if not path.exists():
            data = http_get(url, timeout=60)
            self._check_budget(len(data))
            _atomic_write(path, data)
        return json.loads(path.read_text())

    def fetch_small_file(self, repo_path: str, out_name: str | None = None) -> Path:
        out = self.cache_dir / "small" / (out_name or repo_path.replace("/", "__"))
        if not out.exists():
            base = self.base_url if repo_path.endswith((".model", ".bin")) else self.raw_url
            data = http_get(f"{base}/{repo_path}", timeout=120)
            self._check_budget(len(data))
            _atomic_write(out, data)
        return out

    def shard_header(self, shard: str) -> dict:
        if shard in self._headers:
            return self._headers[shard]
        path = self.cache_dir / "headers" / f"{shard}.json"
        if path.exists():
            header = json.loads(path.read_text())
        else:
            url = f"{self.base_url}/{shard}"
            first = http_range(url, 0, 7)
            header_len = struct.unpack("<Q", first)[0]
            payload = http_range(url, 8, 8 + header_len - 1)
            decoded = json.loads(payload)
            header = {"header_len": header_len, "tensors": decoded}
            raw = json.dumps(header, sort_keys=True).encode()
            self._check_budget(len(raw))
            _atomic_write(path, raw)
        self._headers[shard] = header
        return header

    def tensor_meta(self, name: str) -> TensorMeta:
        shard = self.index["weight_map"][name]
        entry = self.shard_header(shard)["tensors"][name]
        return TensorMeta(
            name=name,
            shard=shard,
            dtype=entry["dtype"],
            shape=tuple(int(x) for x in entry["shape"]),
            data_offsets=tuple(int(x) for x in entry["data_offsets"]),
        )

    def _cache_key(self, meta: TensorMeta, rows: tuple[int, ...] | None) -> str:
        row_part = "full" if rows is None else hashlib.sha256(",".join(map(str, rows)).encode()).hexdigest()[:20]
        safe = meta.name.replace("/", "_").replace(".", "_")
        return f"{safe}__{row_part}"

    def _read_exact(self, meta: TensorMeta, start_offset: int, nbytes: int, cache_key: str) -> bytes:
        raw_path = self.cache_dir / "tensors" / f"{cache_key}.bin"
        meta_path = self.cache_dir / "tensors" / f"{cache_key}.json"
        if raw_path.exists() and meta_path.exists():
            info = json.loads(meta_path.read_text())
            if info.get("bytes") == nbytes and raw_path.stat().st_size == nbytes:
                return raw_path.read_bytes()
            raise RuntimeError(f"corrupt cache entry: {raw_path}")
        url = f"{self.base_url}/{meta.shard}"
        max_chunk = 64 * 1024**2
        ranges = []
        done = 0
        while done < nbytes:
            take = min(max_chunk, nbytes - done)
            ranges.append((start_offset + done, start_offset + done + take - 1))
            done += take
        if len(ranges) == 1:
            chunks = [http_range(url, ranges[0][0], ranges[0][1])]
        else:
            with ThreadPoolExecutor(max_workers=8) as pool:
                chunks = list(pool.map(lambda r: http_range(url, r[0], r[1]), ranges))
        data = b"".join(chunks)
        self._check_budget(len(data) + len(cache_key) + 256)
        _atomic_write(raw_path, data)
        _atomic_write(meta_path, json.dumps({"tensor": meta.name, "bytes": nbytes, "cache_key": cache_key}, sort_keys=True).encode())
        return data

    def read_tensor(self, name: str, rows: Sequence[int] | None = None) -> torch.Tensor:
        meta = self.tensor_meta(name)
        if meta.dtype not in DTYPE_BYTES:
            raise ValueError(f"unsupported dtype {meta.dtype} for {name}")
        itemsize = DTYPE_BYTES[meta.dtype]
        header_len = int(self.shard_header(meta.shard)["header_len"])
        data_base = 8 + header_len

        if rows is None:
            rows_tuple = None
            start = data_base + meta.data_offsets[0]
            nbytes = meta.data_offsets[1] - meta.data_offsets[0]
            out_shape = meta.shape
        else:
            if len(meta.shape) < 2:
                raise ValueError("row slicing requires a tensor with at least 2 dimensions")
            rows_tuple = tuple(sorted(set(int(r) for r in rows)))
            if not rows_tuple or min(rows_tuple) < 0 or max(rows_tuple) >= meta.shape[0]:
                raise ValueError(f"invalid rows for {name}")
            row_elements = int(np.prod(meta.shape[1:]))
            row_bytes = row_elements * itemsize
            pieces = []
            i = 0
            while i < len(rows_tuple):
                j = i
                while j + 1 < len(rows_tuple) and rows_tuple[j + 1] == rows_tuple[j] + 1:
                    j += 1
                first, last = rows_tuple[i], rows_tuple[j]
                begin = data_base + meta.data_offsets[0] + first * row_bytes
                length = (last - first + 1) * row_bytes
                pieces.append((begin, length, first, last))
                i = j + 1
            # Adjacent row groups are concatenated in row order.  Because rows_tuple
            # is sorted, concatenation of group payloads yields the requested row order.
            key = self._cache_key(meta, rows_tuple)
            raw_path = self.cache_dir / "tensors" / f"{key}.bin"
            meta_path = self.cache_dir / "tensors" / f"{key}.json"
            nbytes = len(rows_tuple) * row_bytes
            if raw_path.exists() and meta_path.exists() and raw_path.stat().st_size == nbytes:
                data = raw_path.read_bytes()
            else:
                data = self._read_rows_from_cached_superset(meta, rows_tuple, row_bytes)
                if data is None:
                    # Sparse embedding/expert rows are otherwise hundreds of serial
                    # HTTP round-trips.  Fetch row groups concurrently, preserving
                    # the deterministic sorted row order of pieces.
                    with ThreadPoolExecutor(max_workers=16) as pool:
                        parts = list(pool.map(lambda part: self._read_uncached_range(meta, part[0], part[1]), pieces))
                    data = b"".join(parts)
                    self._check_budget(len(data) + 256)
                    _atomic_write(raw_path, data)
                    _atomic_write(meta_path, json.dumps({"tensor": meta.name, "rows": rows_tuple, "bytes": nbytes}, sort_keys=True).encode())
            out_shape = (len(rows_tuple),) + meta.shape[1:]
            key = None
            start = -1
        if rows is None:
            key = self._cache_key(meta, None)
            data = self._read_exact(meta, start, nbytes, key)

        if meta.dtype == "BF16":
            arr = bf16_bytes_to_float32(data)
            tensor = torch.from_numpy(arr.copy()).reshape(out_shape)
        elif meta.dtype == "F32":
            tensor = torch.from_numpy(np.frombuffer(data, dtype="<f4").copy()).reshape(out_shape)
        elif meta.dtype == "I64":
            tensor = torch.from_numpy(np.frombuffer(data, dtype="<i8").copy()).reshape(out_shape)
        else:
            raise ValueError(f"decode not implemented for {meta.dtype}")
        return tensor

    def _read_rows_from_cached_superset(self, meta: TensorMeta, rows: tuple[int, ...], row_bytes: int) -> bytes | None:
        tensors_dir = self.cache_dir / "tensors"
        if not tensors_dir.exists():
            return None
        requested = set(rows)
        for info_path in sorted(tensors_dir.glob("*.json")):
            try:
                info = json.loads(info_path.read_text())
                cached_rows = tuple(int(x) for x in info.get("rows", ()))
            except Exception:
                continue
            if info.get("tensor") != meta.name or not cached_rows or not requested.issubset(cached_rows):
                continue
            raw_path = info_path.with_suffix(".bin")
            if not raw_path.exists() or raw_path.stat().st_size != len(cached_rows) * row_bytes:
                continue
            positions = {row: i for i, row in enumerate(cached_rows)}
            data = raw_path.read_bytes()
            return b"".join(data[positions[row] * row_bytes : (positions[row] + 1) * row_bytes] for row in rows)
        return None

    def _read_uncached_range(self, meta: TensorMeta, begin: int, length: int) -> bytes:
        url = f"{self.base_url}/{meta.shard}"
        max_chunk = 64 * 1024**2
        ranges = []
        done = 0
        while done < length:
            take = min(max_chunk, length - done)
            ranges.append((begin + done, begin + done + take - 1))
            done += take
        if len(ranges) == 1:
            return http_range(url, ranges[0][0], ranges[0][1])
        with ThreadPoolExecutor(max_workers=4) as pool:
            chunks = list(pool.map(lambda r: http_range(url, r[0], r[1]), ranges))
        return b"".join(chunks)

    def cache_manifest(self) -> dict:
        files = []
        for p in sorted(self.cache_dir.rglob("*")):
            if p.is_file():
                files.append({"path": str(p.relative_to(self.cache_dir)), "bytes": p.stat().st_size})
        return {
            "cache_dir": str(self.cache_dir),
            "budget_bytes": self.budget_bytes,
            "total_bytes": sum(x["bytes"] for x in files),
            "files": files,
        }
