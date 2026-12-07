"""Memory-bounded HTTP access to Hugging Face safetensors checkpoints.

The checkpoint is never materialized as a whole.  Small JSON metadata files are
cached, while tensor payloads are fetched with HTTP range requests.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DTYPE_ITEMS = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    file: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]
    header_len: int
    nbytes: int
    numel: int

    @property
    def itemsize(self) -> int:
        return DTYPE_ITEMS[self.dtype]

    @property
    def data_start_absolute(self) -> int:
        return 8 + self.header_len + self.data_offsets[0]


class HfStreamingCheckpoint:
    def __init__(self, repo_id: str, revision: str = "main", cache_dir: str | Path = "data/hf_cache", timeout: int = 60):
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
        self.api_url = f"https://huggingface.co/api/models/{repo_id}"
        self._index: dict[str, Any] | None = None
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._tensors: dict[str, TensorInfo] | None = None

    def _request(self, url: str, headers: dict[str, str] | None = None) -> bytes:
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers=headers or {})
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    return response.read()
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"failed to fetch {url}: {last_error}")

    def api_info(self) -> dict[str, Any]:
        cache = self.cache_dir / "api_info.json"
        if cache.exists():
            return json.loads(cache.read_text())
        data = json.loads(self._request(self.api_url).decode())
        cache.write_text(json.dumps(data, indent=2, sort_keys=True))
        return data

    def fetch_small_file(self, filename: str) -> bytes:
        cache = self.cache_dir / "small" / filename
        if cache.exists():
            return cache.read_bytes()
        data = self._request(f"{self.base_url}/{filename}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
        return data

    def read_range(self, filename: str, start: int, end_exclusive: int) -> bytes:
        if start < 0 or end_exclusive <= start:
            raise ValueError(f"invalid range {start}:{end_exclusive}")
        url = f"{self.base_url}/{filename}"
        data = self._request(url, {"Range": f"bytes={start}-{end_exclusive - 1}"})
        expected = end_exclusive - start
        if len(data) != expected:
            raise IOError(f"range fetch for {filename} returned {len(data)} bytes, expected {expected}")
        return data

    def file_size(self, filename: str) -> int:
        url = f"{self.base_url}/{filename}"
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            return int(response.headers["content-length"])

    def index(self) -> dict[str, Any]:
        if self._index is None:
            self._index = json.loads(self.fetch_small_file("model.safetensors.index.json").decode())
        return self._index

    def shard_header(self, filename: str) -> tuple[int, dict[str, Any]]:
        if filename in self._headers:
            return self._headers[filename]
        cache = self.cache_dir / "headers" / f"{filename}.json"
        if cache.exists():
            payload = json.loads(cache.read_text())
            result = payload["header_len"], payload["header"]
        else:
            first = self.read_range(filename, 0, 8)
            header_len = struct.unpack("<Q", first)[0]
            header = json.loads(self.read_range(filename, 8, 8 + header_len).decode())
            result = header_len, header
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"header_len": header_len, "header": header}, sort_keys=True))
        self._headers[filename] = result
        return result

    def tensors(self) -> dict[str, TensorInfo]:
        if self._tensors is not None:
            return self._tensors
        weight_map = self.index()["weight_map"]
        tensors: dict[str, TensorInfo] = {}
        for filename in sorted(set(weight_map.values())):
            header_len, header = self.shard_header(filename)
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                dtype = entry["dtype"]
                shape = tuple(int(x) for x in entry["shape"])
                offsets = tuple(int(x) for x in entry["data_offsets"])
                nbytes = offsets[1] - offsets[0]
                numel = 1
                for dim in shape:
                    numel *= dim
                expected = numel * DTYPE_ITEMS[dtype]
                if expected != nbytes:
                    raise ValueError(f"{name}: shape/dtype imply {expected} bytes, offsets imply {nbytes}")
                tensors[name] = TensorInfo(name, filename, dtype, shape, offsets, header_len, nbytes, numel)
        missing = set(weight_map) - set(tensors)
        if missing:
            raise ValueError(f"index names missing from shard headers: {len(missing)}")
        self._tensors = tensors
        return tensors

    def read_tensor(self, name: str, max_bytes: int = 64 * 1024 * 1024) -> bytes:
        info = self.tensors()[name]
        if info.nbytes > max_bytes:
            raise ValueError(f"{name} is {info.nbytes} bytes; max_bytes={max_bytes}")
        return self.read_range(info.file, info.data_start_absolute, info.data_start_absolute + info.nbytes)

    def read_first_dim(self, name: str, start: int, count: int) -> bytes:
        """Read a contiguous slab along the outermost tensor dimension."""
        info = self.tensors()[name]
        if not info.shape:
            raise ValueError("scalar tensor has no first dimension")
        if start < 0 or count < 1 or start + count > info.shape[0]:
            raise ValueError(f"invalid first-dim slice {start}:{start + count} for shape {info.shape}")
        rows = int(np.prod(info.shape[1:], dtype=np.int64)) if len(info.shape) > 1 else 1
        row_bytes = rows * info.itemsize
        absolute = info.data_start_absolute + start * row_bytes
        return self.read_range(info.file, absolute, absolute + count * row_bytes)

    def cached_first_dim(self, name: str, start: int, count: int, namespace: str = "slices") -> bytes:
        safe = name.replace("/", "_").replace(".", "_")
        cache = self.cache_dir / namespace / f"{safe}__{start}_{count}.bin"
        if cache.exists():
            return cache.read_bytes()
        data = self.read_first_dim(name, start, count)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
        return data

    def cached_random_row_blocks(
        self,
        name: str,
        blocks: int,
        rows_per_block: int,
        seed: int,
        namespace: str = "row_blocks",
    ) -> list[tuple[int, bytes]]:
        """Read reproducible contiguous row blocks without one HTTP request per row."""
        info = self.tensors()[name]
        rng = np.random.default_rng(seed)
        max_start = info.shape[0] - rows_per_block
        starts = sorted(int(x) for x in rng.choice(max_start + 1, size=blocks, replace=False))
        return [(start, self.cached_first_dim(name, start, rows_per_block, namespace)) for start in starts]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_bytes_to_float32(data: bytes, dtype: str) -> np.ndarray:
    """Decode a flat safetensors byte payload to float32 without torch."""
    if dtype == "BF16":
        u16 = np.frombuffer(data, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(data, dtype="<f2").astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(data, dtype="<f4").copy()
    raise ValueError(f"numeric conversion not implemented for {dtype}")


def float32_to_bf16_bytes(x: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 to bfloat16 and return little-endian bytes."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounding_bias = ((bits >> 16) & 1) + 0x7FFF
    bf16 = ((bits + rounding_bias) >> 16).astype(np.uint16)
    return bf16.astype("<u2").tobytes()
