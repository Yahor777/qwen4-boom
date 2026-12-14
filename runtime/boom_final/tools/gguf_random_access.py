#!/usr/bin/env python3
"""Minimal GGUF random-access tensor index for bounded resident streaming.

The parser reads only GGUF metadata/tensor directory data. Tensor payloads stay in
the backing file and are read through BoundedWeightProvider in caller-selected
slices. Unsupported quantization types fail closed instead of guessing sizes.
"""
from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from .bounded_weight_provider import BoundedWeightProvider, BoundedIOError
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bounded_weight_provider import BoundedWeightProvider, BoundedIOError


class GGUFAccessError(RuntimeError):
    pass


# ggml type id -> (block elements, packed bytes per block, name)
# This table is for size/address validation only; no dequantization is implied.
TYPE_TRAITS = {
    0: (1, 4, "F32"),
    1: (1, 2, "F16"),
    2: (32, 18, "Q4_0"),
    3: (32, 20, "Q4_1"),
    6: (32, 22, "Q5_0"),
    7: (32, 24, "Q5_1"),
    8: (32, 34, "Q8_0"),
    9: (32, 40, "Q8_1"),
    10: (256, 84, "Q2_K"),
    11: (256, 110, "Q3_K"),
    12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"),
    15: (256, 292, "Q8_K"),
    24: (1, 1, "I8"),
    25: (1, 2, "I16"),
    26: (1, 4, "I32"),
    27: (1, 8, "I64"),
    28: (1, 8, "F64"),
    30: (1, 2, "BF16"),
}

VALUE_FIXED_SIZE = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # INT64
    11: 8,  # UINT64
    12: 8,  # FLOAT64
}

VALUE_STRUCT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<q",
    11: "<Q",
    12: "<d",
}


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]
    type_id: int
    type_name: str
    offset: int
    nbytes: int
    row_bytes: int

    @property
    def expert_count(self) -> int:
        return self.dims[2] if len(self.dims) >= 3 else 0

    @property
    def expert_bytes(self) -> int:
        if len(self.dims) < 3:
            raise GGUFAccessError(f"tensor {self.name} has no expert dimension")
        per_expert = self.row_bytes * self.dims[1]
        if per_expert * self.dims[2] != self.nbytes:
            raise GGUFAccessError(f"tensor {self.name} expert layout is not contiguous in the supported form")
        return per_expert


class GGUFRandomAccess:
    """Metadata index plus bounded random-access reads for one GGUF file."""

    def __init__(self, path: str | os.PathLike[str], *, provider: BoundedWeightProvider | None = None, stage_bytes: int = 1024 * 1024, direct: bool = True):
        self.path = Path(path)
        self.provider = provider if provider is not None else BoundedWeightProvider(self.path, stage_bytes=stage_bytes, direct=direct, fail_closed=True)
        self.owns_provider = provider is None
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.data_start = 0
        self.metadata_bytes_read = 0
        self._parse()

    def close(self) -> None:
        if self.owns_provider:
            self.provider.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _parse(self) -> None:
        with self.path.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise GGUFAccessError("not a GGUF file")
            version = self._u32(f)
            if version not in (2, 3):
                raise GGUFAccessError(f"unsupported GGUF version {version}")
            tensor_count = self._u64(f)
            kv_count = self._u64(f)
            if tensor_count > 1_000_000 or kv_count > 1_000_000:
                raise GGUFAccessError("implausible GGUF counts")
            for _ in range(kv_count):
                key = self._string(f)
                value_type = self._u32(f)
                self.metadata[key] = self._value(f, value_type)
            infos = []
            for _ in range(tensor_count):
                name = self._string(f)
                nd = self._u32(f)
                if nd < 1 or nd > 4:
                    raise GGUFAccessError(f"tensor {name} has unsupported rank {nd}")
                dims = tuple(self._u64(f) for _ in range(nd))
                type_id = self._u32(f)
                offset = self._u64(f)
                infos.append((name, dims, type_id, offset))
            self.metadata_bytes_read = f.tell()
            alignment = int(self.metadata.get("general.alignment", 32) or 32)
            if alignment <= 0 or alignment & (alignment - 1):
                raise GGUFAccessError(f"unsupported GGUF alignment {alignment}")
            self.data_start = (self.metadata_bytes_read + alignment - 1) & ~(alignment - 1)

        file_size = self.path.stat().st_size
        for name, dims, type_id, offset in infos:
            if type_id not in TYPE_TRAITS:
                raise GGUFAccessError(f"tensor {name} uses unsupported ggml type id {type_id}; fail closed instead of guessing size")
            block, type_size, type_name = TYPE_TRAITS[type_id]
            if dims[0] % block:
                raise GGUFAccessError(f"tensor {name} width {dims[0]} is not divisible by block size {block}")
            row_bytes = (dims[0] // block) * type_size
            nbytes = row_bytes
            for dim in dims[1:]:
                nbytes *= dim
            absolute = self.data_start + offset
            if absolute < self.data_start or absolute + nbytes > file_size or absolute + nbytes < absolute:
                raise GGUFAccessError(f"tensor {name} payload range overflows file bounds")
            if name in self.tensors:
                raise GGUFAccessError(f"duplicate tensor name {name}")
            self.tensors[name] = GGUFTensorInfo(name, dims, type_id, type_name, offset, nbytes, row_bytes)

    @staticmethod
    def _u32(f) -> int:
        raw = f.read(4)
        if len(raw) != 4:
            raise GGUFAccessError("truncated GGUF u32")
        return struct.unpack("<I", raw)[0]

    @staticmethod
    def _u64(f) -> int:
        raw = f.read(8)
        if len(raw) != 8:
            raise GGUFAccessError("truncated GGUF u64")
        return struct.unpack("<Q", raw)[0]

    def _string(self, f) -> str:
        n = self._u64(f)
        if n > 1 << 30:
            raise GGUFAccessError("implausible GGUF string length")
        raw = f.read(n)
        if len(raw) != n:
            raise GGUFAccessError("truncated GGUF string")
        return raw.decode("utf-8")

    def _value(self, f, value_type: int):
        if value_type == 8:
            return self._string(f)
        if value_type == 9:
            elem_type = self._u32(f)
            count = self._u64(f)
            if count > 10_000_000:
                raise GGUFAccessError("implausible GGUF array length")
            return [self._value(f, elem_type) for _ in range(count)]
        if value_type not in VALUE_FIXED_SIZE:
            raise GGUFAccessError(f"unsupported GGUF metadata type {value_type}")
        raw = f.read(VALUE_FIXED_SIZE[value_type])
        if len(raw) != VALUE_FIXED_SIZE[value_type]:
            raise GGUFAccessError("truncated GGUF metadata")
        return struct.unpack(VALUE_STRUCT[value_type], raw)[0]

    def tensor(self, name: str) -> GGUFTensorInfo:
        try:
            return self.tensors[name]
        except KeyError as e:
            raise GGUFAccessError(f"tensor {name} not present") from e

    def absolute_offset(self, info: GGUFTensorInfo, tensor_offset: int = 0, length: int = 0) -> int:
        if tensor_offset < 0 or length < 0 or tensor_offset > info.nbytes or length > info.nbytes - tensor_offset:
            raise GGUFAccessError(f"slice outside tensor {info.name}")
        return self.data_start + info.offset + tensor_offset

    def read_tensor_slice(self, name: str, offset: int, length: int) -> bytes:
        info = self.tensor(name)
        return self.provider.read_at(self.absolute_offset(info, offset, length), length)

    def read_tensor_slice_into(self, name: str, offset: int, length: int, dst, dst_offset: int = 0) -> None:
        info = self.tensor(name)
        self.provider.read_at_into(self.absolute_offset(info, offset, length), length, dst, dst_offset)

    def read_expert_into(self, name: str, expert: int, dst, dst_offset: int = 0) -> int:
        info = self.tensor(name)
        if expert < 0 or expert >= info.expert_count:
            raise GGUFAccessError(f"expert {expert} outside tensor {info.name}")
        size = info.expert_bytes
        self.read_tensor_slice_into(name, expert * size, size, dst, dst_offset)
        return size

    def read_rows_into(self, name: str, first_row: int, row_count: int, dst, dst_offset: int = 0) -> int:
        info = self.tensor(name)
        if len(info.dims) < 2:
            raise GGUFAccessError(f"tensor {info.name} has no row dimension")
        if first_row < 0 or row_count < 0 or first_row > info.dims[1] or row_count > info.dims[1] - first_row:
            raise GGUFAccessError(f"row range outside tensor {info.name}")
        size = row_count * info.row_bytes
        self.read_tensor_slice_into(name, first_row * info.row_bytes, size, dst, dst_offset)
        return size

    def stats_dict(self) -> dict:
        return {
            "metadata_bytes_read": self.metadata_bytes_read,
            "data_start": self.data_start,
            "tensor_count": len(self.tensors),
            "provider": self.provider.stats_dict(),
        }


def tensor_directory_ledger(path: str | os.PathLike[str]) -> dict:
    """Return tensor byte layout metadata without reading tensor payloads."""
    with GGUFRandomAccess(path, direct=False, stage_bytes=4096) as g:
        return {
            "path": str(path),
            "metadata_bytes_read": g.metadata_bytes_read,
            "data_start": g.data_start,
            "tensors": {
                name: {
                    "dims": list(t.dims),
                    "type": t.type_name,
                    "offset": t.offset,
                    "nbytes": t.nbytes,
                    "row_bytes": t.row_bytes,
                    "expert_count": t.expert_count,
                    "expert_bytes": (t.expert_bytes if len(t.dims) >= 3 else 0),
                }
                for name, t in sorted(g.tensors.items())
            },
        }
