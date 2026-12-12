#!/usr/bin/env python3
"""Strict parser for devin2 activation/router capture files.

Capture records carry the ggml type explicitly. Consumers must not silently coerce
raw integer representations as floating-point values or truncate mismatched rows.
"""
import glob
import struct
import sys

import numpy as np

# ggml type ids used by the capture hook: F32=0, F16=1, BF16=30.
_TYPE_INFO = {
    0: (np.dtype(np.float32), 4),
    1: (np.dtype(np.float16), 2),
    30: (np.dtype(np.uint16), 2),
}


class CaptureFormatError(ValueError):
    pass


def _read_exact(f, nbytes: int, what: str) -> bytes:
    data = f.read(nbytes)
    if len(data) != nbytes:
        raise CaptureFormatError(f"truncated {what}: got {len(data)} of {nbytes} bytes")
    return data


def decode_numeric_payload(data: bytes, typ: int, count: int, what: str = "payload") -> np.ndarray:
    if typ not in _TYPE_INFO:
        raise CaptureFormatError(f"unsupported ggml type {typ} in {what}")
    dtype, esize = _TYPE_INFO[typ]
    need = count * esize
    if len(data) != need:
        raise CaptureFormatError(f"wrong {what} byte count for type {typ}: got {len(data)}, need {need}")
    raw = np.frombuffer(data, dtype=dtype, count=count)
    if typ == 0:
        return raw.astype(np.float32, copy=False)
    if typ == 1:
        return raw.astype(np.float32)
    # BF16 is the high 16 bits of IEEE754 float32, not a small integer magnitude.
    return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)


def parse_xfile(path):
    """Return records of (x float32 rows, int32 id rows, type, ne0, nids).

    Raises CaptureFormatError for partial headers, unknown types, short rows or
    truncated ids. A zero-byte suffix at EOF is clean; any nonzero partial suffix
    is an error.
    """
    out = []
    with open(path, 'rb') as f:
        record_index = 0
        while True:
            hdr = f.read(32)
            if len(hdr) == 0:
                break
            if len(hdr) < 32:
                raise CaptureFormatError(f"partial x header in {path} record {record_index}: {len(hdr)} bytes")
            ntok, ne0, nids, typ = struct.unpack('<4q', hdr)
            if ntok < 0 or ne0 <= 0 or nids <= 0 or ntok > 1_000_000 or ne0 > 1_000_000 or nids > 10_000:
                raise CaptureFormatError(f"implausible x header in {path} record {record_index}: {(ntok, ne0, nids, typ)}")
            if typ not in _TYPE_INFO:
                raise CaptureFormatError(f"unsupported x type {typ} in {path} record {record_index}")
            esize = _TYPE_INFO[typ][1]
            rows = []
            idrows = []
            for row in range(ntok):
                xb = _read_exact(f, ne0 * esize, f"x row {row} in {path} record {record_index}")
                rows.append(decode_numeric_payload(xb, typ, ne0, f"x row {row} in {path} record {record_index}"))
                idb = _read_exact(f, nids * 4, f"id row {row} in {path} record {record_index}")
                idrows.append(np.frombuffer(idb, dtype=np.int32, count=nids))
            out.append((rows, idrows, typ, ne0, nids))
            record_index += 1
    return out


def parse_tfile(path):
    """Return strict tensor records (ne0, ne1, typ, payload_bytes).

    The capture hook writes only two-dimensional row payloads. A nonzero partial
    header or payload is an error. Consumers must call decode_numeric_payload and
    must not assume float32 bytes.
    """
    out = []
    with open(path, 'rb') as f:
        record_index = 0
        while True:
            hdr = f.read(64)
            if len(hdr) == 0:
                break
            if len(hdr) < 64:
                raise CaptureFormatError(f"partial tensor header in {path} record {record_index}: {len(hdr)} bytes")
            ne0, ne1, ne2, typ, nb0, nb1, nb2, nbytes = struct.unpack('<8q', hdr)
            if ne0 <= 0 or ne1 < 0 or ne2 != 1:
                raise CaptureFormatError(f"unsupported tensor shape/type header in {path} record {record_index}: {(ne0, ne1, ne2, typ)}")
            if typ not in _TYPE_INFO:
                raise CaptureFormatError(f"unsupported tensor type {typ} in {path} record {record_index}")
            esize = _TYPE_INFO[typ][1]
            count = ne0 * ne1
            data = _read_exact(f, count * esize, f"tensor payload in {path} record {record_index}")
            out.append((ne0, ne1, typ, data))
            record_index += 1
    return out


def parse_tfile_float32(path):
    """Return tensor records as float32 arrays with exact type conversion."""
    return [(ne0, ne1, typ, decode_numeric_payload(data, typ, ne0 * ne1, f"tensor record in {path}").reshape(ne1, ne0))
            for ne0, ne1, typ, data in parse_tfile(path)]


if __name__ == '__main__':
    d = sys.argv[1] if len(sys.argv) > 1 else '/tmp/captest'
    for layer in [0, 10]:
        xs = parse_xfile(f'{d}/x_blk_{layer}_ffn_gate_exps_weight.bin')
        ntot = sum(len(r[0]) for r in xs)
        print(f'layer{layer}: records {len(xs)} tokens total {ntot} types {sorted(set(r[2] for r in xs))} ne0 {xs[0][3]} nids {xs[0][4]}')
        lg = parse_tfile(f'{d}/t_ffn_moe_logits-{layer}.bin')
        print('  logits records', len(lg), 'types', sorted(set(x[2] for x in lg)), 'shapes', sorted(set((a, b) for a, b, _, _ in lg)))
        wt = parse_tfile(f'{d}/t_ffn_moe_weights-{layer}.bin') if glob.glob(f'{d}/t_ffn_moe_weights-{layer}.bin') else []
        print('  weights records', len(wt), 'types', sorted(set(x[2] for x in wt)), 'shapes', sorted(set((a, b) for a, b, _, _ in wt)))
